// Matrix-vector kernels shared by the CUDA (NVRTC) and ROCm (hipRTC) backends, and compiled for the CPU by
// the test harness (tests/host_kernels.cpp) to check the arithmetic without a device.
//
// y[b][r] = sum_k W[r][k] * x[b][k]. One block per row; each block handles up to 4 batch columns
// (blockIdx.z selects which group of 4). 128 threads stride over the row, then reduce through shared memory.
// Written in the common subset of CUDA C++ and HIP: no warp intrinsics (AMD waves are 64 wide, NVIDIA's 32),
// no library headers, and every size is a plain integer so both compilers accept the source unchanged.

#define NT 128
#define COLS_PER_CALL 4

typedef unsigned int u32;
typedef unsigned long long u64;

__device__ static inline float f16_to_f32(unsigned short h) {
    u32 sign = ((u32)h & 0x8000u) << 16;
    u32 exp = ((u32)h >> 10) & 0x1Fu;
    u32 man = (u32)h & 0x3FFu;
    u32 bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // subnormal half: normalise
            int e = -1;
            do { e++; man <<= 1; } while ((man & 0x400u) == 0);
            bits = sign | ((u32)(127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    union { u32 u; float f; } c;
    c.u = bits;
    return c.f;
}

__device__ static inline float bf16_to_f32(unsigned short h) {
    union { u32 u; float f; } c;
    c.u = (u32)h << 16;
    return c.f;
}

__device__ static inline void reduce_and_store(float* red, float acc0, float acc1, float acc2, float acc3,
                                               u32 row, u32 rows, u32 b0, u32 batch, u32 total_rows, float* y) {
    u32 t = threadIdx.x;
    red[0 * NT + t] = acc0;
    red[1 * NT + t] = acc1;
    red[2 * NT + t] = acc2;
    red[3 * NT + t] = acc3;
    __syncthreads();
    for (u32 s = NT / 2; s > 0; s >>= 1) {
        if (t < s) {
            for (u32 j = 0; j < COLS_PER_CALL; j++) red[j * NT + t] += red[j * NT + t + s];
        }
        __syncthreads();
    }
    if (t == 0 && row < rows) {
        for (u32 j = 0; j < COLS_PER_CALL; j++) {
            if (b0 + j < batch) y[(u64)(b0 + j) * total_rows + row] = red[j * NT];
        }
    }
}

#define KERNEL_HEAD(NAME) \
    extern "C" __global__ void NAME(const unsigned char* w, const float* sc, const float* x, float* y, \
                                    u32 rows, u32 cols, u32 stride, u32 batch) { \
        __shared__ float red[COLS_PER_CALL * NT]; \
        u32 row = blockIdx.x + blockIdx.y * gridDim.x; \
        u32 b0 = blockIdx.z * COLS_PER_CALL; \
        u32 t = threadIdx.x; \
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f; \
        if (row < rows) {

#define KERNEL_TAIL \
        } \
        reduce_and_store(red, a0, a1, a2, a3, row, rows, b0, batch, rows, y); \
    }

// accumulate v * x[(b0 + j) * cols + k] into a_j for the columns that exist
#define ACC(v, k) { \
    float vv = (v); \
    if (b0 + 0 < batch) a0 += vv * x[(u64)(b0 + 0) * cols + (k)]; \
    if (b0 + 1 < batch) a1 += vv * x[(u64)(b0 + 1) * cols + (k)]; \
    if (b0 + 2 < batch) a2 += vv * x[(u64)(b0 + 2) * cols + (k)]; \
    if (b0 + 3 < batch) a3 += vv * x[(u64)(b0 + 3) * cols + (k)]; }

KERNEL_HEAD(matmul_f32)
    const float* wr = (const float*)w + (u64)row * stride;
    for (u32 k = t; k < cols; k += NT) ACC(wr[k], k)
KERNEL_TAIL

KERNEL_HEAD(matmul_f16)
    const unsigned short* wr = (const unsigned short*)w + (u64)row * stride * 2;
    for (u32 k = t; k < cols; k += NT) ACC(f16_to_f32(wr[k]), k)
KERNEL_TAIL

KERNEL_HEAD(matmul_bf16)
    const unsigned short* wr = (const unsigned short*)w + (u64)row * stride * 2;
    for (u32 k = t; k < cols; k += NT) ACC(bf16_to_f32(wr[k]), k)
KERNEL_TAIL

// Q8_0: `stride` blocks per row, 32 signed bytes each, the f32 scale of block i in sc[row * stride + i]
KERNEL_HEAD(matmul_q8)
    for (u32 blk = t; blk < stride; blk += NT) {
        float d = sc[(u64)row * stride + blk];
        const signed char* q = (const signed char*)w + ((u64)row * stride + blk) * 32;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (u32 i = 0; i < 32; i++) {
            float v = (float)q[i];
            u32 k = blk * 32 + i;
            if (b0 + 0 < batch) s0 += v * x[(u64)(b0 + 0) * cols + k];
            if (b0 + 1 < batch) s1 += v * x[(u64)(b0 + 1) * cols + k];
            if (b0 + 2 < batch) s2 += v * x[(u64)(b0 + 2) * cols + k];
            if (b0 + 3 < batch) s3 += v * x[(u64)(b0 + 3) * cols + k];
        }
        a0 += d * s0; a1 += d * s1; a2 += d * s2; a3 += d * s3;
    }
KERNEL_TAIL

// Q4_0: 16 bytes per block; byte i holds weight i in its low nibble and weight i + 16 in its high nibble (both minus 8)
KERNEL_HEAD(matmul_q4)
    for (u32 blk = t; blk < stride; blk += NT) {
        float d = sc[(u64)row * stride + blk];
        const unsigned char* q = w + ((u64)row * stride + blk) * 16;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (u32 i = 0; i < 16; i++) {
            float lo = (float)((int)(q[i] & 15) - 8);
            float hi = (float)((int)(q[i] >> 4) - 8);
            u32 k = blk * 32 + i;
            if (b0 + 0 < batch) s0 += lo * x[(u64)(b0 + 0) * cols + k] + hi * x[(u64)(b0 + 0) * cols + k + 16];
            if (b0 + 1 < batch) s1 += lo * x[(u64)(b0 + 1) * cols + k] + hi * x[(u64)(b0 + 1) * cols + k + 16];
            if (b0 + 2 < batch) s2 += lo * x[(u64)(b0 + 2) * cols + k] + hi * x[(u64)(b0 + 2) * cols + k + 16];
            if (b0 + 3 < batch) s3 += lo * x[(u64)(b0 + 3) * cols + k] + hi * x[(u64)(b0 + 3) * cols + k + 16];
        }
        a0 += d * s0; a1 += d * s1; a2 += d * s2; a3 += d * s3;
    }
KERNEL_TAIL
