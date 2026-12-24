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

// Q8_0 with at most two of every four weights: 20 bytes per block of 32, the 16 values and then a nibble per four weights
// with the places of its two (low two bits the first)
KERNEL_HEAD(matmul_sparse)
    for (u32 blk = t; blk < stride; blk += NT) {
        float d = sc[(u64)row * stride + blk];
        const unsigned char* q = w + ((u64)row * stride + blk) * 20;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (u32 g = 0; g < 8; g++) {
            float v0 = (float)(signed char)q[2 * g], v1 = (float)(signed char)q[2 * g + 1];
            u32 p = (q[16 + g / 2] >> (4 * (g & 1))) & 15u;
            u32 k0 = blk * 32 + g * 4 + (p & 3u), k1 = blk * 32 + g * 4 + (p >> 2);
            if (b0 + 0 < batch) s0 += v0 * x[(u64)(b0 + 0) * cols + k0] + v1 * x[(u64)(b0 + 0) * cols + k1];
            if (b0 + 1 < batch) s1 += v0 * x[(u64)(b0 + 1) * cols + k0] + v1 * x[(u64)(b0 + 1) * cols + k1];
            if (b0 + 2 < batch) s2 += v0 * x[(u64)(b0 + 2) * cols + k0] + v1 * x[(u64)(b0 + 2) * cols + k1];
            if (b0 + 3 < batch) s3 += v0 * x[(u64)(b0 + 3) * cols + k0] + v1 * x[(u64)(b0 + 3) * cols + k1];
        }
        a0 += d * s0; a1 += d * s1; a2 += d * s2; a3 += d * s3;
    }
KERNEL_TAIL

// Two-bit codes of -1, 0, +1 (plus one): `stride` steps of 128 weights in 32 bytes, byte i with weights i, i + 32, i + 64, i + 96
KERNEL_HEAD(matmul_ternary)
    const unsigned char* wr = w + (u64)row * stride * 32;
    for (u32 i = t; i < stride * 32; i += NT) {
        u32 byte = wr[i];
        for (u32 p = 0; p < 4; p++) {
            u32 k = (i / 32) * 128 + p * 32 + i % 32;
            if (k < cols) ACC((float)((byte >> (2 * p)) & 3u) - 1.f, k)
        }
    }
KERNEL_TAIL

// ---------------------------------------------------------------------------------------------------------------------
// Layer kernels for keeping a whole transformer layer on the device (norms, rotary embedding, gated activation, residual,
// KV-cache store and single-token attention). Same rules as above: common CUDA/HIP subset, no warp intrinsics, one block per
// independent unit of work, NT threads, shared-memory tree reductions. They mirror crates/ws-runtime/src/ops.rs.
// ---------------------------------------------------------------------------------------------------------------------

__device__ static inline float block_sum(float* red, float v) {
    u32 t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (u32 s = NT / 2; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

__device__ static inline float block_max(float* red, float v) {
    u32 t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (u32 s = NT / 2; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

// y[b][i] = x[b][i] * rsqrt(mean(x[b]^2) + eps) * (w ? w[i] : 1); one block per batch row (blockIdx.x). `x` and `y` may alias.
extern "C" __global__ void rmsnorm_rows(const float* x, const float* w, float* y, u32 n, float eps, u32 has_weight) {
    __shared__ float red[NT];
    const float* xr = x + (u64)blockIdx.x * n;
    float* yr = y + (u64)blockIdx.x * n;
    float ss = 0.f;
    for (u32 i = threadIdx.x; i < n; i += NT) ss += xr[i] * xr[i];
    ss = block_sum(red, ss);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (u32 i = threadIdx.x; i < n; i += NT) yr[i] = xr[i] * inv * (has_weight ? w[i] : 1.0f);
}

// Rotary embedding of `heads` heads of `head_dim` at one position. freqs[i] is the rotation rate of pair i (`n_pairs` of them);
// interleaved pairs are (2i, 2i+1), split-half pairs are (i, i + half) where half = interleaved ? head_dim/2 : n_pairs.
// One block per head, `x` rotated in place.
extern "C" __global__ void rope_heads(float* x, const float* freqs, u32 head_dim, u32 n_pairs, u32 pos, u32 interleaved) {
    float* v = x + (u64)blockIdx.x * head_dim;
    u32 half = interleaved ? head_dim / 2 : (n_pairs < head_dim / 2 ? n_pairs : head_dim / 2);
    for (u32 i = threadIdx.x; i < n_pairs && i < head_dim / 2; i += NT) {
        float ang = (float)pos * freqs[i];
        float s = sinf(ang), c = cosf(ang);
        u32 a = interleaved ? 2 * i : i;
        u32 b = interleaved ? 2 * i + 1 : i + half;
        float x0 = v[a], x1 = v[b];
        v[a] = x0 * c - x1 * s;
        v[b] = x0 * s + x1 * c;
    }
}

// out[i] = act(gate[i]) * up[i] over n elements. kind 0 = silu, 1 = gelu (tanh form), 2 = gelu (exact).
extern "C" __global__ void act_mul(const float* gate, const float* up, float* out, u32 n, u32 kind) {
    u32 i = blockIdx.x * NT + threadIdx.x;
    if (i >= n) return;
    float g = gate[i], a;
    if (kind == 0) a = g / (1.0f + expf(-g));
    else if (kind == 1) a = 0.5f * g * (1.0f + tanhf(0.7978846f * (g + 0.044715f * g * g * g)));
    else a = 0.5f * g * (1.0f + erff(g * 0.70710678f));
    out[i] = a * up[i];
}

// x[i] += y[i]
extern "C" __global__ void add_inplace(float* x, const float* y, u32 n) {
    u32 i = blockIdx.x * NT + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// Writes one position of K and V (kv_heads * head_dim floats each) into caches laid out [kv_head][max_seq][head_dim]. Grid: kv_heads blocks.
extern "C" __global__ void kv_store(const float* k, const float* v, float* kc, float* vc, u32 head_dim, u32 max_seq, u32 pos) {
    u32 h = blockIdx.x;
    u64 dst = ((u64)h * max_seq + pos) * head_dim;
    for (u32 i = threadIdx.x; i < head_dim; i += NT) {
        kc[dst + i] = k[(u64)h * head_dim + i];
        vc[dst + i] = v[(u64)h * head_dim + i];
    }
}

// Attention of one query token over cache positions [start, len): grid = heads blocks. Query head h reads kv head h / (heads / kv_heads).
// scores: scratch of heads * max_seq floats. softcap > 0 applies softcap * tanh(s / softcap) to the scaled scores.
extern "C" __global__ void attn_decode(const float* q, const float* kc, const float* vc, float* scores, float* out,
                                       u32 heads, u32 kv_heads, u32 head_dim, u32 max_seq, u32 start, u32 len,
                                       float scale, float softcap) {
    __shared__ float red[NT];
    u32 h = blockIdx.x;
    u32 kvh = h / (heads / kv_heads);
    const float* qh = q + (u64)h * head_dim;
    const float* kb = kc + (u64)kvh * max_seq * head_dim;
    const float* vb = vc + (u64)kvh * max_seq * head_dim;
    float* sc = scores + (u64)h * max_seq;
    float* oh = out + (u64)h * head_dim;
    // scores
    for (u32 t = start + threadIdx.x; t < len; t += NT) {
        const float* kt = kb + (u64)t * head_dim;
        float a = 0.f;
        for (u32 i = 0; i < head_dim; i++) a += qh[i] * kt[i];
        a *= scale;
        if (softcap > 0.f) a = softcap * tanhf(a / softcap);
        sc[t] = a;
    }
    __syncthreads();
    float m = -3.0e38f;
    for (u32 t = start + threadIdx.x; t < len; t += NT) m = fmaxf(m, sc[t]);
    m = block_max(red, m);
    float sum = 0.f;
    for (u32 t = start + threadIdx.x; t < len; t += NT) {
        float e = expf(sc[t] - m);
        sc[t] = e;
        sum += e;
    }
    sum = block_sum(red, sum);
    float inv = 1.0f / sum;
    __syncthreads();
    for (u32 i = threadIdx.x; i < head_dim; i += NT) {
        float a = 0.f;
        for (u32 t = start; t < len; t++) a += sc[t] * vb[(u64)t * head_dim + i];
        oh[i] = a * inv;
    }
}
