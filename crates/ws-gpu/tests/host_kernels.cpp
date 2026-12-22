// Compiles native/kernels.cu for the CPU with a CUDA emulation shim (one std::thread per CUDA thread, a barrier for
// __syncthreads, blocks run one after another) and checks every kernel against a double-precision reference.
// Prints "OK <worst relative error>" on success and exits non-zero on any mismatch.
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

struct dim3_ { unsigned x, y, z; };
static thread_local dim3_ threadIdx, blockIdx;
static dim3_ gridDim;
static std::barrier<>* g_barrier = nullptr;
#define __global__
#define __device__
#define __shared__ static
#define __syncthreads() g_barrier->arrive_and_wait()
#include "../src/native/kernels.cu"

using Kernel = void (*)(const unsigned char*, const float*, const float*, float*, u32, u32, u32, u32);

static void launch(Kernel k, const unsigned char* w, const float* sc, const float* x, float* y, u32 rows, u32 cols, u32 stride, u32 batch) {
    gridDim = {rows, 1, (batch + 3) / 4};
    std::barrier<> bar(NT);
    g_barrier = &bar;
    for (u32 z = 0; z < gridDim.z; z++)
        for (u32 r = 0; r < rows; r++) {
            std::vector<std::thread> ts;
            for (u32 t = 0; t < NT; t++)
                ts.emplace_back([&, t, r, z] {
                    threadIdx = {t, 0, 0};
                    blockIdx = {r, 0, z};
                    k(w, sc, x, y, rows, cols, stride, batch);
                });
            for (auto& t : ts) t.join();
        }
}

static unsigned long long seed = 12345;
static float rnd() {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((seed >> 40) / (double)(1ULL << 24)) - 0.5f;
}

static double check(const char* what, const std::vector<float>& got, const std::vector<double>& want) {
    double scale = 1e-6, worst = 0;
    for (double v : want) scale = std::fmax(scale, std::fabs(v));
    for (size_t i = 0; i < got.size(); i++) worst = std::fmax(worst, std::fabs(got[i] - want[i]));
    if (worst > scale * 1e-4) {
        std::fprintf(stderr, "%s: worst error %g against scale %g\n", what, worst, scale);
        std::exit(1);
    }
    return worst / scale;
}

int main() {
    double worst = 0;
    const unsigned shapes[][3] = {{1, 1, 1}, {5, 7, 1}, {9, 96, 3}, {4, 257, 5}, {3, 64, 4}, {2, 128, 9}};
    for (auto& s : shapes) {
        u32 rows = s[0], cols = s[1], batch = s[2];
        std::vector<float> x(batch * cols), y(batch * rows);
        for (auto& v : x) v = rnd();
        auto reference = [&](const std::vector<double>& w) {
            std::vector<double> want(batch * rows);
            for (u32 b = 0; b < batch; b++)
                for (u32 r = 0; r < rows; r++) {
                    double a = 0;
                    for (u32 k = 0; k < cols; k++) a += w[r * cols + k] * x[b * cols + k];
                    want[b * rows + r] = a;
                }
            return want;
        };
        // f32
        {
            std::vector<float> w(rows * cols);
            std::vector<double> wd(rows * cols);
            for (size_t i = 0; i < w.size(); i++) wd[i] = w[i] = rnd();
            launch(matmul_f32, (unsigned char*)w.data(), nullptr, x.data(), y.data(), rows, cols, cols, batch);
            worst = std::fmax(worst, check("f32", y, reference(wd)));
        }
        // f16 and bf16, rows padded to whole 32-bit words
        for (int brain = 0; brain < 2; brain++) {
            u32 stride = (cols + 1) / 2;
            std::vector<unsigned short> w(rows * stride * 2, 0);
            std::vector<double> wd(rows * cols);
            for (u32 r = 0; r < rows; r++)
                for (u32 k = 0; k < cols; k++) {
                    float v = rnd();
                    if (brain) {
                        unsigned u;
                        std::memcpy(&u, &v, 4);
                        unsigned short h = (unsigned short)(u >> 16);
                        w[r * stride * 2 + k] = h;
                        unsigned back = (unsigned)h << 16;
                        float f;
                        std::memcpy(&f, &back, 4);
                        wd[r * cols + k] = f;
                    } else {
                        _Float16 h = (_Float16)v;
                        std::memcpy(&w[r * stride * 2 + k], &h, 2);
                        wd[r * cols + k] = (double)(float)h;
                    }
                }
            launch(brain ? matmul_bf16 : matmul_f16, (unsigned char*)w.data(), nullptr, x.data(), y.data(), rows, cols, stride, batch);
            worst = std::fmax(worst, check(brain ? "bf16" : "f16", y, reference(wd)));
        }
        // q8 and q4 need whole blocks
        if (cols % 32 == 0) {
            u32 blocks = cols / 32;
            for (int q4 = 0; q4 < 2; q4++) {
                std::vector<unsigned char> q(rows * blocks * (q4 ? 16 : 32));
                std::vector<float> sc(rows * blocks);
                std::vector<double> wd(rows * cols);
                for (auto& b : q) b = (unsigned char)(rnd() * 600.0f);
                for (auto& d : sc) d = 0.01f + std::fabs(rnd()) * 0.1f;
                for (u32 r = 0; r < rows; r++)
                    for (u32 b = 0; b < blocks; b++)
                        for (u32 i = 0; i < 32; i++) {
                            double d = sc[r * blocks + b];
                            u32 k = b * 32 + i;
                            if (!q4) {
                                wd[r * cols + k] = d * (signed char)q[(r * blocks + b) * 32 + i];
                            } else {
                                unsigned char byte = q[(r * blocks + b) * 16 + (i % 16)];
                                int v = i < 16 ? (byte & 15) : (byte >> 4);
                                wd[r * cols + k] = d * (v - 8);
                            }
                        }
                launch(q4 ? matmul_q4 : matmul_q8, q.data(), sc.data(), x.data(), y.data(), rows, cols, blocks, batch);
                worst = std::fmax(worst, check(q4 ? "q4_0" : "q8_0", y, reference(wd)));
            }
        }
    }
    std::printf("OK %g\n", worst);
    return 0;
}
