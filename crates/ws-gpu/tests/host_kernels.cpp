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

template <class F>
static void run_grid(u32 blocks, F body) {
    gridDim = {blocks, 1, 1};
    std::barrier<> bar(NT);
    g_barrier = &bar;
    for (u32 b = 0; b < blocks; b++) {
        std::vector<std::thread> ts;
        for (u32 t = 0; t < NT; t++)
            ts.emplace_back([&, t, b] {
                threadIdx = {t, 0, 0};
                blockIdx = {b, 0, 0};
                body();
            });
        for (auto& t : ts) t.join();
    }
}

static double layer_kernels() {
    double worst = 0;
    // rmsnorm, with and without weights, sizes below and above NT
    for (u32 n : {1u, 7u, 128u, 300u}) {
        u32 batch = 3;
        std::vector<float> x(batch * n), w(n), y(batch * n);
        for (auto& v : x) v = rnd() * 4;
        for (auto& v : w) v = rnd() + 1;
        for (u32 hw = 0; hw < 2; hw++) {
            run_grid(batch, [&] { rmsnorm_rows(x.data(), w.data(), y.data(), n, 1e-5f, hw); });
            std::vector<double> want(batch * n);
            for (u32 b = 0; b < batch; b++) {
                double ss = 0;
                for (u32 i = 0; i < n; i++) ss += (double)x[b * n + i] * x[b * n + i];
                double inv = 1.0 / std::sqrt(ss / n + 1e-5);
                for (u32 i = 0; i < n; i++) want[b * n + i] = x[b * n + i] * inv * (hw ? w[i] : 1.0);
            }
            worst = std::fmax(worst, check("rmsnorm", y, want));
        }
    }
    // rope: split-half full, split-half partial, interleaved
    for (int mode = 0; mode < 3; mode++) {
        u32 heads = 3, hd = 16, pairs = mode == 1 ? 4 : 8, pos = 37, il = mode == 2;
        std::vector<float> x(heads * hd), fr(pairs);
        for (auto& v : x) v = rnd();
        for (u32 i = 0; i < pairs; i++) fr[i] = (float)std::pow(10000.0, -2.0 * i / hd);
        std::vector<float> orig = x;
        run_grid(heads, [&] { rope_heads(x.data(), fr.data(), hd, pairs, pos, il); });
        std::vector<double> want(orig.begin(), orig.end());
        u32 half = il ? hd / 2 : std::min(pairs, hd / 2);
        for (u32 h = 0; h < heads; h++)
            for (u32 i = 0; i < pairs && i < hd / 2; i++) {
                double ang = (double)pos * fr[i], s = std::sin(ang), c = std::cos(ang);
                u32 a = il ? 2 * i : i, b = il ? 2 * i + 1 : i + half;
                double x0 = orig[h * hd + a], x1 = orig[h * hd + b];
                want[h * hd + a] = x0 * c - x1 * s;
                want[h * hd + b] = x0 * s + x1 * c;
            }
        worst = std::fmax(worst, check("rope", x, want));
    }
    // act_mul (all three kinds) and add_inplace
    {
        u32 n = 333;
        std::vector<float> g(n), u(n), o(n);
        for (auto& v : g) v = rnd() * 8;
        for (auto& v : u) v = rnd();
        for (u32 kind = 0; kind < 3; kind++) {
            std::fill(o.begin(), o.end(), 0.f);
            run_grid((n + NT - 1) / NT, [&] { act_mul(g.data(), u.data(), o.data(), n, kind); });
            std::vector<double> want(n);
            for (u32 i = 0; i < n; i++) {
                double x = g[i], a;
                if (kind == 0) a = x / (1 + std::exp(-x));
                else if (kind == 1) a = 0.5 * x * (1 + std::tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
                else a = 0.5 * x * (1 + std::erf(x * 0.7071067811865476));
                want[i] = a * u[i];
            }
            worst = std::fmax(worst, check("act_mul", o, want));
        }
        std::vector<float> x = g;
        run_grid((n + NT - 1) / NT, [&] { add_inplace(x.data(), u.data(), n); });
        std::vector<double> want(n);
        for (u32 i = 0; i < n; i++) want[i] = (double)g[i] + u[i];
        worst = std::fmax(worst, check("add", x, want));
    }
    // kv_store + attn_decode: grouped-query attention, a sliding window, and soft-capping
    {
        u32 heads = 6, kvh = 2, hd = 20, max_seq = 40, len = 31;
        std::vector<float> kc(kvh * max_seq * hd, 0.f), vc(kvh * max_seq * hd, 0.f);
        for (u32 pos = 0; pos < len; pos++) {
            std::vector<float> k(kvh * hd), v(kvh * hd);
            for (auto& e : k) e = rnd() * 2;
            for (auto& e : v) e = rnd();
            run_grid(kvh, [&] { kv_store(k.data(), v.data(), kc.data(), vc.data(), hd, max_seq, pos); });
            for (u32 h = 0; h < kvh; h++)
                for (u32 i = 0; i < hd; i++)
                    if (kc[((size_t)h * max_seq + pos) * hd + i] != k[h * hd + i] || vc[((size_t)h * max_seq + pos) * hd + i] != v[h * hd + i]) {
                        std::fprintf(stderr, "kv_store mismatch\n");
                        std::exit(1);
                    }
        }
        std::vector<float> q(heads * hd), out(heads * hd), scratch(heads * max_seq);
        for (auto& e : q) e = rnd() * 2;
        for (u32 start : {0u, 9u})
            for (float cap : {0.f, 5.f}) {
                float scale = 1.0f / std::sqrt((float)hd);
                run_grid(heads, [&] { attn_decode(q.data(), kc.data(), vc.data(), scratch.data(), out.data(), heads, kvh, hd, max_seq, start, len, scale, cap); });
                std::vector<double> want(heads * hd);
                for (u32 h = 0; h < heads; h++) {
                    u32 g = h / (heads / kvh);
                    std::vector<double> s(len);
                    double m = -1e300;
                    for (u32 t = start; t < len; t++) {
                        double a = 0;
                        for (u32 i = 0; i < hd; i++) a += (double)q[h * hd + i] * kc[((size_t)g * max_seq + t) * hd + i];
                        a *= scale;
                        if (cap > 0) a = cap * std::tanh(a / cap);
                        s[t] = a;
                        m = std::fmax(m, a);
                    }
                    double sum = 0;
                    for (u32 t = start; t < len; t++) sum += (s[t] = std::exp(s[t] - m));
                    for (u32 i = 0; i < hd; i++) {
                        double a = 0;
                        for (u32 t = start; t < len; t++) a += s[t] / sum * vc[((size_t)g * max_seq + t) * hd + i];
                        want[h * hd + i] = a;
                    }
                }
                worst = std::fmax(worst, check("attn_decode", out, want));
            }
    }
    return worst;
}

int main() {
    double worst = layer_kernels();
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
        // ternary codes, any width
        {
            u32 stride = (cols + 127) / 128;
            std::vector<unsigned char> w(rows * stride * 32, 0);
            std::vector<double> wd(rows * cols);
            for (u32 r = 0; r < rows; r++)
                for (u32 k = 0; k < cols; k++) {
                    int v = (int)std::lround(rnd() * 2.9);
                    wd[r * cols + k] = v;
                    w[(size_t)(r * stride + k / 128) * 32 + k % 32] |= (unsigned char)((v + 1) << (2 * (k % 128 / 32)));
                }
            launch(matmul_ternary, w.data(), nullptr, x.data(), y.data(), rows, cols, stride, batch);
            worst = std::fmax(worst, check("ternary", y, reference(wd)));
        }
        // 2:4 sparse blocks
        if (cols % 32 == 0) {
            u32 blocks = cols / 32;
            std::vector<unsigned char> q(rows * blocks * 20, 0);
            std::vector<float> sc(rows * blocks);
            std::vector<double> wd(rows * cols, 0.0);
            for (u32 b = 0; b < rows * blocks; b++) {
                sc[b] = 0.01f + std::fabs(rnd()) * 0.1f;
                for (u32 g = 0; g < 8; g++) {
                    u32 p0 = (b + g) % 4, p1 = (p0 + 1 + g % 3) % 4;
                    q[b * 20 + 16 + g / 2] |= (unsigned char)((p0 | p1 << 2) << (4 * (g & 1)));
                    u32 places[2] = {p0, p1};
                    for (u32 e = 0; e < 2; e++) {
                        q[b * 20 + 2 * g + e] = (unsigned char)(rnd() * 250.0f);
                        wd[b * 32 + g * 4 + places[e]] = (double)sc[b] * (signed char)q[b * 20 + 2 * g + e];
                    }
                }
            }
            launch(matmul_sparse, q.data(), sc.data(), x.data(), y.data(), rows, cols, blocks, batch);
            worst = std::fmax(worst, check("sparse", y, reference(wd)));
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
