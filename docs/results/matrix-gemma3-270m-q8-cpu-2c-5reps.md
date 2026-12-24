> **Read first.** Produced by `weightswarm matrix --gguf gemma-3-270m-it-Q8_0.gguf --reps 5 --threads 2 --ablation` on a virtualised 2-vCPU Xeon (no GPU) at the
> commit this file was added in. Five repetitions per arm is the minimum for the intervals to mean anything; this is one machine and one small model.
> Caveats the numbers do not show: (1) `llama.cpp/standalone` decode has a wide spread (67.6 to 87.2 tok/s between quartiles) while the arms fed by WeightSwarm sit at
> ~87, so the "faster / better" verdicts of the WeightSwarm-fed llama.cpp arms over standalone (about +12% decode) are most likely run-order or page-cache noise on this
> VM, **not** evidence that WeightSwarm speeds llama.cpp up; the honest reading is "no worse". (2) The `cold_start_total_s` rows compare a run that must write (export) or
> first-touch (mount) the model with one that reads it in place; WeightSwarm's path costs about 0.3 s more here and that is a real cost. (3) The `abl-*` arms add *one*
> optimisation to a baseline that has none of the others: lookahead and n-gram speculation are slower than baseline here because the prompts are not repetitive, as expected;
> they exist for repetitive text. (4) Only llama.cpp and WeightSwarm's own engine were run; vLLM, SGLang, MLX-LM, TGI, TensorRT-LLM and ExLlamaV2 arms were skipped (not installed).
> Raw samples: `matrix-gemma3-270m-q8-cpu-2c-5reps.json`.

# WeightSwarm engine matrix report

Model: `gemma3-270m-q8`  |  reps: 5  |  threads: 2  |  ctx: 2048  |  seed: 20260101  |  page cache dropped before launches: false

## Machine

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (2 logical, flags: fma sse4_2 avx f16c avx2 avx512f avx512bw avx512vl avx_vnni avx512_vnni amx_bf16 amx_tile amx_int8)
- RAM: 7.8 GiB, measured bandwidth 9.9 GB/s, disk 1.50 GB/s
- OS: Ubuntu 24.04.5 LTS / kernel 6.18.44-fc-v5705 / x86_64 (virtualised)
- GPU: none detected
- WeightSwarm: weightswarm 0.1.0
- python3: Python 3.13.18

## Engines and versions

- `weightswarm/baseline`: weightswarm 0.1.0
- `weightswarm/default`: weightswarm 0.1.0
- `weightswarm/abl-lookahead`: weightswarm 0.1.0
- `weightswarm/abl-int8-act`: weightswarm 0.1.0
- `llama.cpp/ws-optimized`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `llama.cpp/standalone`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `weightswarm/abl-ngram-spec`: weightswarm 0.1.0
- `weightswarm/planned`: weightswarm 0.1.0
- `llama.cpp/ws-export`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `llama.cpp/ws-mount`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `weightswarm/abl-kv-q8`: weightswarm 0.1.0

## Medians (per arm, per workload)

Direction: `*_tps` higher is better; times and memory lower is better. Median with interquartile range over repetitions.

### concurrent

| arm | agg_tps | lat_p95_s |
|---|---:|---:|
| llama.cpp/standalone | 169 (153 to 170, n=5) | 0.616 (0.612 to 0.680, n=5) |
| llama.cpp/ws-export | 164 (162 to 170, n=5) | 0.633 (0.612 to 0.640, n=5) |
| llama.cpp/ws-mount | 168 (168 to 170, n=5) | 0.617 (0.612 to 0.620, n=5) |
| llama.cpp/ws-optimized | 170 (166 to 171, n=5) | 0.612 (0.609 to 0.626, n=5) |
| weightswarm/abl-int8-act | 104 (103 to 108, n=5) | 0.962 (0.932 to 0.972, n=5) |
| weightswarm/abl-kv-q8 | 56.5 (55.5 to 58.2, n=5) | 1.784 (1.739 to 1.816, n=5) |
| weightswarm/abl-lookahead | 29.7 (29.2 to 29.8, n=5) | 3.355 (3.342 to 3.420, n=5) |
| weightswarm/abl-ngram-spec | 37.7 (37.1 to 37.8, n=5) | 2.620 (2.604 to 2.667, n=5) |
| weightswarm/baseline | 57.3 (54.2 to 57.8, n=5) | 1.764 (1.746 to 1.870, n=5) |
| weightswarm/default | 99.2 (92.3 to 106, n=5) | 1.016 (0.948 to 1.095, n=5) |
| weightswarm/planned | 104 (104 to 107, n=5) | 0.978 (0.938 to 0.980, n=5) |

### decode

| arm | decode_tps | ttft_s |
|---|---:|---:|
| llama.cpp/standalone | 79.8 (67.6 to 87.2, n=5) | 0.030 (0.025 to 0.031, n=5) |
| llama.cpp/ws-export | 87.4 (87.2 to 87.5, n=5) | 0.025 (0.024 to 0.025, n=5) |
| llama.cpp/ws-mount | 86.3 (83.9 to 87.6, n=5) | 0.024 (0.023 to 0.025, n=5) |
| llama.cpp/ws-optimized | 87.0 (85.6 to 89.9, n=5) | 0.025 (0.024 to 0.040, n=5) |
| weightswarm/abl-int8-act | 62.2 (61.7 to 63.1, n=5) | 0.016 (0.016 to 0.017, n=5) |
| weightswarm/abl-kv-q8 | 24.7 (24.7 to 24.9, n=5) | 0.039 (0.039 to 0.040, n=5) |
| weightswarm/abl-lookahead | 28.7 (28.7 to 29.8, n=5) | 0.042 (0.041 to 0.042, n=5) |
| weightswarm/abl-ngram-spec | 36.5 (35.7 to 37.5, n=5) | 0.044 (0.042 to 0.045, n=5) |
| weightswarm/baseline | 24.9 (24.3 to 25.4, n=5) | 0.041 (0.040 to 0.042, n=5) |
| weightswarm/default | 61.4 (60.1 to 62.1, n=5) | 0.019 (0.016 to 0.019, n=5) |
| weightswarm/planned | 62.6 (62.4 to 62.9, n=5) | 0.016 (0.016 to 0.017, n=5) |

### launch

| arm | cold_start_total_s | ready_s | peak_rss_mb |
|---|---:|---:|---:|
| llama.cpp/standalone | 0.849 (0.843 to 0.851, n=5) | 0.811 (0.810 to 0.812, n=5) | 797 (797 to 797, n=5) |
| llama.cpp/ws-export | 1.156 (1.132 to 1.235, n=5) | 0.715 (0.710 to 0.810, n=5) | 797 (797 to 797, n=5) |
| llama.cpp/ws-mount | 1.139 (1.138 to 1.143, n=5) | 1.009 (1.009 to 1.011, n=5) | 797 (797 to 797, n=5) |
| llama.cpp/ws-optimized | 0.736 (0.734 to 0.738, n=5) | 0.705 (0.705 to 0.708, n=5) | 797 (797 to 797, n=5) |
| weightswarm/abl-int8-act | 0.343 (0.343 to 0.344, n=5) | 0.301 (0.301 to 0.302, n=5) | 442 (441 to 442, n=5) |
| weightswarm/abl-kv-q8 | 0.377 (0.376 to 0.377, n=5) | 0.302 (0.301 to 0.302, n=5) | 414 (414 to 414, n=5) |
| weightswarm/abl-lookahead | 0.376 (0.376 to 0.378, n=5) | 0.301 (0.301 to 0.302, n=5) | 468 (464 to 468, n=5) |
| weightswarm/abl-ngram-spec | 0.378 (0.374 to 0.384, n=5) | 0.301 (0.301 to 0.302, n=5) | 529 (523 to 531, n=5) |
| weightswarm/baseline | 0.379 (0.375 to 0.380, n=5) | 0.301 (0.301 to 0.301, n=5) | 442 (442 to 443, n=5) |
| weightswarm/default | 0.343 (0.342 to 0.344, n=5) | 0.302 (0.302 to 0.302, n=5) | 442 (442 to 442, n=5) |
| weightswarm/planned | 0.349 (0.342 to 0.353, n=5) | 0.302 (0.302 to 0.302, n=5) | 442 (441 to 443, n=5) |

### prefill

| arm | prefill_tps |
|---|---:|
| llama.cpp/standalone | 869 (847 to 905, n=5) |
| llama.cpp/ws-export | 908 (864 to 925, n=5) |
| llama.cpp/ws-mount | 933 (918 to 933, n=5) |
| llama.cpp/ws-optimized | 951 (942 to 954, n=5) |
| weightswarm/abl-int8-act | 246 (242 to 246, n=5) |
| weightswarm/abl-kv-q8 | 143 (137 to 143, n=5) |
| weightswarm/abl-lookahead | 163 (158 to 165, n=5) |
| weightswarm/abl-ngram-spec | 156 (155 to 158, n=5) |
| weightswarm/baseline | 158 (154 to 158, n=5) |
| weightswarm/default | 238 (228 to 245, n=5) |
| weightswarm/planned | 249 (245 to 250, n=5) |

### prefix-reuse

| arm | second_ttft_s |
|---|---:|
| llama.cpp/standalone | 0.037 (0.034 to 0.043, n=5) |
| llama.cpp/ws-export | 0.037 (0.035 to 0.037, n=5) |
| llama.cpp/ws-mount | 0.033 (0.033 to 0.034, n=5) |
| llama.cpp/ws-optimized | 0.037 (0.034 to 0.040, n=5) |
| weightswarm/abl-int8-act | 0.027 (0.024 to 0.031, n=5) |
| weightswarm/abl-kv-q8 | 0.050 (0.048 to 0.055, n=5) |
| weightswarm/abl-lookahead | 0.067 (0.067 to 0.072, n=5) |
| weightswarm/abl-ngram-spec | 0.070 (0.069 to 0.070, n=5) |
| weightswarm/baseline | 0.050 (0.046 to 0.052, n=5) |
| weightswarm/default | 0.024 (0.023 to 0.026, n=5) |
| weightswarm/planned | 0.024 (0.024 to 0.032, n=5) |

## Each engine's WeightSwarm arms against that engine standalone

Speedup above 1 is better for every metric (latencies are inverted). A difference smaller than 0.5% is never called significant.

| arm | reference | workload | metric | speedup | 95% CI | pairs | verdict |
|---|---|---|---|---:|---|---:|---|
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | agg_tps | 1.022x | 0.971 to 1.086 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | lat_p95_s | 1.022x | 0.971 to 1.086 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | decode_tps | 1.136x | 1.038 to 1.247 | 5 | faster / better |
| llama.cpp/ws-export | llama.cpp/standalone | decode | ttft_s | 1.176x | 1.053 to 1.314 | 5 | faster / better |
| llama.cpp/ws-export | llama.cpp/standalone | prefill | prefill_tps | 1.054x | 0.994 to 1.155 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.120x | 0.959 to 1.405 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | cold_start_total_s | 0.710x | 0.654 to 0.768 | 5 | slower / worse |
| llama.cpp/ws-export | llama.cpp/standalone | launch | ready_s | 1.053x | 0.951 to 1.165 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | agg_tps | 1.046x | 0.990 to 1.108 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | lat_p95_s | 1.043x | 0.987 to 1.103 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | decode_tps | 1.117x | 1.033 to 1.213 | 5 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | ttft_s | 1.184x | 1.062 to 1.335 | 5 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | prefill | prefill_tps | 1.069x | 1.027 to 1.112 | 5 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.173x | 0.955 to 1.505 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | cold_start_total_s | 0.753x | 0.722 to 0.798 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | ready_s | 0.817x | 0.787 to 0.864 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | agg_tps | 1.043x | 1.004 to 1.094 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | lat_p95_s | 1.040x | 1.003 to 1.089 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | decode_tps | 1.134x | 1.028 to 1.257 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | ttft_s | 0.946x | 0.664 to 1.303 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefill | prefill_tps | 1.106x | 1.038 to 1.199 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.104x | 0.941 to 1.356 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | cold_start_total_s | 1.141x | 1.057 to 1.230 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | ready_s | 1.140x | 1.057 to 1.229 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | peak_rss_mb | 1.001x | 1.000 to 1.001 | 5 | no significant difference |

## Everything against the global reference

| arm | reference | workload | metric | speedup | 95% CI | pairs | verdict |
|---|---|---|---|---:|---|---:|---|
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | agg_tps | 1.022x | 0.971 to 1.086 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | lat_p95_s | 1.022x | 0.971 to 1.086 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | decode_tps | 1.136x | 1.038 to 1.247 | 5 | faster / better |
| llama.cpp/ws-export | llama.cpp/standalone | decode | ttft_s | 1.176x | 1.053 to 1.314 | 5 | faster / better |
| llama.cpp/ws-export | llama.cpp/standalone | prefill | prefill_tps | 1.054x | 0.994 to 1.155 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.120x | 0.959 to 1.405 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | cold_start_total_s | 0.710x | 0.654 to 0.768 | 5 | slower / worse |
| llama.cpp/ws-export | llama.cpp/standalone | launch | ready_s | 1.053x | 0.951 to 1.165 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | agg_tps | 1.046x | 0.990 to 1.108 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | lat_p95_s | 1.043x | 0.987 to 1.103 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | decode_tps | 1.117x | 1.033 to 1.213 | 5 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | ttft_s | 1.184x | 1.062 to 1.335 | 5 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | prefill | prefill_tps | 1.069x | 1.027 to 1.112 | 5 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.173x | 0.955 to 1.505 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | cold_start_total_s | 0.753x | 0.722 to 0.798 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | ready_s | 0.817x | 0.787 to 0.864 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | agg_tps | 1.043x | 1.004 to 1.094 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | lat_p95_s | 1.040x | 1.003 to 1.089 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | decode_tps | 1.134x | 1.028 to 1.257 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | ttft_s | 0.946x | 0.664 to 1.303 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefill | prefill_tps | 1.106x | 1.038 to 1.199 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.104x | 0.941 to 1.356 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | cold_start_total_s | 1.141x | 1.057 to 1.230 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | ready_s | 1.140x | 1.057 to 1.229 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | peak_rss_mb | 1.001x | 1.000 to 1.001 | 5 | no significant difference |
| weightswarm/abl-int8-act | llama.cpp/standalone | concurrent | agg_tps | 0.653x | 0.621 to 0.685 | 5 | slower / worse |
| weightswarm/abl-int8-act | llama.cpp/standalone | concurrent | lat_p95_s | 0.675x | 0.640 to 0.709 | 5 | slower / worse |
| weightswarm/abl-int8-act | llama.cpp/standalone | decode | decode_tps | 0.798x | 0.718 to 0.890 | 5 | slower / worse |
| weightswarm/abl-int8-act | llama.cpp/standalone | decode | ttft_s | 1.737x | 1.543 to 1.952 | 5 | faster / better |
| weightswarm/abl-int8-act | llama.cpp/standalone | prefill | prefill_tps | 0.286x | 0.269 to 0.311 | 5 | slower / worse |
| weightswarm/abl-int8-act | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.475x | 1.262 to 1.724 | 5 | faster / better |
| weightswarm/abl-int8-act | llama.cpp/standalone | launch | cold_start_total_s | 2.443x | 2.271 to 2.631 | 5 | faster / better |
| weightswarm/abl-int8-act | llama.cpp/standalone | launch | ready_s | 2.679x | 2.472 to 2.891 | 5 | faster / better |
| weightswarm/abl-int8-act | llama.cpp/standalone | launch | peak_rss_mb | 1.843x | 1.801 to 1.926 | 5 | faster / better |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | concurrent | agg_tps | 0.349x | 0.333 to 0.370 | 5 | slower / worse |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | concurrent | lat_p95_s | 0.358x | 0.342 to 0.379 | 5 | slower / worse |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | decode | decode_tps | 0.313x | 0.290 to 0.344 | 5 | slower / worse |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | decode | ttft_s | 0.698x | 0.608 to 0.811 | 5 | slower / worse |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | prefill | prefill_tps | 0.168x | 0.158 to 0.181 | 5 | slower / worse |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.766x | 0.717 to 0.833 | 5 | slower / worse |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | launch | cold_start_total_s | 2.233x | 2.063 to 2.411 | 5 | faster / better |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | launch | ready_s | 2.679x | 2.473 to 2.892 | 5 | faster / better |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | launch | peak_rss_mb | 1.926x | 1.925 to 1.927 | 5 | faster / better |
| weightswarm/abl-lookahead | llama.cpp/standalone | concurrent | agg_tps | 0.181x | 0.170 to 0.195 | 5 | slower / worse |
| weightswarm/abl-lookahead | llama.cpp/standalone | concurrent | lat_p95_s | 0.188x | 0.177 to 0.202 | 5 | slower / worse |
| weightswarm/abl-lookahead | llama.cpp/standalone | decode | decode_tps | 0.372x | 0.347 to 0.405 | 5 | slower / worse |
| weightswarm/abl-lookahead | llama.cpp/standalone | decode | ttft_s | 0.682x | 0.602 to 0.773 | 5 | slower / worse |
| weightswarm/abl-lookahead | llama.cpp/standalone | prefill | prefill_tps | 0.185x | 0.169 to 0.204 | 5 | slower / worse |
| weightswarm/abl-lookahead | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.619x | 0.516 to 0.741 | 5 | slower / worse |
| weightswarm/abl-lookahead | llama.cpp/standalone | launch | cold_start_total_s | 2.240x | 2.063 to 2.427 | 5 | faster / better |
| weightswarm/abl-lookahead | llama.cpp/standalone | launch | ready_s | 2.679x | 2.472 to 2.893 | 5 | faster / better |
| weightswarm/abl-lookahead | llama.cpp/standalone | launch | peak_rss_mb | 1.711x | 1.687 to 1.738 | 5 | faster / better |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | concurrent | agg_tps | 0.232x | 0.220 to 0.248 | 5 | slower / worse |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | concurrent | lat_p95_s | 0.244x | 0.231 to 0.260 | 5 | slower / worse |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | decode | decode_tps | 0.474x | 0.434 to 0.519 | 5 | slower / worse |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | decode | ttft_s | 0.657x | 0.568 to 0.755 | 5 | slower / worse |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | prefill | prefill_tps | 0.186x | 0.176 to 0.197 | 5 | slower / worse |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.626x | 0.523 to 0.752 | 5 | slower / worse |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | launch | cold_start_total_s | 2.224x | 2.054 to 2.413 | 5 | faster / better |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | launch | ready_s | 2.679x | 2.472 to 2.892 | 5 | faster / better |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | launch | peak_rss_mb | 1.515x | 1.499 to 1.536 | 5 | faster / better |
| weightswarm/baseline | llama.cpp/standalone | concurrent | agg_tps | 0.348x | 0.340 to 0.360 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | concurrent | lat_p95_s | 0.358x | 0.349 to 0.369 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | decode | decode_tps | 0.320x | 0.294 to 0.347 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | decode | ttft_s | 0.693x | 0.604 to 0.795 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | prefill | prefill_tps | 0.181x | 0.173 to 0.189 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.813x | 0.679 to 1.049 | 5 | no significant difference |
| weightswarm/baseline | llama.cpp/standalone | launch | cold_start_total_s | 2.231x | 2.053 to 2.415 | 5 | faster / better |
| weightswarm/baseline | llama.cpp/standalone | launch | ready_s | 2.679x | 2.472 to 2.893 | 5 | faster / better |
| weightswarm/baseline | llama.cpp/standalone | launch | peak_rss_mb | 1.801x | 1.798 to 1.804 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | concurrent | agg_tps | 0.615x | 0.574 to 0.642 | 5 | slower / worse |
| weightswarm/default | llama.cpp/standalone | concurrent | lat_p95_s | 0.633x | 0.592 to 0.662 | 5 | slower / worse |
| weightswarm/default | llama.cpp/standalone | decode | decode_tps | 0.791x | 0.716 to 0.875 | 5 | slower / worse |
| weightswarm/default | llama.cpp/standalone | decode | ttft_s | 1.651x | 1.443 to 1.839 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | prefill | prefill_tps | 0.278x | 0.265 to 0.294 | 5 | slower / worse |
| weightswarm/default | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.605x | 1.495 to 1.735 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | cold_start_total_s | 2.448x | 2.264 to 2.647 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | ready_s | 2.676x | 2.468 to 2.888 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | peak_rss_mb | 1.803x | 1.801 to 1.804 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | concurrent | agg_tps | 0.647x | 0.624 to 0.671 | 5 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | concurrent | lat_p95_s | 0.667x | 0.642 to 0.694 | 5 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | decode | decode_tps | 0.797x | 0.736 to 0.871 | 5 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | decode | ttft_s | 1.753x | 1.548 to 2.022 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | prefill | prefill_tps | 0.290x | 0.273 to 0.313 | 5 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.455x | 1.202 to 1.742 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | cold_start_total_s | 2.423x | 2.260 to 2.591 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | ready_s | 2.678x | 2.471 to 2.891 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | peak_rss_mb | 1.803x | 1.800 to 1.807 | 5 | faster / better |

## Output quality against the reference (greedy decoding)

| arm | reference | identical text | common prefix | unstable across reps |
|---|---|---|---:|---|
| llama.cpp/standalone | llama.cpp/standalone | true | 100/100 chars | no |
| llama.cpp/ws-export | llama.cpp/standalone | true | 100/100 chars | no |
| llama.cpp/ws-mount | llama.cpp/standalone | true | 100/100 chars | no |
| llama.cpp/ws-optimized | llama.cpp/standalone | true | 100/100 chars | no |
| weightswarm/abl-int8-act | llama.cpp/standalone | true | 100/100 chars | no |
| weightswarm/abl-kv-q8 | llama.cpp/standalone | true | 100/100 chars | no |
| weightswarm/abl-lookahead | llama.cpp/standalone | true | 100/100 chars | no |
| weightswarm/abl-ngram-spec | llama.cpp/standalone | true | 100/100 chars | no |
| weightswarm/baseline | llama.cpp/standalone | true | 100/100 chars | no |
| weightswarm/default | llama.cpp/standalone | true | 100/100 chars | no |
| weightswarm/planned | llama.cpp/standalone | true | 100/100 chars | no |

Different text between *different engines* is expected when their numerics differ (quantised kernels, accumulation order); text that differs between repetitions of the *same* arm is a determinism problem and should be reported.

## How to read this

- `X/standalone` is the baseline: engine X on the original file.
- `X/ws-export` and `X/ws-mount` are engine X fed by WeightSwarm; `launch.cold_start_total_s` includes the export or mount cost.
- `X/ws-optimized` is engine X plus the acceleration the planner chose.
- `weightswarm/*` is the native engine: `baseline` has every optimisation off, `default` is what a user gets by default, `planned` is the planner's choice for this machine.
- Repetitions are interleaved in a seeded random order; every launch is a fresh process.
