> **Measured on one 2-vCPU virtualised Xeon (AVX-512/AMX flags present, no GPU) with Gemma-3-270M-it Q8_0, 3 repetitions, by `weightswarm matrix --reps 3 --context 1024 --concurrency 2`.**
> Three repetitions is the harness smoke run, not a publishable benchmark: intervals are wide and several verdicts say "no significant difference" for that reason.
> Only llama.cpp (commit 5c9cd37, CPU build) was installed; the vLLM/SGLang/MLX/TGI/TensorRT-LLM/ExLlamaV2 arms are untested presets.
> Headline: llama.cpp fed by WeightSwarm (export or FUSE mount) matches llama.cpp standalone within noise; the native engine is **2.5x slower on decode and 5x slower on prefill** here, with byte-identical greedy output.

# WeightSwarm engine matrix report

Model: `gemma270`  |  reps: 3  |  threads: 2  |  ctx: 1024  |  seed: 20260101  |  page cache dropped before launches: false

## Machine

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (2 logical, flags: fma sse4_2 avx f16c avx2 avx512f avx512bw avx512vl avx_vnni avx512_vnni amx_bf16 amx_tile amx_int8)
- RAM: 7.8 GiB, measured bandwidth 10.5 GB/s, disk 1.50 GB/s
- OS: Ubuntu 24.04.5 LTS / kernel 6.18.44-fc-v5705 / x86_64 (virtualised)
- GPU: none detected
- WeightSwarm: weightswarm 0.1.0
- python3: Python 3.13.18

## Engines and versions

- `llama.cpp/ws-optimized`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `llama.cpp/ws-mount`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `weightswarm/baseline`: weightswarm 0.1.0
- `weightswarm/planned`: weightswarm 0.1.0
- `llama.cpp/ws-export`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `llama.cpp/standalone`: version: 1.2.0-dev (build 1, commit 5c9cd37)
- `weightswarm/default`: weightswarm 0.1.0

## Medians (per arm, per workload)

Direction: `*_tps` higher is better; times and memory lower is better. Median with interquartile range over repetitions.

### concurrent

| arm | agg_tps | lat_p95_s |
|---|---:|---:|
| llama.cpp/standalone | 98.2 (90.7 to 98.7, n=3) | 0.529 (0.526 to 0.579, n=3) |
| llama.cpp/ws-export | 98.6 (90.4 to 98.7, n=3) | 0.527 (0.526 to 0.579, n=3) |
| llama.cpp/ws-mount | 80.9 (77.8 to 90.0, n=3) | 0.641 (0.582 to 0.670, n=3) |
| llama.cpp/ws-optimized | 85.0 (80.3 to 94.7, n=3) | 0.610 (0.554 to 0.650, n=3) |
| weightswarm/baseline | 40.7 (40.0 to 40.7, n=3) | 1.279 (1.277 to 1.297, n=3) |
| weightswarm/default | 51.7 (48.0 to 52.8, n=3) | 1.006 (0.986 to 1.092, n=3) |
| weightswarm/planned | 45.2 (44.9 to 48.3, n=3) | 1.152 (1.085 to 1.162, n=3) |

### decode

| arm | decode_tps | ttft_s |
|---|---:|---:|
| llama.cpp/standalone | 86.4 (74.4 to 87.9, n=3) | 0.026 (0.025 to 0.030, n=3) |
| llama.cpp/ws-export | 84.8 (65.3 to 87.0, n=3) | 0.029 (0.026 to 0.033, n=3) |
| llama.cpp/ws-mount | 80.7 (76.5 to 85.4, n=3) | 0.025 (0.024 to 0.028, n=3) |
| llama.cpp/ws-optimized | 86.3 (80.3 to 90.4, n=3) | 0.025 (0.024 to 0.025, n=3) |
| weightswarm/baseline | 24.7 (23.2 to 24.7, n=3) | 0.043 (0.042 to 0.044, n=3) |
| weightswarm/default | 31.6 (30.9 to 31.7, n=3) | 0.033 (0.033 to 0.033, n=3) |
| weightswarm/planned | 28.0 (27.6 to 29.7, n=3) | 0.036 (0.035 to 0.038, n=3) |

### launch

| arm | cold_start_total_s | ready_s | peak_rss_mb |
|---|---:|---:|---:|
| llama.cpp/standalone | 0.942 (0.841 to 0.997, n=3) | 0.911 (0.810 to 0.961, n=3) | 740 (739 to 740, n=3) |
| llama.cpp/ws-export | 1.112 (1.100 to 1.203, n=3) | 0.714 (0.711 to 0.762, n=3) | 740 (739 to 740, n=3) |
| llama.cpp/ws-mount | 1.041 (1.039 to 1.149, n=3) | 0.912 (0.909 to 1.011, n=3) | 740 (739 to 740, n=3) |
| llama.cpp/ws-optimized | 0.750 (0.744 to 0.848, n=3) | 0.709 (0.708 to 0.812, n=3) | 739 (739 to 739, n=3) |
| weightswarm/baseline | 0.377 (0.375 to 0.381, n=3) | 0.301 (0.301 to 0.302, n=3) | 435 (435 to 436, n=3) |
| weightswarm/default | 0.377 (0.375 to 0.379, n=3) | 0.302 (0.301 to 0.302, n=3) | 435 (434 to 435, n=3) |
| weightswarm/planned | 0.393 (0.382 to 0.394, n=3) | 0.302 (0.302 to 0.302, n=3) | 434 (434 to 435, n=3) |

### prefill

| arm | prefill_tps |
|---|---:|
| llama.cpp/standalone | 912 (845 to 915, n=3) |
| llama.cpp/ws-export | 771 (746 to 851, n=3) |
| llama.cpp/ws-mount | 859 (810 to 889, n=3) |
| llama.cpp/ws-optimized | 908 (813 to 913, n=3) |
| weightswarm/baseline | 139 (136 to 142, n=3) |
| weightswarm/default | 168 (163 to 169, n=3) |
| weightswarm/planned | 155 (152 to 163, n=3) |

### prefix-reuse

| arm | second_ttft_s |
|---|---:|
| llama.cpp/standalone | 0.038 (0.037 to 0.040, n=3) |
| llama.cpp/ws-export | 0.038 (0.036 to 0.041, n=3) |
| llama.cpp/ws-mount | 0.038 (0.036 to 0.045, n=3) |
| llama.cpp/ws-optimized | 0.038 (0.035 to 0.040, n=3) |
| weightswarm/baseline | 0.051 (0.050 to 0.056, n=3) |
| weightswarm/default | 0.047 (0.044 to 0.051, n=3) |
| weightswarm/planned | 0.047 (0.044 to 0.048, n=3) |

## Each engine's WeightSwarm arms against that engine standalone

Speedup above 1 is better for every metric (latencies are inverted). A difference smaller than 0.5% is never called significant.

| arm | reference | workload | metric | speedup | 95% CI | pairs | verdict |
|---|---|---|---|---:|---|---:|---|
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | agg_tps | 0.997x | 0.988 to 1.004 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | lat_p95_s | 0.998x | 0.995 to 1.005 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | decode_tps | 0.896x | 0.735 to 1.033 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | ttft_s | 0.942x | 0.650 to 1.160 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefill | prefill_tps | 0.927x | 0.786 to 1.021 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.002x | 0.938 to 1.088 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | cold_start_total_s | 0.777x | 0.681 to 0.847 | 3 | slower / worse |
| llama.cpp/ws-export | llama.cpp/standalone | launch | ready_s | 1.168x | 1.001 to 1.276 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | agg_tps | 0.904x | 0.824 to 0.999 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | lat_p95_s | 0.906x | 0.825 to 1.000 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | decode_tps | 1.030x | 0.935 to 1.160 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | ttft_s | 1.052x | 1.033 to 1.068 | 3 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | prefill | prefill_tps | 0.974x | 0.943 to 1.001 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.947x | 0.734 to 1.136 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | cold_start_total_s | 0.815x | 0.711 to 0.908 | 3 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | ready_s | 0.893x | 0.778 to 1.006 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | agg_tps | 0.938x | 0.866 to 1.052 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | lat_p95_s | 0.940x | 0.867 to 1.051 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | decode_tps | 1.079x | 0.999 to 1.190 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | ttft_s | 1.140x | 1.035 to 1.329 | 3 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefill | prefill_tps | 0.973x | 0.924 to 1.008 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.050x | 0.903 to 1.150 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | cold_start_total_s | 1.119x | 1.004 to 1.255 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | ready_s | 1.125x | 1.002 to 1.285 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.001 | 3 | no significant difference |

## Everything against the global reference

| arm | reference | workload | metric | speedup | 95% CI | pairs | verdict |
|---|---|---|---|---:|---|---:|---|
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | agg_tps | 0.997x | 0.988 to 1.004 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | lat_p95_s | 0.998x | 0.995 to 1.005 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | decode_tps | 0.896x | 0.735 to 1.033 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | ttft_s | 0.942x | 0.650 to 1.160 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefill | prefill_tps | 0.927x | 0.786 to 1.021 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.002x | 0.938 to 1.088 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | cold_start_total_s | 0.777x | 0.681 to 0.847 | 3 | slower / worse |
| llama.cpp/ws-export | llama.cpp/standalone | launch | ready_s | 1.168x | 1.001 to 1.276 | 3 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | agg_tps | 0.904x | 0.824 to 0.999 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | lat_p95_s | 0.906x | 0.825 to 1.000 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | decode_tps | 1.030x | 0.935 to 1.160 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | ttft_s | 1.052x | 1.033 to 1.068 | 3 | faster / better |
| llama.cpp/ws-mount | llama.cpp/standalone | prefill | prefill_tps | 0.974x | 0.943 to 1.001 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.947x | 0.734 to 1.136 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | cold_start_total_s | 0.815x | 0.711 to 0.908 | 3 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | ready_s | 0.893x | 0.778 to 1.006 | 3 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | agg_tps | 0.938x | 0.866 to 1.052 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | lat_p95_s | 0.940x | 0.867 to 1.051 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | decode_tps | 1.079x | 0.999 to 1.190 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | ttft_s | 1.140x | 1.035 to 1.329 | 3 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefill | prefill_tps | 0.973x | 0.924 to 1.008 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.050x | 0.903 to 1.150 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | cold_start_total_s | 1.119x | 1.004 to 1.255 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | ready_s | 1.125x | 1.002 to 1.285 | 3 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.001 | 3 | no significant difference |
| weightswarm/baseline | llama.cpp/standalone | concurrent | agg_tps | 0.432x | 0.398 to 0.489 | 3 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | concurrent | lat_p95_s | 0.433x | 0.398 to 0.491 | 3 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | decode | decode_tps | 0.302x | 0.276 to 0.348 | 3 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | decode | ttft_s | 0.640x | 0.558 to 0.732 | 3 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | prefill | prefill_tps | 0.160x | 0.151 to 0.171 | 3 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.725x | 0.584 to 0.849 | 3 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | launch | cold_start_total_s | 2.384x | 1.965 to 2.728 | 3 | faster / better |
| weightswarm/baseline | llama.cpp/standalone | launch | ready_s | 2.878x | 2.352 to 3.353 | 3 | faster / better |
| weightswarm/baseline | llama.cpp/standalone | launch | peak_rss_mb | 1.699x | 1.694 to 1.702 | 3 | faster / better |
| weightswarm/default | llama.cpp/standalone | concurrent | agg_tps | 0.534x | 0.527 to 0.542 | 3 | slower / worse |
| weightswarm/default | llama.cpp/standalone | concurrent | lat_p95_s | 0.534x | 0.526 to 0.542 | 3 | slower / worse |
| weightswarm/default | llama.cpp/standalone | decode | decode_tps | 0.398x | 0.356 to 0.484 | 3 | slower / worse |
| weightswarm/default | llama.cpp/standalone | decode | ttft_s | 0.837x | 0.714 to 1.008 | 3 | no significant difference |
| weightswarm/default | llama.cpp/standalone | prefill | prefill_tps | 0.191x | 0.183 to 0.203 | 3 | slower / worse |
| weightswarm/default | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.814x | 0.637 to 0.921 | 3 | slower / worse |
| weightswarm/default | llama.cpp/standalone | launch | cold_start_total_s | 2.393x | 1.939 to 2.791 | 3 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | ready_s | 2.878x | 2.353 to 3.354 | 3 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | peak_rss_mb | 1.702x | 1.701 to 1.704 | 3 | faster / better |
| weightswarm/planned | llama.cpp/standalone | concurrent | agg_tps | 0.503x | 0.454 to 0.543 | 3 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | concurrent | lat_p95_s | 0.502x | 0.452 to 0.545 | 3 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | decode | decode_tps | 0.367x | 0.324 to 0.435 | 3 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | decode | ttft_s | 0.751x | 0.643 to 0.932 | 3 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | prefill | prefill_tps | 0.182x | 0.170 to 0.191 | 3 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.852x | 0.777 to 0.922 | 3 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | launch | cold_start_total_s | 2.333x | 1.989 to 2.682 | 3 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | ready_s | 2.877x | 2.351 to 3.353 | 3 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | peak_rss_mb | 1.701x | 1.696 to 1.704 | 3 | faster / better |

## Output quality against the reference (greedy decoding)

| arm | reference | identical text | common prefix | unstable across reps |
|---|---|---|---:|---|
| llama.cpp/standalone | llama.cpp/standalone | true | 100/100 chars | no |
| llama.cpp/ws-export | llama.cpp/standalone | true | 100/100 chars | no |
| llama.cpp/ws-mount | llama.cpp/standalone | true | 100/100 chars | no |
| llama.cpp/ws-optimized | llama.cpp/standalone | true | 100/100 chars | no |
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
