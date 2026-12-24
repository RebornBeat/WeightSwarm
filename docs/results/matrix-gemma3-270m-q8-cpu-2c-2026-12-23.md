# WeightSwarm engine matrix report

Model: `g`  |  reps: 5  |  threads: 2  |  ctx: 2048  |  seed: 20260101  |  page cache dropped before launches: false

## Machine

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (2 logical, flags: fma sse4_2 avx f16c avx2 avx512f avx512bw avx512vl avx_vnni avx512_vnni amx_bf16 amx_tile amx_int8)
- RAM: 7.8 GiB, measured bandwidth 10.9 GB/s, disk 1.50 GB/s
- OS: Ubuntu 24.04.5 LTS / kernel 6.18.44-fc-v5705 / x86_64 (virtualised)
- GPU: none detected
- WeightSwarm: weightswarm 0.1.0
- python3: Python 3.13.18

## Engines and versions

- `llama.cpp/ws-optimized`: version: 1.2.0-dev (build 1, commit fb681a3)
- `llama.cpp/ws-mount`: version: 1.2.0-dev (build 1, commit fb681a3)
- `weightswarm/baseline`: weightswarm 0.1.0
- `weightswarm/planned`: weightswarm 0.1.0
- `llama.cpp/ws-export`: version: 1.2.0-dev (build 1, commit fb681a3)
- `llama.cpp/standalone`: version: 1.2.0-dev (build 1, commit fb681a3)
- `weightswarm/default`: weightswarm 0.1.0

## Medians (per arm, per workload)

Direction: `*_tps` higher is better; times and memory lower is better. Median with interquartile range over repetitions.

### concurrent

| arm | agg_tps | lat_p95_s |
|---|---:|---:|
| llama.cpp/standalone | 169 (160 to 173, n=5) | 0.615 (0.606 to 0.652, n=5) |
| llama.cpp/ws-export | 177 (173 to 179, n=5) | 0.586 (0.580 to 0.607, n=5) |
| llama.cpp/ws-mount | 169 (162 to 177, n=5) | 0.617 (0.586 to 0.643, n=5) |
| llama.cpp/ws-optimized | 175 (171 to 175, n=5) | 0.593 (0.593 to 0.612, n=5) |
| weightswarm/baseline | 68.8 (67.7 to 69.3, n=5) | 1.464 (1.455 to 1.495, n=5) |
| weightswarm/default | 164 (163 to 166, n=5) | 0.604 (0.600 to 0.613, n=5) |
| weightswarm/planned | 162 (161 to 166, n=5) | 0.608 (0.601 to 0.629, n=5) |

### decode

| arm | decode_tps | ttft_s |
|---|---:|---:|
| llama.cpp/standalone | 92.0 (91.9 to 95.7, n=5) | 0.024 (0.023 to 0.025, n=5) |
| llama.cpp/ws-export | 93.2 (88.9 to 96.1, n=5) | 0.024 (0.023 to 0.024, n=5) |
| llama.cpp/ws-mount | 93.6 (92.2 to 96.1, n=5) | 0.022 (0.022 to 0.023, n=5) |
| llama.cpp/ws-optimized | 94.0 (93.8 to 94.6, n=5) | 0.024 (0.023 to 0.024, n=5) |
| weightswarm/baseline | 27.6 (26.3 to 27.9, n=5) | 0.036 (0.036 to 0.038, n=5) |
| weightswarm/default | 79.8 (77.9 to 82.0, n=5) | 0.014 (0.013 to 0.015, n=5) |
| weightswarm/planned | 81.2 (79.7 to 82.0, n=5) | 0.012 (0.012 to 0.013, n=5) |

### launch

| arm | cold_start_total_s | ready_s | peak_rss_mb |
|---|---:|---:|---:|
| llama.cpp/standalone | 0.737 (0.736 to 0.738, n=5) | 0.706 (0.706 to 0.708, n=5) | 797 (797 to 797, n=5) |
| llama.cpp/ws-export | 1.099 (1.098 to 1.136, n=5) | 0.708 (0.708 to 0.710, n=5) | 797 (797 to 797, n=5) |
| llama.cpp/ws-mount | 1.041 (1.037 to 1.046, n=5) | 0.907 (0.906 to 0.919, n=5) | 797 (797 to 797, n=5) |
| llama.cpp/ws-optimized | 0.741 (0.740 to 0.741, n=5) | 0.710 (0.706 to 0.711, n=5) | 796 (796 to 796, n=5) |
| weightswarm/baseline | 0.289 (0.276 to 0.294, n=5) | 0.224 (0.215 to 0.224, n=5) | 427 (425 to 427, n=5) |
| weightswarm/default | 0.516 (0.510 to 0.527, n=5) | 0.492 (0.487 to 0.503, n=5) | 714 (713 to 715, n=5) |
| weightswarm/planned | 0.494 (0.488 to 0.508, n=5) | 0.472 (0.465 to 0.486, n=5) | 714 (714 to 715, n=5) |

### prefill

| arm | prefill_tps |
|---|---:|
| llama.cpp/standalone | 941 (925 to 947, n=5) |
| llama.cpp/ws-export | 922 (918 to 969, n=5) |
| llama.cpp/ws-mount | 937 (920 to 941, n=5) |
| llama.cpp/ws-optimized | 992 (987 to 1002, n=5) |
| weightswarm/baseline | 229 (227 to 263, n=5) |
| weightswarm/default | 899 (892 to 901, n=5) |
| weightswarm/planned | 881 (873 to 904, n=5) |

### prefix-reuse

| arm | second_ttft_s |
|---|---:|
| llama.cpp/standalone | 0.035 (0.035 to 0.035, n=5) |
| llama.cpp/ws-export | 0.033 (0.032 to 0.040, n=5) |
| llama.cpp/ws-mount | 0.033 (0.033 to 0.034, n=5) |
| llama.cpp/ws-optimized | 0.032 (0.032 to 0.033, n=5) |
| weightswarm/baseline | 0.042 (0.042 to 0.043, n=5) |
| weightswarm/default | 0.020 (0.020 to 0.021, n=5) |
| weightswarm/planned | 0.020 (0.019 to 0.022, n=5) |

## Each engine's WeightSwarm arms against that engine standalone

Speedup above 1 is better for every metric (latencies are inverted). A difference smaller than 0.5% is never called significant.

| arm | reference | workload | metric | speedup | 95% CI | pairs | verdict |
|---|---|---|---|---:|---|---:|---|
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | agg_tps | 1.060x | 0.975 to 1.169 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | lat_p95_s | 1.059x | 0.970 to 1.170 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | decode_tps | 0.991x | 0.974 to 1.009 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | ttft_s | 1.015x | 0.951 to 1.090 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefill | prefill_tps | 1.002x | 0.962 to 1.044 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.917x | 0.744 to 1.083 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | cold_start_total_s | 0.673x | 0.634 to 0.721 | 5 | slower / worse |
| llama.cpp/ws-export | llama.cpp/standalone | launch | ready_s | 0.996x | 0.918 to 1.079 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | agg_tps | 0.973x | 0.866 to 1.052 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | lat_p95_s | 0.971x | 0.857 to 1.052 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | decode_tps | 1.007x | 0.990 to 1.025 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | ttft_s | 1.042x | 0.988 to 1.104 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | prefill | prefill_tps | 1.002x | 0.985 to 1.013 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.020x | 0.943 to 1.089 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | cold_start_total_s | 0.728x | 0.670 to 0.815 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | ready_s | 0.799x | 0.730 to 0.901 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | agg_tps | 1.038x | 0.977 to 1.104 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | lat_p95_s | 1.039x | 0.980 to 1.103 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | decode_tps | 1.010x | 0.991 to 1.026 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | ttft_s | 0.988x | 0.895 to 1.065 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefill | prefill_tps | 1.058x | 1.039 to 1.079 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.072x | 1.040 to 1.104 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | cold_start_total_s | 1.053x | 0.994 to 1.122 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | ready_s | 1.055x | 0.996 to 1.123 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | peak_rss_mb | 1.001x | 1.001 to 1.002 | 5 | no significant difference |

## Everything against the global reference

| arm | reference | workload | metric | speedup | 95% CI | pairs | verdict |
|---|---|---|---|---:|---|---:|---|
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | agg_tps | 1.060x | 0.975 to 1.169 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | concurrent | lat_p95_s | 1.059x | 0.970 to 1.170 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | decode_tps | 0.991x | 0.974 to 1.009 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | decode | ttft_s | 1.015x | 0.951 to 1.090 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefill | prefill_tps | 1.002x | 0.962 to 1.044 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.917x | 0.744 to 1.083 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | cold_start_total_s | 0.673x | 0.634 to 0.721 | 5 | slower / worse |
| llama.cpp/ws-export | llama.cpp/standalone | launch | ready_s | 0.996x | 0.918 to 1.079 | 5 | no significant difference |
| llama.cpp/ws-export | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | agg_tps | 0.973x | 0.866 to 1.052 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | concurrent | lat_p95_s | 0.971x | 0.857 to 1.052 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | decode_tps | 1.007x | 0.990 to 1.025 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | decode | ttft_s | 1.042x | 0.988 to 1.104 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | prefill | prefill_tps | 1.002x | 0.985 to 1.013 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.020x | 0.943 to 1.089 | 5 | no significant difference |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | cold_start_total_s | 0.728x | 0.670 to 0.815 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | ready_s | 0.799x | 0.730 to 0.901 | 5 | slower / worse |
| llama.cpp/ws-mount | llama.cpp/standalone | launch | peak_rss_mb | 1.000x | 1.000 to 1.000 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | agg_tps | 1.038x | 0.977 to 1.104 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | concurrent | lat_p95_s | 1.039x | 0.980 to 1.103 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | decode_tps | 1.010x | 0.991 to 1.026 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | decode | ttft_s | 0.988x | 0.895 to 1.065 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefill | prefill_tps | 1.058x | 1.039 to 1.079 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.072x | 1.040 to 1.104 | 5 | faster / better |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | cold_start_total_s | 1.053x | 0.994 to 1.122 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | ready_s | 1.055x | 0.996 to 1.123 | 5 | no significant difference |
| llama.cpp/ws-optimized | llama.cpp/standalone | launch | peak_rss_mb | 1.001x | 1.001 to 1.002 | 5 | no significant difference |
| weightswarm/baseline | llama.cpp/standalone | concurrent | agg_tps | 0.409x | 0.385 to 0.433 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | concurrent | lat_p95_s | 0.422x | 0.396 to 0.447 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | decode | decode_tps | 0.294x | 0.287 to 0.301 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | decode | ttft_s | 0.648x | 0.618 to 0.685 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | prefill | prefill_tps | 0.257x | 0.242 to 0.275 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | prefix-reuse | second_ttft_s | 0.815x | 0.771 to 0.845 | 5 | slower / worse |
| weightswarm/baseline | llama.cpp/standalone | launch | cold_start_total_s | 2.654x | 2.512 to 2.877 | 5 | faster / better |
| weightswarm/baseline | llama.cpp/standalone | launch | ready_s | 3.291x | 3.125 to 3.564 | 5 | faster / better |
| weightswarm/baseline | llama.cpp/standalone | launch | peak_rss_mb | 1.897x | 1.866 to 1.955 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | concurrent | agg_tps | 0.975x | 0.923 to 1.040 | 5 | no significant difference |
| weightswarm/default | llama.cpp/standalone | concurrent | lat_p95_s | 1.018x | 0.967 to 1.083 | 5 | no significant difference |
| weightswarm/default | llama.cpp/standalone | decode | decode_tps | 0.860x | 0.833 to 0.905 | 5 | slower / worse |
| weightswarm/default | llama.cpp/standalone | decode | ttft_s | 1.672x | 1.514 to 1.845 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | prefill | prefill_tps | 0.934x | 0.878 to 0.979 | 5 | slower / worse |
| weightswarm/default | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.594x | 1.377 to 1.751 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | cold_start_total_s | 1.447x | 1.375 to 1.546 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | ready_s | 1.457x | 1.380 to 1.557 | 5 | faster / better |
| weightswarm/default | llama.cpp/standalone | launch | peak_rss_mb | 1.126x | 1.116 to 1.146 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | concurrent | agg_tps | 0.976x | 0.933 to 1.020 | 5 | no significant difference |
| weightswarm/planned | llama.cpp/standalone | concurrent | lat_p95_s | 1.013x | 0.962 to 1.062 | 5 | no significant difference |
| weightswarm/planned | llama.cpp/standalone | decode | decode_tps | 0.867x | 0.838 to 0.899 | 5 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | decode | ttft_s | 1.880x | 1.761 to 2.032 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | prefill | prefill_tps | 0.946x | 0.909 to 0.981 | 5 | slower / worse |
| weightswarm/planned | llama.cpp/standalone | prefix-reuse | second_ttft_s | 1.565x | 1.258 to 1.849 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | cold_start_total_s | 1.503x | 1.419 to 1.607 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | ready_s | 1.510x | 1.421 to 1.617 | 5 | faster / better |
| weightswarm/planned | llama.cpp/standalone | launch | peak_rss_mb | 1.116x | 1.115 to 1.117 | 5 | faster / better |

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
