# FlashAttnTile benchmark summary

Generated: 2026-12-24T00:00:07.164490+00:00  
Artifact generated: 2026-12-23T23:49:22.918216+00:00  
Status: **ok**

## Hardware

- GPU: **NVIDIA L4**, compute capability 8.9, 58 SMs
- HBM: 22.036 GiB; measured copy bandwidth **231.1 GB/s**
- FP16 tensor-core ceiling: 121.0 TFLOP/s (NVIDIA L4 datasheet, FP16 tensor core, half the 242 quoted with sparsity) — *spec sheet, not measured*

## Decode

| batch | ctx | ours p50 (ms) | SDPA p50 (ms) | SDPA+gather (ms) | speedup vs SDPA | ours TFLOP/s | % measured HBM | max abs vs ref |
|---|---|---|---|---|---|---|---|---|
| 1 | 128 | 0.170 | 0.018 | 0.134 | 0.11x | 0.0123 | 1.4% | not computed |
| 1 | 1024 | 0.216 | 0.037 | 0.162 | 0.17x | 0.0778 | 8.4% | not computed |
| 1 | 4096 | 0.309 | 0.274 | 0.464 | 0.89x | 0.2173 | 23.5% | not computed |
| 1 | 16384 | 0.700 | 1.038 | 2.542 | 1.48x | 0.3833 | 41.5% | not computed |
| 8 | 128 | 0.199 | 0.042 | 0.681 | 0.21x | 0.0845 | 9.4% | not computed |
| 8 | 1024 | 0.406 | 0.555 | 1.364 | 1.37x | 0.3304 | 35.9% | not computed |
| 8 | 4096 | 1.145 | 2.329 | 4.902 | 2.03x | 0.4690 | 50.8% | not computed |
| 8 | 16384 | 4.565 | 8.815 | 20.671 | 1.93x | 0.4705 | 50.9% | not computed |
| 32 | 128 | 0.277 | 0.273 | 2.634 | 0.98x | 0.2418 | 27.0% | not computed |
| 32 | 1024 | 1.049 | 2.060 | 5.343 | 1.96x | 0.5119 | 55.6% | not computed |
| 32 | 4096 | 4.498 | 8.984 | 19.122 | 2.00x | 0.4774 | 51.7% | not computed |
| 32 | 16384 | 18.366 | 33.641 | 81.052 | 1.83x | 0.4677 | 50.6% | not computed |
| 128 | 128 | 0.610 | 1.053 | 10.501 | 1.73x | 0.4397 | 49.1% | not computed |
| 128 | 1024 | 4.548 | 8.225 | 21.051 | 1.81x | 0.4722 | 51.3% | not computed |
| 128 | 4096 | 18.951 | 34.268 | 74.592 | 1.81x | 0.4533 | 49.1% | not computed |
| 128 | 16384 | 120.602 | n/a | n/a | n/a | 0.2849 | 30.8% | not computed |

FlashAttention-2 latency (ms), where available: 0.052, 0.056, 0.059, 0.309, 0.055, 0.086, 0.583, 2.176, 0.071, 0.629, 2.433, 9.631, 0.316, 2.232, 8.650, 34.631

CUDA C++ baseline latency (ms), where available: 0.051, 0.365, 1.435, 9.064, 0.061, 0.475, 2.483, 9.871, 0.230, 2.348, 10.024, 41.242, 1.035, 10.293, 42.015, 185.468


## Prefill

| batch | seq | ours p50 (ms) | SDPA p50 (ms) | speedup vs SDPA | ours TFLOP/s | % measured HBM | max abs vs ref |
|---|---|---|---|---|---|---|---|
| 1 | 512 | 0.233 | 0.056 | 0.24x | 9.2509 | 19.5% | not computed |
| 1 | 1024 | 0.357 | 0.152 | 0.42x | 24.0574 | 25.4% | not computed |
| 1 | 2048 | 0.840 | 0.631 | 0.75x | 40.9463 | 21.6% | not computed |
| 1 | 4096 | 3.285 | 3.081 | 0.94x | 41.8446 | 11.0% | not computed |

FlashAttention-2 latency (ms), where available: 0.070, 0.164, 0.742, 2.710


## Autotuning

- `decode` B1_H32_Hkv8_D128_P16_L128_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 3, 'split_k': 1}`; best 0.1748 ms, worst feasible 0.2194 ms (1.26x)
- `decode` B1_H32_Hkv8_D128_P16_L1024_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 3, 'split_k': 8}`; best 0.2193 ms, worst feasible 0.2918 ms (1.33x)
- `decode` B1_H32_Hkv8_D128_P16_L4096_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 8}`; best 0.3075 ms, worst feasible 0.6582 ms (2.14x)
- `decode` B1_H32_Hkv8_D128_P16_L16384_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 8}`; best 0.6974 ms, worst feasible 2.5294 ms (3.63x)
- `decode` B8_H32_Hkv8_D128_P16_L128_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 3, 'split_k': 1}`; best 0.1953 ms, worst feasible 0.2419 ms (1.24x)
- `decode` B8_H32_Hkv8_D128_P16_L1024_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 8}`; best 0.3980 ms, worst feasible 0.6174 ms (1.55x)
- `decode` B8_H32_Hkv8_D128_P16_L4096_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 2}`; best 1.1794 ms, worst feasible 2.2191 ms (1.88x)
- `decode` B8_H32_Hkv8_D128_P16_L16384_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 3, 'split_k': 8}`; best 4.5256 ms, worst feasible 8.5767 ms (1.90x)
- `decode` B32_H32_Hkv8_D128_P16_L128_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 3, 'split_k': 1}`; best 0.2783 ms, worst feasible 0.3950 ms (1.42x)
- `decode` B32_H32_Hkv8_D128_P16_L1024_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 1}`; best 1.1232 ms, worst feasible 2.0190 ms (1.80x)
- `decode` B32_H32_Hkv8_D128_P16_L4096_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 4}`; best 4.4540 ms, worst feasible 8.5091 ms (1.91x)
- `decode` B32_H32_Hkv8_D128_P16_L16384_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 8}`; best 17.9112 ms, worst feasible 34.0990 ms (1.90x)
- `decode` B128_H32_Hkv8_D128_P16_L128_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 1}`; best 0.6354 ms, worst feasible 1.1075 ms (1.74x)
- `decode` B128_H32_Hkv8_D128_P16_L1024_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 2, 'split_k': 4}`; best 4.5145 ms, worst feasible 8.8990 ms (1.97x)
- `decode` B128_H32_Hkv8_D128_P16_L4096_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 3, 'split_k': 8}`; best 18.7607 ms, worst feasible 36.3218 ms (1.94x)
- `decode` B128_H32_Hkv8_D128_P16_L16384_sk1: 16 enumerated, 16 feasible; winner `{'BLOCK_M': 1, 'BLOCK_N': 16, 'num_warps': 4, 'num_stages': 3, 'split_k': 8}`; best 98.6424 ms, worst feasible 146.1089 ms (1.48x)
- `prefill` B1_H32_Hkv8_D128_Lq512_Lk512_c1: 36 enumerated, 30 feasible; winner `{'BLOCK_M': 128, 'BLOCK_N': 64, 'num_warps': 8, 'num_stages': 3, 'split_k': 1}`; best 0.2350 ms, worst feasible 0.3217 ms (1.37x)
- `prefill` B1_H32_Hkv8_D128_Lq1024_Lk1024_c1: 36 enumerated, 30 feasible; winner `{'BLOCK_M': 128, 'BLOCK_N': 64, 'num_warps': 8, 'num_stages': 3, 'split_k': 1}`; best 0.3600 ms, worst feasible 0.6256 ms (1.74x)
- `prefill` B1_H32_Hkv8_D128_Lq2048_Lk2048_c1: 36 enumerated, 30 feasible; winner `{'BLOCK_M': 128, 'BLOCK_N': 64, 'num_warps': 8, 'num_stages': 3, 'split_k': 1}`; best 0.9074 ms, worst feasible 2.0075 ms (2.21x)
- `prefill` B1_H32_Hkv8_D128_Lq4096_Lk4096_c1: 36 enumerated, 30 feasible; winner `{'BLOCK_M': 128, 'BLOCK_N': 64, 'num_warps': 8, 'num_stages': 2, 'split_k': 1}`; best 3.2870 ms, worst feasible 7.4109 ms (2.25x)

## Occupancy

**Analytic upper bound, not profiled** (ncu unavailable). Estimated occupancy: 37.5%; smem/block 16448 B, smem/SM 102400 B. Register usage is unknown.

## Numerics

| path | dtype | max abs | mean abs | max rel | tolerance | passed | note |
|---|---|---|---|---|---|---|---|
| paged_reference_fp32 | float32 | 0.000000 | 0.000000 | 0.000000 | 0.0000 | yes | fp32 reference vs itself (sanity) |
| paged_storage_fp16 | float16 | 0.000120 | 0.000013 | 0.009820 | 0.0200 | yes | fp32 reference with 16-bit cache/query storage; output cast back to 16-bit |
| paged_storage_bf16 | bfloat16 | 0.000955 | 0.000106 | 0.066402 | 0.0500 | yes | fp32 reference with 16-bit cache/query storage; output cast back to 16-bit |
| prefill_storage_fp16 | float16 | 0.000237 | 0.000010 | 0.043582 | 0.0200 | yes | fp32 reference prefill with 16-bit inputs; output cast back to 16-bit |
| prefill_storage_bf16 | bfloat16 | 0.001871 | 0.000080 | 0.296196 | 0.0500 | yes | fp32 reference prefill with 16-bit inputs; output cast back to 16-bit |
| kv_int8 | int8 | 0.003039 | 0.000503 | 0.481686 | 0.0500 | yes | KV cache quantised per (page, KV-head), dequantised to fp32, then fp32 reference attention |
| kv_fp8_e4m3fn | fp8_e4m3fn | 0.022083 | 0.001416 | 1.237963 | 0.0500 | yes | KV cache quantised per (page, KV-head), dequantised to fp32, then fp32 reference attention |
| split_k_4_cpu_fallback | float32 | 0.000000 | 0.000000 | 0.000000 | 0.0000 | yes | CPU fallback ignores split_k (identical reference path); the GPU split-K LSE merge is validated by tests/test_decode.py |
| triton_decode | float16/bf16 | n/a | n/a | n/a | n/a | skipped | GPU kernel numerics are covered by tests/test_prefill.py and tests/test_decode.py |
| triton_prefill | float16/bf16 | n/a | n/a | n/a | n/a | skipped | GPU kernel numerics are covered by tests/test_prefill.py and tests/test_decode.py |
| native_cuda_decode | float16/bf16 | n/a | n/a | n/a | n/a | skipped | CUDA C++ baseline not built (build not attempted) |


## Test suite

- pytest: `216 passed, 3 warnings in 15.99s`
- collection: `not recorded`
- ruff: `see results/tests.txt`

## Roofline

![roofline](roofline.png)

- Plot points: 75 measured rows; data in `roofline_data.csv`.
- Arithmetic intensity and FLOPs use the analytic formulas in `flashattn_tile/autotune.py`; GPU latency is the median of measured CUDA-event iterations, CPU latency is the minimum (see the hardware note).
- The roof uses DRAM bandwidth. Points above it can occur for small working sets that fit in CPU/GPU cache; the DRAM roof is not a hard ceiling for cache-resident data.

