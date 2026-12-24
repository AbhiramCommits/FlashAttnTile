# FlashAttnTile

Paged-attention kernels for LLM inference, written in Triton, with a small CUDA C++ version for reference.
Prefill handles variable-length batches, GQA/MQA and causal masks. Decode reads a paged KV cache directly, can split long
contexts across programs, and supports INT8/FP8 caches. Both are available as PyTorch custom ops.

Measured on one NVIDIA L4 (121 TFLOP/s FP16 and 300 GB/s by the data sheet) with PyTorch 2.8 and Triton 3.4.

## Results

FlashAttention-2 is faster than these kernels at every size I measured. The gap is smallest for long prompts and large
cache pages. Decode beats PyTorch's `scaled_dot_product_attention` (SDPA) once there is enough work per call.

All runs use fp16, 32 query heads, 8 KV heads and head size 128. Times are medians with the L2 cache flushed. SDPA has no
GQA support, so it gets K/V copied out to 32 heads.

### Prefill, batch 1 (TFLOP/s)

| Tokens | This repo | SDPA | FlashAttention-2 | This repo, % of peak | vs SDPA | vs FlashAttention-2 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8.1 | 21.6 | 27.7 | 7% | 0.37x | 0.29x |
| 2048 | 37.7 | 51.1 | 58.5 | 31% | 0.74x | 0.64x |
| 8192 | 47.5 | 52.4 | 56.1 | 39% | 0.91x | 0.85x |

### Decode, one new token, 16-token pages

| Batch | Context | This repo (ms) | SDPA (ms) | FlashAttention-2 (ms) | This repo (GB/s) | % of peak | vs SDPA | vs FlashAttention-2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 0.25 | 0.10 | 0.04 | 17 | 6% | 0.40x | 0.15x |
| 1 | 16384 | 0.75 | 1.17 | 0.38 | 89 | 30% | 1.56x | 0.50x |
| 8 | 16384 | 4.70 | 9.50 | 2.29 | 114 | 38% | 2.02x | 0.49x |
| 32 | 16384 | 18.10 | 33.38 | 9.75 | 119 | 40% | 1.84x | 0.54x |
| 128 | 4096 | 19.64 | 32.95 | 8.76 | 109 | 36% | 1.68x | 0.45x |

SDPA and FlashAttention-2 read a contiguous cache here, and copying the pages into one is not included in their times.

Page size matters most. At batch 32 and 4096 tokens:

| Page size | GB/s | % of peak | vs FlashAttention-2 |
|---:|---:|---:|---:|
| 8 | 77 | 26% | 0.36x |
| 16 | 119 | 40% | 0.55x |
| 32 | 167 | 56% | 0.78x |
| 64 | 194 | 65% | 0.90x |

### Tuning

`scripts/autotune_gpu.py` tries every launch setting that fits in shared memory, for 31 shapes. Compared with the default
settings, prefill gained 1.07x to 1.46x (geometric mean 1.29x), mostly from 128-row blocks and 8 warps. Decode gained up to 2.48x
(1.24x), mostly from splitting long contexts at batch 1.

The other shapes, bf16 and CUDA C++ times are in `results/benchmark_*_gpu.csv`, `results/bench_*.csv` and `results/autotune_gpu.csv`.

## Validated and not validated

Validated on the L4 (216 tests, `results/tests.txt`):

- Prefill, decode and quantized kernels match an fp32 reference across fp16/bf16, MHA/GQA/MQA, causal on and off, odd lengths and mixed batches.
- The CUDA C++ kernel compiles and matches the Triton one. It is a readable reference: about 2x slower at large batches.
- The decode loop runs under `torch.compile(fullgraph=True)`.

Not validated:

- Hardware counters. RunPod denies access to them, so `ncu` fails with `ERR_NVGPUCTRPERM` and there is no stall or occupancy data.
- vLLM, or any end-to-end serving.
- Any GPU other than the L4.

## How to run

```bash
pip install -e ".[dev]"
pytest -q                          # GPU tests skip without CUDA, Triton or nvcc
python scripts/autotune_gpu.py     # writes flashattn_tile/tuned_configs.json
python scripts/benchmark_gpu.py    # tables above; add `flash-attn` for that column
python scripts/benchmark.py --mode both
```

## Limitations

- Inference only, and one new token per sequence in decode.
- Tuned settings are stored per shape for the L4. Other shapes use the defaults.

Design notes are in `docs/kernel_design.md`.

## What I learned

- My tuner was hiding my best settings. It overestimated shared memory and threw out 32 of 36 prefill settings, so I had
  concluded that block size didn't matter. With the right estimate, prefill got up to 1.46x faster.
- A small cost on every call can ruin a benchmark. My kernels re-read their settings file on each call, which made short decodes
  look more than 30 times slower on a network drive.
- A strong baseline changed my conclusion. Beating SDPA at decode looked good until I added FlashAttention-2, which was faster everywhere.
- For decode, how the cache is laid out mattered more than how the kernel is launched. Going from 8-token to 64-token pages gave
  2.5x the bandwidth.
