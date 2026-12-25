# FlashAttnTile

Paged-attention kernels for LLM inference, written in Triton, with a small CUDA C++ version for reference.
Prefill handles variable-length batches, GQA/MQA and causal masks. Decode reads a paged KV cache directly, can split long
contexts across programs, and supports INT8/FP8 caches. Both are available as PyTorch custom ops.

Measured on one NVIDIA L4 (121 TFLOP/s FP16 and 300 GB/s by the data sheet) with PyTorch 2.8 and Triton 3.4.

## Results

FlashAttention-2 is faster than these kernels at every size I measured. The gap is smallest for long prompts and for
decode with large batches. Decode beats PyTorch's `scaled_dot_product_attention` (SDPA) once there is enough work per call.

All runs use fp16, 32 query heads, 8 KV heads and head size 128. Times are medians with the L2 cache flushed. SDPA has no
GQA support, so it gets K/V copied out to 32 heads.

### Prefill, batch 1 (TFLOP/s)

| Tokens | This repo | SDPA | FlashAttention-2 | This repo, % of peak | vs SDPA | vs FlashAttention-2 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4.7 | 21.4 | 27.6 | 4% | 0.22x | 0.17x |
| 2048 | 31.4 | 47.2 | 56.5 | 26% | 0.67x | 0.56x |
| 8192 | 45.1 | 51.6 | 53.7 | 37% | 0.88x | 0.84x |

### Decode, one new token, 16-token pages

"Before" is the version from before the profiling work below, measured on the same machine.

| Batch | Context | Before (ms) | This repo (ms) | SDPA (ms) | FlashAttention-2 (ms) | This repo (GB/s) | % of peak | vs SDPA | vs FlashAttention-2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 0.49 | 0.45 | 0.10 | 0.04 | 9 | 3% | 0.23x | 0.08x |
| 1 | 16384 | 1.01 | 0.82 | 1.17 | 0.38 | 82 | 27% | 1.44x | 0.47x |
| 8 | 16384 | 4.59 | 2.63 | 8.85 | 2.29 | 205 | 68% | 3.37x | 0.87x |
| 32 | 16384 | 18.21 | 11.38 | 34.81 | 8.97 | 189 | 63% | 3.06x | 0.79x |
| 128 | 4096 | 18.62 | 13.03 | 35.72 | 8.89 | 165 | 55% | 2.74x | 0.68x |

SDPA and FlashAttention-2 read a contiguous cache here, and copying the pages into one is not included in their times.
Every call to these kernels costs about 0.4 ms on this machine before any real work, so short contexts at batch 1 lose badly.

Page size used to matter most. At batch 32 and 4096 tokens:

| Page size | Before (GB/s) | Now (GB/s) | % of peak | vs FlashAttention-2 |
|---:|---:|---:|---:|---:|
| 8 | 77 | 210 | 70% | 0.98x |
| 16 | 117 | 191 | 64% | 0.89x |
| 32 | 170 | 190 | 63% | 0.89x |
| 64 | 193 | 192 | 64% | 0.90x |

### What limits decode

Hardware counters from Nsight Compute, for batch 32, 16384 tokens and 16-token pages (`results/ncu_decode.json`). The cache
holds 2.1 GB.

| Setting | Kernel time | DRAM read | DRAM throughput, % of peak | L2 hit rate | Warp slots used | Main reasons warps wait |
|---|---:|---:|---:|---:|---:|---|
| 4 warps, 1 page per step (before) | 16.1 ms | 4.5 GB | 93% | 52% | 74% | memory 43%, shared-memory queue 18%, barrier 17% |
| 2 warps, 1 page per step | 10.8 ms | 2.7 GB | 85% | 72% | 54% | memory 75%, short dependencies 6%, barrier 6% |
| 2 warps, 2 pages per step | 9.5 ms | 2.8 GB | 96% | 72% | 41% | memory 81%, issue delay 6%, barrier 4% |

Decode is limited by memory bandwidth, but the old setting spent half of it reading the same data again. Four query heads
share each page and run as separate programs, and with 4 warps the page had often left the L2 cache before the last one
needed it. Two changes followed:

- The tuner now tries 1 and 2 warps. It had only tried 4 and 8.
- The kernel can read several pages per loop step, which means fewer reductions across warps.

Across the 29 decode shapes measured before and after, the change ranges from 0.92x to 2.72x (geometric mean 1.34x). The
one clear loss is batch 1 at 4096 tokens.

### Tuning

`scripts/autotune_gpu.py` tries every launch setting that fits in shared memory, for 31 shapes. Compared with the default
settings, prefill gained 1.02x to 1.43x (geometric mean 1.25x), mostly from 128-row blocks and 8 warps. Decode gained 1.01x
to 3.27x (1.65x), and 19 of 21 decode shapes did best with 1 or 2 warps.

The other shapes and bf16 are in `results/benchmark_*_gpu.csv` and `results/autotune_gpu.csv`. `results/bench_*.csv`, with the
CUDA C++ times, is from before the decode change.

## Validated and not validated

Validated on the L4 (234 tests, `results/tests.txt`):

- Prefill, decode and quantized kernels match an fp32 reference across fp16/bf16, MHA/GQA/MQA, causal on and off, odd lengths and mixed batches.
- Hardware counters for decode at one shape. Three repeats agreed within 1% (`results/ncu_decode_repeats.txt`).
- The CUDA C++ kernel matched the Triton one on an earlier machine. It did not build on the latest one, so its 6 tests were
  skipped there. It is a readable reference and slower than Triton at large batches.
- The decode loop runs under `torch.compile(fullgraph=True)`.

Not validated:

- Hardware counters for prefill.
- vLLM, or any end-to-end serving.
- Any GPU other than the L4.

## How to run

```bash
pip install -e ".[dev]"
pytest -q                          # GPU tests skip without CUDA, Triton or nvcc
python scripts/autotune_gpu.py     # writes flashattn_tile/tuned_configs.json
python scripts/benchmark_gpu.py    # tables above; add `flash-attn` for that column
python scripts/benchmark.py --mode both
sudo -E python scripts/profile_decode.py   # Nsight Compute counters; needs root on the host
```

## Limitations

- Inference only, and one new token per sequence in decode.
- Tuned settings are stored per shape for the L4. Other shapes use the defaults, which still launch decode with 4 warps.
- Quantized and grouped decode still read one page per step.

Design notes are in `docs/kernel_design.md`.

## What I learned

- My tuner was hiding my best settings. It overestimated shared memory and threw out 32 of 36 prefill settings, so I had
  concluded that block size didn't matter. With the right estimate, prefill got up to 1.46x faster.
- A small cost on every call can ruin a benchmark. My kernels re-read their settings file on each call, which made short decodes
  look more than 30 times slower on a network drive.
- A strong baseline changed my conclusion. Beating SDPA at decode looked good until I added FlashAttention-2, which was faster everywhere.
- "Limited by memory bandwidth" was only half the answer. The counters showed the memory running at 93% of its peak, which
  looked like the end of the road. They also showed 4.5 GB read for a 2.1 GB cache. Reading each page fewer times made decode
  1.6x faster on the same shape.
- A tuner only finds what I let it try. Mine started at 4 warps, and 1 or 2 turned out best for 19 of 21 decode shapes. I had
  blamed small pages for slow decode, and most of that was this setting.
