# Progress

| Phase | Status |
| --- | --- |
| Run the Triton kernels on a GPU | Done. 234 tests pass on an NVIDIA L4 |
| Strong baselines | Done. SDPA and FlashAttention-2, with % of peak. vLLM was not run |
| Autotune | Done. 31 shapes, geometric mean gain 1.25x for prefill and 1.65x for decode |
| Profile decode with `ncu` | Done on a Google Cloud L4. Fixing repeated page reads made decode up to 2.7x faster |
| CUDA C++ path | Done. Builds with nvcc and matches Triton |
| Restructure the README | Done |

FlashAttention-2 is faster at every measured size. Fixed on the way: the tuning file was read on every kernel call, the tuner
ruled out settings that fit, and `scripts/benchmark.py` crashed on the GPU.
