#!/usr/bin/env python
"""Profile the paged decode kernel with Nsight Compute (needs root on the host for the counters).

    python scripts/profile_decode.py                 # profiles every case, writes results/ncu_decode.json
    python scripts/profile_decode.py --launch 16 1 4 # one decode call; this is what ncu runs
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BATCH, CONTEXT, HEADS, KV_HEADS, DIM = 32, 16384, 32, 8, 128
# page size, pages read per loop step, warps. The first is the old tuned setting.
CASES = [(16, 1, 4), (16, 1, 2), (16, 2, 2), (64, 1, 4), (64, 1, 2)]
SECTIONS = ("SpeedOfLight", "MemoryWorkloadAnalysis", "Occupancy", "SchedulerStats", "WarpStateStats")
KEEP = {
    "gpu__time_duration.sum": "time_ns",
    "gpu__dram_throughput.max.pct_of_peak_sustained_elapsed": "dram_pct_of_peak",
    "dram__bytes_read.sum": "dram_bytes_read",
    "lts__t_sector_hit_rate.pct": "l2_hit_pct",
    "l1tex__t_sector_hit_rate.pct": "l1_hit_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_pct_of_peak",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "warp_occupancy_pct",
    "smsp__average_warp_latency_per_inst_issued.ratio": "cycles_per_instruction_per_warp",
}


def launch(page_size: int, pages_per_step: int, num_warps: int) -> None:
    import torch

    from flashattn_tile.kernels.decode import paged_decode_attention
    from flashattn_tile.paging import allocate

    cache = allocate(BATCH, CONTEXT, KV_HEADS, DIM, page_size, dtype=torch.float16, device="cuda")
    cache.k_cache.normal_(0.0, 0.2)
    cache.v_cache.normal_(0.0, 0.2)
    cache.seq_lens[:] = CONTEXT
    q = (torch.randn(BATCH, HEADS, DIM, device="cuda") * 0.2).half()
    config = {
        "split_k": 1, "num_warps": num_warps, "num_stages": 2, "pages_per_step": pages_per_step,
    }
    paged_decode_attention(q, cache, config=config)
    torch.cuda.synchronize()


def profile(page_size: int, pages_per_step: int, num_warps: int) -> dict:
    # Leave the clocks alone, so the profile matches the benchmarks.
    command = ["ncu", "--csv", "--page", "raw", "--print-units", "base", "--clock-control", "none"]
    command += ["--kernel-name", "regex:_decode_paged"]
    for section in SECTIONS:
        command += ["--section", section]
    command += ["--metrics", "group:smsp__pcsamp_warp_stall_reasons,dram__bytes_read.sum"]
    command += [sys.executable, __file__, "--launch", *map(str, (page_size, pages_per_step, num_warps))]
    done = subprocess.run(command, capture_output=True, text=True)
    lines = [line for line in done.stdout.splitlines() if line.startswith('"')]
    if len(lines) < 3:
        raise SystemExit(f"ncu gave no data:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    header, _units, row = list(csv.reader(io.StringIO("\n".join(lines))))[:3]
    raw = dict(zip(header, row, strict=False))
    out: dict = {"page_size": page_size, "pages_per_step": pages_per_step, "num_warps": num_warps,
                 "kernel": raw["Kernel Name"]}
    for metric, name in KEEP.items():
        if raw.get(metric):
            out[name] = float(raw[metric].replace(",", ""))
    samples = {
        key.removeprefix("smsp__pcsamp_warps_issue_stalled_"): float(value.replace(",", ""))
        for key, value in raw.items()
        if key.startswith("smsp__pcsamp_warps_issue_stalled_") and "not_issued" not in key and value
    }
    total = sum(samples.values())
    if total:
        ranked = sorted(samples.items(), key=lambda item: -item[1])
        out["warp_time_pct"] = {k: round(100 * v / total, 1) for k, v in ranked if v / total >= 0.005}
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", nargs=3, type=int)
    args = parser.parse_args()
    if args.launch:
        launch(*args.launch)
        return 0
    version = subprocess.run(["ncu", "--version"], capture_output=True, text=True).stdout.split("Version ")[-1]
    shape = {"batch": BATCH, "context": CONTEXT, "heads": HEADS, "kv_heads": KV_HEADS, "head_dim": DIM}
    report = {"ncu": version.split()[0], "shape": shape, "cases": [profile(*case) for case in CASES]}
    (ROOT / "results" / "ncu_decode.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["cases"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
