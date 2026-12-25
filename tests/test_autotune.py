"""Tests for analytic roofline math, config-space filtering, and persistence."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import torch

from flashattn_tile import autotune as at


def test_flops_causal_and_noncausal():
    # 4 * H * D * pairs
    assert at.flops_attention(1, 4, 2, 3, causal=False) == 4 * 1 * 4 * 6
    # pairs = 2 * (3 - 2) + 2 * 3 // 2 = 5
    assert at.flops_attention(1, 4, 2, 3, causal=True) == 4 * 1 * 4 * 5
    assert at.flops_attention(8, 128, 1, 4096, causal=True, batch=4) == (
        4 * 4 * 8 * 128 * 4096
    )


def test_flops_varlen_sums_sequences():
    total = at.flops_attention_varlen(2, 8, [1, 4], [10, 4], causal=True)
    expected = at.flops_attention(2, 8, 1, 10, causal=True) + at.flops_attention(
        2, 8, 4, 4, causal=True
    )
    assert total == expected
    with pytest.raises(ValueError):
        at.flops_attention_varlen(2, 8, [1], [1, 2])


def test_bytes_decode_dominated_by_kv():
    nbytes = at.bytes_attention("decode", 8, 1, 4096, 32, 8, 128, elem_bytes=2)
    kv = 8 * 4096 * 8 * 128 * 2 * 2
    q = 8 * 32 * 128 * 2
    assert nbytes == kv + 2 * q
    ai = at.arithmetic_intensity(
        at.flops_attention(32, 128, 1, 4096, causal=True, batch=8), nbytes
    )
    # 4 FLOPs per KV pair, 4 bytes per KV pair, times GQA group size 4 -> ~4.
    assert 3.0 < ai < 5.0


def test_bytes_prefill_and_invalid_mode():
    nbytes = at.bytes_attention("prefill", 1, 1024, 1024, 32, 8, 128, 2)
    expected = 2 * (1024 * 32 * 128 * 2) + 1024 * 8 * 128 * 2 * 2
    assert nbytes == expected
    with pytest.raises(ValueError):
        at.bytes_attention("backward", 1, 1, 1, 1, 1, 1)
    with pytest.raises(ValueError):
        at.bytes_attention("decode", 1, 2, 4, 1, 1, 1)


def test_config_space_counts_and_smem_filtering():
    prefill = at.build_config_space("prefill", 128, 2, smem_limit=10**9)
    decode = at.build_config_space("decode", 128, 2, page_size=16, smem_limit=10**9)
    assert len(prefill) == 3 * 3 * 2 * 2
    # 4 warp counts, 2 stage counts, and 4 split-K values plus 2 and 4 pages per step
    assert len(decode) == 4 * 2 * (4 + 2)
    assert all(c.smem_bytes > 0 for c in prefill.candidates)

    tight = at.build_config_space("decode", 128, 2, page_size=16, smem_limit=20_000)
    feasible = tight.feasible()
    assert 0 < len(feasible) < len(tight)
    assert all(c.smem_bytes <= 20_000 for c in feasible)
    assert tight.to_dict()["feasible"] == len(feasible)

    none = at.build_config_space("decode", 128, 2, page_size=16, smem_limit=1)
    assert none.feasible() == []


def test_smem_grows_with_stages():
    two = at.prefill_smem_bytes(64, 64, 128, 2, 2)
    three = at.prefill_smem_bytes(64, 64, 128, 2, 3)
    assert three > two
    assert at.decode_smem_bytes(16, 128, 2, 2) < at.decode_smem_bytes(32, 128, 2, 2)


def test_autotune_ranks_and_reports_metrics():
    calls = {"n": 0}

    def runner(cfg):
        calls["n"] += 1
        # Cheap deterministic work; only relative ordering matters.
        for _ in range(cfg["split_k"] * 100):
            pass

    candidates = [
        at.TuneConfig(1, 16, 4, 2, 1, 16_448),
        at.TuneConfig(1, 16, 4, 3, 8, 24_640),
    ]
    problem = {
        "kind": "decode",
        "signature": "unit-test",
        "runner": runner,
        "flops": 1_000_000,
        "bytes": 2_000_000,
    }
    df = at.autotune(problem, candidates, warmup=1, iters=3, hbm_gbs=50.0, save=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert df.iloc[0]["latency_ms"] <= df.iloc[1]["latency_ms"]
    assert df.iloc[0]["rank"] == 1
    for column in ("tflops", "gbytes_per_s", "pct_measured_hbm", "arithmetic_intensity"):
        assert column in df
    assert df.iloc[0]["arithmetic_intensity"] == pytest.approx(0.5)
    assert calls["n"] == 2 * (1 + 3)


def test_save_and_load_best_config(tmp_path, monkeypatch):
    path = tmp_path / "tuned_configs.json"
    monkeypatch.setattr(at, "TUNED_CONFIGS_PATH", path)
    assert at.best_config("decode", "sig") is None
    cfg = {"BLOCK_M": 1, "BLOCK_N": 16, "num_warps": 4, "num_stages": 2, "split_k": 4}
    at.save_best("decode", "sig", cfg, {"latency_ms": 0.5})
    assert at.best_config("decode", "sig") == cfg
    stored = json.loads(path.read_text())
    assert stored["configs"]["decode:sig"]["metrics"]["latency_ms"] == 0.5


def test_time_callable_rejects_bad_iters():
    with pytest.raises(ValueError):
        at.time_callable(lambda: None, warmup=0, iters=1)


def test_cpu_run_keeps_the_note_of_a_tuned_store(tmp_path, monkeypatch):
    import json

    from flashattn_tile import autotune

    store = tmp_path / "tuned_configs.json"
    monkeypatch.setattr(autotune, "TUNED_CONFIGS_PATH", store)
    autotune.initialize_store("nothing tuned")
    assert json.loads(store.read_text())["_meta"]["note"] == "nothing tuned"
    autotune.save_best("decode", "sig", {"BLOCK_N": 64})
    before = store.read_text()
    autotune.initialize_store("nothing tuned")
    assert store.read_text() == before


def test_best_config_reads_the_store_once(tmp_path, monkeypatch):
    """The kernels look their config up on every launch, so it must not touch the disk."""
    monkeypatch.setattr(at, "TUNED_CONFIGS_PATH", tmp_path / "tuned_configs.json")
    at.save_best("decode", "sig", {"split_k": 4})
    reads = []
    load = at._load_store
    monkeypatch.setattr(at, "_load_store", lambda path=None: reads.append(1) or load(path))
    for _ in range(5):
        assert at.best_config("decode", "sig") == {"split_k": 4}
    assert len(reads) == 1
    at.best_config("decode", "sig")["split_k"] = 99
    assert at.best_config("decode", "sig") == {"split_k": 4}
    at.save_best("decode", "sig", {"split_k": 8})
    assert at.best_config("decode", "sig") == {"split_k": 8}


def test_tuner_configs_are_accepted_by_the_kernels():
    from flashattn_tile.kernels import decode, prefill

    for kind, kernel in (("decode", decode), ("prefill", prefill)):
        for cfg in at.build_config_space(kind, 128, 2, 16, smem_limit=1 << 30).candidates:
            picked = {key: cfg.kernel_dict()[key] for key in kernel.DEFAULT_CONFIG}
            assert kernel._resolve_config(picked, "sig") == picked


def test_default_prefill_config_is_a_candidate_on_a_100_kb_card():
    from flashattn_tile.kernels.prefill import DEFAULT_CONFIG

    space = at.build_config_space("prefill", 128, 2, smem_limit=101_376)
    feasible = [{key: c.kernel_dict()[key] for key in DEFAULT_CONFIG} for c in space.feasible()]
    assert DEFAULT_CONFIG in feasible
    assert len(feasible) == 30


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("head_dim", [64, 128])
def test_prefill_smem_matches_the_compiled_kernel(monkeypatch, head_dim):
    from flashattn_tile.kernels import prefill

    if not prefill.HAS_TRITON:
        pytest.skip("needs Triton")
    kernel, compiled = prefill._fwd_varlen_kernel, []

    class Recorder:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: compiled.append(kernel[grid](*args, **kwargs))

    monkeypatch.setattr(prefill, "_fwd_varlen_kernel", Recorder())
    q = torch.randn(256, 4, head_dim, device="cuda", dtype=torch.float16)
    offsets = torch.tensor([0, 256], dtype=torch.int32, device="cuda")
    for block_m, block_n, stages in [(32, 32, 2), (32, 64, 3), (64, 64, 2), (128, 64, 2)]:
        config = {"BLOCK_M": block_m, "BLOCK_N": block_n, "num_warps": 4, "num_stages": stages}
        prefill.prefill_attention(q, q, q, offsets, offsets, 256, 256, config=config)
        assert compiled[-1].metadata.shared == at.prefill_smem_bytes(
            block_m, block_n, head_dim, 2, stages
        )
