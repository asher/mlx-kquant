#!/usr/bin/env python3
"""KQuantSwitchLinear sorted per-expert GEMM arm.

Prefill-shaped sorted calls (x [B,1,K], ascending 1-D indices) route to
_sorted_expert_gemm: one kq.quantized_matmul per expert segment instead of
gather_qmm's per-row matvec. Compared against the stock gather path
(KQ_SWITCH_GEMM_MIN_ROWS=0) on the codecs deepseek-v4 uses.

Usage: test_switch_gemm.py
"""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from mlx_kquant.nn import KQuantSwitchLinear

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
E, N, K = 8, 128, 512


def _synth_iq2xxs_wire(rng, n_rows):
    bpb = 66
    n_blocks = n_rows * (K // 256)
    wire = rng.integers(0, 256, size=(n_blocks, bpb), dtype=np.uint8)
    d = rng.uniform(0.02, 0.08, n_blocks).astype(np.float16)
    wire[:, 0:2] = d.view(np.uint8).reshape(n_blocks, 2)
    return wire.reshape(n_rows, (K // 256) * bpb)


def _synth_native_fp_wire(rng, codec, n_rows):
    bpb, wpb = (17, 32) if codec == "mxfp4" else (36, 64)
    n_blocks = n_rows * (K // wpb)
    wire = rng.integers(0, 256, size=(n_blocks, bpb), dtype=np.uint8)
    if codec == "mxfp4":
        wire[:, 0] = rng.integers(121, 132, n_blocks, dtype=np.uint8)
    else:
        wire[:, 0:4] = rng.integers(0x30, 0x41, (n_blocks, 4), dtype=np.uint8)
    return wire.reshape(n_rows, (K // wpb) * bpb)


def _make_switch(codec):
    if codec == "iq2_xxs":
        rng = np.random.default_rng(5)
        wire = np.stack([_synth_iq2xxs_wire(rng, N) for _ in range(E)], 0)
    elif codec in ("mxfp4", "nvfp4"):
        rng = np.random.default_rng(5)
        wire = np.stack([_synth_native_fp_wire(rng, codec, N) for _ in range(E)], 0)
    else:
        path = os.path.join(FIX, f"{codec}_moe.npz")
        if not os.path.exists(path):
            pytest.skip(f"missing fixture {path}")
        wire = np.load(path)["wire"].astype(np.uint8)
        reps = -(-E // wire.shape[0])
        wire = np.ascontiguousarray(np.tile(wire, (reps, 1, 1))[:E])
    ne, nn_, _ = wire.shape
    sw = KQuantSwitchLinear(
        num_experts=ne, output_dims=nn_, input_dims=K, bias=False, codec=codec
    )
    sw.weight = mx.array(wire)
    return sw


def _sorted_inputs(rng, rows, experts):
    idx = np.sort(rng.choice(experts, size=rows).astype(np.uint32))
    x = mx.array((rng.standard_normal((rows, 1, K)) * 0.1).astype(np.float32))
    return x.astype(mx.float16), mx.array(idx)


@pytest.mark.parametrize("codec", ["iq2_xxs", "q2_k", "mxfp4", "nvfp4"])
@pytest.mark.parametrize(
    "rows,experts",
    [(1024, list(range(E))), (600, [3]), (777, [0, 2, 7])],
    ids=["all_experts", "single_expert", "sparse_experts"],
)
def test_sorted_expert_gemm_matches_gather(codec, rows, experts, monkeypatch):
    sw = _make_switch(codec)
    rng = np.random.default_rng(rows)
    x, idx = _sorted_inputs(rng, rows, experts)

    monkeypatch.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "512")
    got = sw(x, idx, sorted_indices=True)
    monkeypatch.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "0")
    ref = sw(x, idx, sorted_indices=True)
    mx.eval(got, ref)

    assert got.shape == ref.shape == (rows, 1, N)
    assert got.dtype == ref.dtype
    g = np.array(got.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
    assert rel < 5e-3, f"{codec} rows={rows}: rel {rel:.3e}"


def test_threshold_and_shape_gating(monkeypatch):
    import mlx_kquant.nn as kqnn

    sw = _make_switch("iq2_xxs")
    rng = np.random.default_rng(0)
    x, idx = _sorted_inputs(rng, 64, list(range(E)))
    monkeypatch.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "512")
    # On NAX GPUs big sorted batches defer to gather_qmm's tensor-core leaf;
    # pin that off so the row threshold itself is what routes.
    monkeypatch.setattr(
        kqnn.kq, "nax_gather_enabled", lambda codec: False, raising=False
    )
    calls = []
    orig = sw._sorted_expert_gemm
    monkeypatch.setattr(
        sw, "_sorted_expert_gemm", lambda *a: calls.append(1) or orig(*a)
    )
    mx.eval(sw(x, idx, sorted_indices=True))  # below threshold
    assert not calls
    x2, idx2 = _sorted_inputs(rng, 512, list(range(E)))
    mx.eval(sw(x2, idx2, sorted_indices=True))
    assert len(calls) == 1


def test_nax_deferral(monkeypatch):
    import mlx_kquant as kq

    if not kq.nax_gather_enabled("iq2_xxs"):
        pytest.skip("no NAX gather leaf on this device/build")
    sw = _make_switch("iq2_xxs")
    rng = np.random.default_rng(0)
    monkeypatch.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "512")
    calls = []
    orig = sw._sorted_expert_gemm
    monkeypatch.setattr(
        sw, "_sorted_expert_gemm", lambda *a: calls.append(1) or orig(*a)
    )
    x, idx = _sorted_inputs(rng, 512, list(range(E)))
    # Default on NAX: the sorted arm fires (its seg kernel has a NAX variant).
    mx.eval(sw(x, idx, sorted_indices=True))
    assert len(calls) == 1
    # KQ_GATHER_SEG_NAX=0 (read live): defer to the rhs leaf while reachable.
    monkeypatch.setenv("KQ_GATHER_SEG_NAX", "0")
    mx.eval(sw(x, idx, sorted_indices=True))
    assert len(calls) == 1
    monkeypatch.setenv("KQ_DISABLE_NAX", "1")  # leaf gone: sorted arm fires
    mx.eval(sw(x, idx, sorted_indices=True))
    assert len(calls) == 2


# ------------------------------------------------------- gather_qmm_seg op


def _tile_maps(counts):
    from mlx_kquant.nn import _host_tile_maps

    return _host_tile_maps(counts)


def _counts_to_indices(counts):
    return mx.array(np.repeat(np.arange(len(counts), dtype=np.uint32), counts))


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
@pytest.mark.parametrize("codec", ["iq2_xxs", "q2_k", "q8_0"])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_gather_qmm_seg_matches_loop(codec, dtype):
    import mlx_kquant as kq

    if codec == "q8_0":
        rng = np.random.default_rng(7)
        wf = rng.standard_normal((E, N, K)).astype(np.float32) * 0.1
        from gguf import GGMLQuantizationType as GT
        from gguf import quants

        wire = np.stack(
            [quants.quantize(wf[e], GT.Q8_0).astype(np.uint8) for e in range(E)]
        )
        sw = KQuantSwitchLinear(
            num_experts=E, output_dims=N, input_dims=K, bias=False, codec=codec
        )
        sw.weight = mx.array(wire)
    else:
        sw = _make_switch(codec)
    w, s = sw["weight"], sw["scales"]

    rng = np.random.default_rng(23)
    # Ragged segments: absent experts and partial tiles at every fragment
    # boundary class (1, 17, 63, 96, 129, 200, 48 rows).
    counts = np.zeros(E, dtype=np.int64)
    counts[[0, 1, 2, 3, 4, 5, 7]] = [1, 17, 63, 96, 129, 200, 48]
    rows = int(counts.sum())
    x = mx.array((rng.standard_normal((rows, K)) * 0.1).astype(np.float32)).astype(
        dtype
    )

    refs, start = [], 0
    for e in np.flatnonzero(counts):
        c = int(counts[e])
        refs.append(
            kq.quantized_matmul(
                x[start : start + c], w[e], s, sw.kquant_type, transpose=True
            )
        )
        start += c
    ref = mx.concatenate(refs)

    # host-built maps and GPU-built maps must both match the loop
    for label, maps in (
        ("host", _tile_maps(counts)),
        ("gpu", kq.expert_tile_map(_counts_to_indices(counts), E)),
    ):
        got = kq.gather_qmm_seg(x, w, s, sw.kquant_type, *maps)
        mx.eval(got, ref)
        assert got.shape == (rows, N) and got.dtype == ref.dtype
        g = np.array(got.astype(mx.float32))
        r = np.array(ref.astype(mx.float32))
        rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
        assert rel < 2e-3, f"{codec} {dtype} {label}: rel {rel:.3e}"


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
def test_gather_qmm_seg_unaligned_n():
    import mlx_kquant as kq

    rng = np.random.default_rng(31)
    n_odd = 72  # not a multiple of the kernel's BN=64
    wire = np.stack([_synth_iq2xxs_wire(rng, n_odd) for _ in range(4)], 0)
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    counts = np.array([65, 0, 3, 64], dtype=np.int64)
    rows = int(counts.sum())
    x = mx.array((rng.standard_normal((rows, K)) * 0.1).astype(np.float32)).astype(
        mx.float16
    )
    got = kq.gather_qmm_seg(x, w, s, "iq2_xxs", *_tile_maps(counts))
    refs, start = [], 0
    for e in np.flatnonzero(counts):
        c = int(counts[e])
        refs.append(
            kq.quantized_matmul(
                x[start : start + c], w[e], s, "iq2_xxs", transpose=True
            )
        )
        start += c
    ref = mx.concatenate(refs)
    mx.eval(got, ref)
    g = np.array(got.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
    assert got.shape == (rows, n_odd) and rel < 2e-3, f"rel {rel:.3e}"


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="expert_tile_map is Metal-only.",
)
@pytest.mark.parametrize(
    "counts",
    [
        [1, 63, 64, 129, 200, 0, 0, 32],
        [512],
        [0, 0, 0, 5],
        [64] * 8,
        [65] * 8,
        [1, 7, 8, 9, 16, 17, 48, 96],
    ],
    ids=["ragged", "single", "tiny", "uniform64", "uniform65", "sub_frag"],
)
@pytest.mark.parametrize("tile_rows", [64, 128])
def test_expert_tile_map_matches_host(counts, tile_rows):
    import mlx_kquant as kq
    from mlx_kquant.nn import _host_tile_maps

    counts = np.asarray(counts, dtype=np.int64)
    mh, cnth = _host_tile_maps(counts, tile_rows)
    m, cnt = kq.expert_tile_map(
        _counts_to_indices(counts), len(counts), tile_rows=tile_rows
    )
    mx.eval(m, cnt, mh, cnth)
    cnt, cnth = np.array(cnt), np.array(cnth)
    np.testing.assert_array_equal(cnt, cnth)
    # tile order is unspecified: compare as sorted sets of valid rows
    g = np.array(m)[: cnt[0]]
    r = np.array(mh)[: cnt[0]]

    def order(a):
        return a[np.lexsort(a.T[::-1])]

    np.testing.assert_array_equal(order(g), order(r))


def _nvfp4_wire(rng, experts, n_rows):
    """nvfp4 wire with group scales of 1/64 to 1/32, the range of real
    weights."""
    from kqref import synth_wire

    wire = synth_wire(
        rng, "nvfp4", 36, experts * n_rows * (K // 64), nvfp4_scales=(0x08, 0x11)
    )
    return wire.reshape(experts, n_rows, (K // 64) * 36)


def _nax_ok():
    import mlx_kquant as kq

    return bool(getattr(kq, "nax_gather_enabled", lambda c: False)("iq2_xs"))


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
@pytest.mark.parametrize(
    "codec", ["iq2_xs", "iq3_xxs", "q4_k", "q8_0", "mxfp4", "nvfp4"]
)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_gather_qmm_seg_nax_matches_loop(codec, dtype, monkeypatch):
    """The NAX seg kernel (taken by default on NAX GPUs) matches the
    per-expert loop on ragged segments: absent experts, partial tiles, and
    the IQ codecs the prefill gathers run on. Skipped where the NAX variant
    is unreachable (the ALU kernel is then the only one, covered above)."""
    import mlx_kquant as kq

    # Loop reference on the BM=64 NAX tile, one K walk like the seg kernel.
    # The mid-M split-K route rounds each K slice to the activation dtype,
    # which in bfloat16 alone moves it past the bound.
    monkeypatch.setenv("KQ_QMM_MIDM", "0")
    if not _nax_ok():
        pytest.skip("NAX gather kernels unavailable on this GPU")
    if codec == "q8_0":
        rng = np.random.default_rng(11)
        wf = rng.standard_normal((E, N, K)).astype(np.float32) * 0.1
        from gguf import GGMLQuantizationType as GT
        from gguf import quants

        wire = np.stack(
            [quants.quantize(wf[e], GT.Q8_0).astype(np.uint8) for e in range(E)]
        )
        sw = KQuantSwitchLinear(
            num_experts=E, output_dims=N, input_dims=K, bias=False, codec=codec
        )
        sw.weight = mx.array(wire)
    elif codec in ("iq2_xs", "iq3_xxs"):
        # Random grid/sign bytes with a finite fp16 superblock scale (a random
        # scale field is NaN or Inf often enough to poison the norm check).
        rng = np.random.default_rng(12)
        from mlx_kquant.codec_geometry import CODEC_GEOMETRY, bytes_per_row

        bpb = CODEC_GEOMETRY[codec][2]
        wire = rng.integers(0, 256, (E, N, bytes_per_row(codec, K)), dtype=np.uint8)
        d = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
        for b in range(0, wire.shape[-1], bpb):
            wire[..., b : b + 2] = d
        sw = KQuantSwitchLinear(
            num_experts=E, output_dims=N, input_dims=K, bias=False, codec=codec
        )
        sw.weight = mx.array(wire)
    elif codec == "nvfp4":
        sw = KQuantSwitchLinear(
            num_experts=E, output_dims=N, input_dims=K, bias=False, codec=codec
        )
        sw.weight = mx.array(_nvfp4_wire(np.random.default_rng(12), E, N))
    else:
        sw = _make_switch(codec)
    w, s = sw["weight"], sw["scales"]
    rng = np.random.default_rng(29)
    counts = np.zeros(E, dtype=np.int64)
    counts[[0, 1, 2, 3, 4, 5, 7]] = [1, 17, 63, 96, 129, 200, 48]
    rows = int(counts.sum())
    x = mx.array((rng.standard_normal((rows, K)) * 0.1).astype(np.float32)).astype(
        dtype
    )
    maps = kq.expert_tile_map(_counts_to_indices(counts), E)
    got = kq.gather_qmm_seg(x, w, s, sw.kquant_type, *maps)
    refs, start = [], 0
    for e in np.flatnonzero(counts):
        c = int(counts[e])
        refs.append(
            kq.quantized_matmul(
                x[start : start + c], w[e], s, sw.kquant_type, transpose=True
            )
        )
        start += c
    ref = mx.concatenate(refs)
    mx.eval(got, ref)
    assert got.shape == (rows, N) and got.dtype == ref.dtype
    g = np.array(got.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
    assert rel < 2e-3, f"{codec} {dtype}: rel {rel:.3e}"
    # Every written row is finite and rows past a partial tile were not
    # clobbered: the loop reference covers exactly the mapped rows.
    assert np.isfinite(g).all()


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
def test_gather_qmm_seg_nax_unaligned_n(monkeypatch):
    import mlx_kquant as kq

    # Loop reference on the BM=64 NAX tile, as in the test above.
    monkeypatch.setenv("KQ_QMM_MIDM", "0")
    if not _nax_ok():
        pytest.skip("NAX gather kernels unavailable on this GPU")
    rng = np.random.default_rng(37)
    n_odd = 72
    wire = np.stack([_synth_iq2xxs_wire(rng, n_odd) for _ in range(4)], 0)
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    counts = np.array([65, 0, 3, 64], dtype=np.int64)
    rows = int(counts.sum())
    x = mx.array((rng.standard_normal((rows, K)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    got = kq.gather_qmm_seg(x, w, s, "iq2_xxs", *_tile_maps(counts))
    refs, start = [], 0
    for e in np.flatnonzero(counts):
        c = int(counts[e])
        refs.append(
            kq.quantized_matmul(
                x[start : start + c], w[e], s, "iq2_xxs", transpose=True
            )
        )
        start += c
    ref = mx.concatenate(refs)
    mx.eval(got, ref)
    g = np.array(got.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
    assert got.shape == (rows, n_odd) and rel < 2e-3, f"rel {rel:.3e}"


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
@pytest.mark.parametrize("codec", ["iq2_xs", "iq3_xxs", "nvfp4"])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_gather_qmm_seg_nax_grid_codec_unaligned_n(codec, dtype, monkeypatch):
    """The IQ grid codecs of the prefill gathers and nvfp4, which runs the
    same NAX loader, on an N tail past the last 32-column simdgroup band,
    with tiles of 1, 33 and 65 rows (one live 16-row sub-band, a partial
    second band, a second map tile) and a full tile, all match the
    per-expert loop."""
    import mlx_kquant as kq

    # Loop reference on the BM=64 NAX tile, as in the test above.
    monkeypatch.setenv("KQ_QMM_MIDM", "0")
    if not _nax_ok():
        pytest.skip("NAX gather kernels unavailable on this GPU")
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY, bytes_per_row

    rng = np.random.default_rng(41)
    n_odd = 72
    if codec == "nvfp4":
        wire = _nvfp4_wire(rng, 4, n_odd)
    else:
        bpb = CODEC_GEOMETRY[codec][2]
        wire = rng.integers(0, 256, (4, n_odd, bytes_per_row(codec, K)), dtype=np.uint8)
        d = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
        for b in range(0, wire.shape[-1], bpb):
            wire[..., b : b + 2] = d
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    counts = np.array([1, 33, 65, 64], dtype=np.int64)
    rows = int(counts.sum())
    x = mx.array((rng.standard_normal((rows, K)) * 0.1).astype(np.float32)).astype(
        dtype
    )
    got = kq.gather_qmm_seg(x, w, s, codec, *_tile_maps(counts))
    refs, start = [], 0
    for e in np.flatnonzero(counts):
        c = int(counts[e])
        refs.append(
            kq.quantized_matmul(x[start : start + c], w[e], s, codec, transpose=True)
        )
        start += c
    ref = mx.concatenate(refs)
    mx.eval(got, ref)
    g = np.array(got.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
    assert got.shape == (rows, n_odd) and rel < 2e-3, f"{codec} {dtype}: rel {rel:.3e}"
    assert np.isfinite(g).all()


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
def test_gather_qmm_seg_rejects_bad_inputs():
    import mlx_kquant as kq

    x = mx.zeros((64, K), dtype=mx.float16)
    w = mx.zeros((2, N, 1056), dtype=mx.uint8)  # iq2_xxs bpr for K=4096
    s = mx.zeros((1,), dtype=mx.uint8)
    good = mx.zeros((1, 3), dtype=mx.uint32)
    cnt = mx.zeros((1,), dtype=mx.uint32)
    with pytest.raises(ValueError):  # K mismatch (bpr expands to 4096)
        kq.gather_qmm_seg(x, w, s, "iq2_xxs", good, cnt)
    x_ok = mx.zeros((64, 4096), dtype=mx.float16)
    with pytest.raises(ValueError):  # bad map shape
        kq.gather_qmm_seg(x_ok, w, s, "iq2_xxs", mx.zeros((3,), dtype=mx.uint32), cnt)
    with pytest.raises(ValueError):  # bad counts shape (old multi-map layout)
        kq.gather_qmm_seg(x_ok, w, s, "iq2_xxs", good, mx.zeros((2,), dtype=mx.uint32))
    with pytest.raises(ValueError):  # 3-D x
        kq.gather_qmm_seg(
            mx.zeros((64, 1, 4096), dtype=mx.float16),
            w,
            s,
            "iq2_xxs",
            good,
            cnt,
        )
    with pytest.raises(ValueError):  # expert_tile_map: non-uint32 indices
        kq.expert_tile_map(mx.zeros((8,), dtype=mx.int32), 4)
    with pytest.raises(ValueError):  # tile height other than 64 or 128
        kq.expert_tile_map(mx.zeros((8,), dtype=mx.uint32), 4, tile_rows=96)
    with pytest.raises(ValueError):
        kq.gather_qmm_seg(x_ok, w, s, "iq2_xxs", good, cnt, tile_rows=96)


def _seg_experts(codec, k, seed, n=N):
    """(E, n, bytes_per_row) wire of real-range weights: kq.quantize where
    the codec encodes, else synth_wire's sane scales."""
    from kqref import synth_wire

    import mlx_kquant as kq
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY

    rng = np.random.default_rng(seed)
    _, _, bpb, wpb = CODEC_GEOMETRY[codec]
    if codec == "mxfp4":
        wire = synth_wire(rng, codec, bpb, E * n * (k // wpb))
        return mx.array(wire.reshape(E, n, (k // wpb) * bpb))
    wf = mx.array(rng.standard_normal((E * n, k)).astype(np.float32) * 0.1)
    wq, _ = kq.quantize(wf, codec)
    return wq.reshape(E, n, -1)


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
@pytest.mark.parametrize(
    "codec,k,n",
    [
        ("q4_k", 1024, N),
        ("q6_k", 1024, N),
        ("q3_k", 1024, N),
        ("q4_1", 1024, N),
        ("q8_0", 1024, N),
        ("mxfp4", 1024, N),
        ("q6_k", 1024, 72),
        ("q4_1", 1024, 72),
        ("q8_0", 96, N),
    ],
    ids=[
        "q4_k",
        "q6_k",
        "q3_k",
        "q4_1",
        "q8_0",
        "mxfp4",
        "q6_k_n72",
        "q4_1_n72",
        "q8_0_alu",
    ],
)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_gather_qmm_seg_tile128_matches_tile64(codec, k, n, dtype, monkeypatch):
    """The 128-row tile writes the bits of the 64-row tile under every K
    tile and grid layout: the NAX kernel's four row bands, its 128-deep K
    walk and tile-on-x grid, a partial last column tile at n=72, and on
    k=96 (off the NAX kernel) the ALU kernel's two 64-row halves. Segments
    sit on both sides of every 64- and 128-row boundary. The buffer cache
    is off, so an arm that skips rows cannot read them from a freed
    output of an earlier arm."""
    import mlx_kquant as kq

    w = _seg_experts(codec, k, 43, n)
    s = mx.zeros((1,), dtype=mx.uint8)
    counts = np.array([1, 0, 96, 127, 128, 129, 257, 64], dtype=np.int64)
    idx = _counts_to_indices(counts)
    rng = np.random.default_rng(47)
    x = mx.array(
        (rng.standard_normal((int(counts.sum()), k)) * 0.1).astype(np.float32)
    ).astype(dtype)

    def seg(tile_rows):
        maps = kq.expert_tile_map(idx, E, tile_rows=tile_rows)
        y = kq.gather_qmm_seg(x, w, s, codec, *maps, tile_rows=tile_rows)
        mx.eval(y)
        return y

    mx.eval(x)
    limit = mx.set_cache_limit(0)
    mx.clear_cache()
    try:
        monkeypatch.setenv("KQ_SEG_GX", "0")
        monkeypatch.setenv("KQ_SEG_BK128", "0")
        ref = seg(64)
        assert np.isfinite(np.array(ref.astype(mx.float32))).all()
        for gx, bk in (("0", "0"), ("32", "0"), ("32", "1"), ("7", "1")):
            monkeypatch.setenv("KQ_SEG_GX", gx)
            monkeypatch.setenv("KQ_SEG_BK128", bk)
            for tile_rows in (64, 128):
                got = seg(tile_rows)
                assert mx.array_equal(got, ref).item(), (
                    f"{codec} k={k} n={n} {dtype} tile {tile_rows} gx {gx} bk128 {bk}"
                )
                del got
    finally:
        mx.set_cache_limit(limit)


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="gather_qmm_seg is Metal-only.",
)
@pytest.mark.parametrize(
    "codec,k,n",
    [
        ("q4_1", 1024, N),
        ("q6_k", 1024, N),
        ("q4_k", 1024, 72),
        ("mxfp4", 1024, N),
        ("q8_0", 96, N),
    ],
    ids=["q4_1", "q6_k", "q4_k_n72", "mxfp4", "q8_0_alu"],
)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_gather_qmm_seg_reads_rows_through_the_map(codec, k, n, dtype, monkeypatch):
    """With x_rows, the seg gather over the unsorted rows writes the bits of
    the call on the gathered copy, for both tile heights, K tiles and grid
    layouts. Rows repeat, as top-k routing repeats each token. On k=96, off
    the NAX kernel, the op gathers the rows itself."""
    import mlx_kquant as kq

    w = _seg_experts(codec, k, 43, n)
    s = mx.zeros((1,), dtype=mx.uint8)
    counts = np.array([1, 0, 96, 127, 128, 129, 257, 64], dtype=np.int64)
    idx = _counts_to_indices(counts)
    rows = int(counts.sum())
    rng = np.random.default_rng(53)
    tokens = rows // 3 + 5
    x = mx.array((rng.standard_normal((tokens, k)) * 0.1).astype(np.float32)).astype(
        dtype
    )
    x_rows = mx.array(rng.integers(0, tokens, rows).astype(np.uint32))
    xs = x[x_rows]
    mx.eval(x, x_rows, xs)
    limit = mx.set_cache_limit(0)
    mx.clear_cache()
    try:
        for gx, bk in (("0", "0"), ("32", "1")):
            monkeypatch.setenv("KQ_SEG_GX", gx)
            monkeypatch.setenv("KQ_SEG_BK128", bk)
            for tile_rows in (64, 128):
                maps = kq.expert_tile_map(idx, E, tile_rows=tile_rows)
                want = kq.gather_qmm_seg(xs, w, s, codec, *maps, tile_rows=tile_rows)
                got = kq.gather_qmm_seg(
                    x, w, s, codec, *maps, tile_rows=tile_rows, x_rows=x_rows
                )
                mx.eval(want, got)
                assert got.shape == (rows, n)
                assert mx.array_equal(got, want).item(), (
                    f"{codec} k={k} n={n} {dtype} tile {tile_rows} gx {gx} bk128 {bk}"
                )
                del want, got
    finally:
        mx.set_cache_limit(limit)


def test_gather_qmm_seg_rejects_a_bad_row_map():
    import mlx_kquant as kq

    w = _seg_experts("q8_0", 256, 3)
    s = mx.zeros((1,), dtype=mx.uint8)
    x = mx.zeros((4, 256), dtype=mx.bfloat16)
    maps = (mx.zeros((1, 3), dtype=mx.uint32), mx.zeros((1,), dtype=mx.uint32))
    for bad in (
        mx.zeros((2, 4), dtype=mx.uint32),
        mx.zeros((8,), dtype=mx.float32),
        mx.zeros((0,), dtype=mx.uint32),
    ):
        with pytest.raises(ValueError, match="x_rows"):
            kq.gather_qmm_seg(x, w, s, "q8_0", *maps, x_rows=bad)


@pytest.mark.parametrize("rows", [24, 600])
def test_switch_linear_reads_rows_through_the_map(rows, monkeypatch):
    """KQuantSwitchLinear with x_rows gives the bits of the call on the
    sorted copy, on the segment GEMM (600 rows) and on the gather_qmm path
    below KQ_SWITCH_GEMM_MIN_ROWS (24 rows), on the GPU and the CPU."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    assert KQuantSwitchLinear.takes_x_rows
    monkeypatch.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "512")
    lin = KQuantSwitchLinear(E, N, K, False, "q4_k")
    rng = np.random.default_rng(59)
    wf = mx.array(rng.standard_normal((E * N, K)).astype(np.float32) * 0.1)
    lin.weight = kq.quantize(wf, "q4_k")[0].reshape(E, N, -1)
    tokens = rows // 4 + 3
    x = mx.array(rng.standard_normal((1, tokens, K)).astype(np.float32)).astype(
        mx.bfloat16
    )
    idx = mx.array(np.sort(rng.integers(0, E, rows)).astype(np.uint32))
    x_rows = mx.array(rng.integers(0, tokens, rows).astype(np.uint32))
    xs = x.reshape(-1, K)[x_rows][:, None, :]
    want = lin(xs, idx, sorted_indices=True)
    got = lin(x, idx, sorted_indices=True, x_rows=x_rows)
    mx.eval(want, got)
    assert got.shape == want.shape
    assert mx.array_equal(got, want).item()


def test_seg_tile_rows_policy(monkeypatch):
    """128-row tiles from 96 rows per expert where the NAX kernel runs
    (120 at k < 1024 when the codec's K tile stays 64), 64 elsewhere;
    KQ_SEG_TILE_ROWS pins it."""
    import mlx_kquant as kq

    monkeypatch.delenv("KQ_SEG_TILE_ROWS", raising=False)
    monkeypatch.delenv("KQ_SEG_BK128", raising=False)
    nax = kq.seg_nax_enabled("q4_1", 2048)
    assert kq.seg_tile_rows(95 * 32, 32, 2048, "q4_1") == 64
    assert kq.seg_tile_rows(96 * 32, 32, 2048, "q4_1") == (128 if nax else 64)
    assert kq.seg_tile_rows(119 * 32, 32, 512, "q4_1") == 64
    assert kq.seg_tile_rows(120 * 32, 32, 512, "q4_1") == (128 if nax else 64)
    # q4_k runs 128-deep K tiles, so k=512 keeps the 96-row floor.
    assert kq.seg_tile_rows(96 * 32, 32, 512, "q4_k") == (128 if nax else 64)
    # IQ2/IQ3/MXFP4 pair codecs and large-expert (128+) MoEs switch at 64 rows/expert.
    assert kq.seg_tile_rows(63 * 32, 32, 2048, "iq2_xxs") == 64
    assert kq.seg_tile_rows(64 * 32, 32, 2048, "iq2_xxs") == (128 if nax else 64)
    assert kq.seg_tile_rows(64 * 32, 32, 2048, "mxfp4") == (128 if nax else 64)
    assert kq.seg_tile_rows(63 * 128, 128, 2048, "q4_k") == 64
    assert kq.seg_tile_rows(64 * 128, 128, 2048, "q4_k") == (128 if nax else 64)
    assert kq.seg_tile_rows(64 * 128, 128, 2048, "q8_0") == (128 if nax else 64)
    assert kq.seg_tile_rows(4096, 32, 2848, "q4_1") == 64  # k % 64 != 0
    monkeypatch.setenv("KQ_SEG_TILE_ROWS", "128")
    assert kq.seg_tile_rows(64, 32, 2048, "q4_1") == 128
    monkeypatch.setenv("KQ_SEG_TILE_ROWS", "64")
    assert kq.seg_tile_rows(96 * 32, 32, 2048, "q4_1") == 64


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="gather_qmm_seg is Metal-only.",
)
@pytest.mark.parametrize("codec", ["iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("n_out", [128, 96])
def test_gather_qmm_seg_iq_pair_tile128_matches_tile64(
    codec, dtype, n_out, monkeypatch
):
    """IQ2/IQ3 128-row tiles (compact TG-SRAM LUT + 8-SG BK=128 pair loader)
    write the exact bits of the 64-row tile under both BK=64 and BK=128, for
    aligned and unaligned N."""
    import mlx_kquant as kq
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY, bytes_per_row

    k = 1024
    rng = np.random.default_rng(71)
    bpb = CODEC_GEOMETRY[codec][2]
    wire = rng.integers(0, 256, (E, n_out, bytes_per_row(codec, k)), dtype=np.uint8)
    d = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    wire[..., 0::bpb] = d[0]
    wire[..., 1::bpb] = d[1]
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    counts = np.array([1, 0, 64, 96, 127, 128, 129, 32], dtype=np.int64)
    idx = _counts_to_indices(counts)
    x = mx.array(
        (rng.standard_normal((int(counts.sum()), k)) * 0.1).astype(np.float32)
    ).astype(dtype)
    mx.eval(w, x)
    monkeypatch.setenv("KQ_SEG_BK128", "0")
    ref = kq.gather_qmm_seg(
        x, w, s, codec, *kq.expert_tile_map(idx, E, tile_rows=64), tile_rows=64
    )
    mx.eval(ref)
    for bk in ("0", "1"):
        monkeypatch.setenv("KQ_SEG_BK128", bk)
        got = kq.gather_qmm_seg(
            x, w, s, codec, *kq.expert_tile_map(idx, E, tile_rows=128), tile_rows=128
        )
        mx.eval(got)
        assert mx.array_equal(got, ref).item(), f"{codec} {dtype} bk128={bk}"


def test_seg_arm_defers_to_nax_gather(monkeypatch):
    import mlx_kquant.nn as kqnn

    sw = _make_switch("iq2_xxs")
    rng = np.random.default_rng(11)
    x, idx = _sorted_inputs(rng, 512, list(range(E)))
    monkeypatch.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "512")
    calls = []
    orig = sw._sorted_expert_gemm
    monkeypatch.setattr(
        sw, "_sorted_expert_gemm", lambda *a: calls.append(1) or orig(*a)
    )
    # NAX leaf reachable and KQ_GATHER_SEG_NAX=0 -> the sorted arm defers
    # to gather_qmm (the rhs leaf); by default it takes the seg path.
    monkeypatch.setenv("KQ_GATHER_SEG_NAX", "0")
    monkeypatch.setattr(
        kqnn.kq, "nax_gather_enabled", lambda codec: True, raising=False
    )
    nax_out = sw(x, idx, sorted_indices=True)
    mx.eval(nax_out)
    assert not calls
    monkeypatch.delenv("KQ_GATHER_SEG_NAX")
    seg_out = sw(x, idx, sorted_indices=True)
    mx.eval(seg_out)
    assert len(calls) == 1
    g = np.array(seg_out.astype(mx.float32))
    r = np.array(nax_out.astype(mx.float32))
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
    assert rel < 5e-3, f"rel {rel:.3e}"


# ---------------------------------------------- sorted-arm dispatch rule


def _switch_e(n_experts, codec="q4_k", k=K):
    """An n_experts KQuantSwitchLinear: the q4_k fixture tiled, or q8_0
    encoded here at any K a multiple of 32."""
    if codec == "q4_k":
        w = _make_switch("q4_k")["weight"]
        sw = KQuantSwitchLinear(n_experts, N, K, False, "q4_k")
        sw.weight = mx.concatenate([w] * (n_experts // E))
        return sw
    import mlx_kquant as kq

    rng = np.random.default_rng(13)
    wf = mx.array((rng.standard_normal((n_experts * N, k)) * 0.1).astype(np.float32))
    sw = KQuantSwitchLinear(n_experts, N, k, False, codec)
    sw.weight = kq.quantize(wf, codec)[0].reshape(n_experts, N, -1)
    return sw


def _seg_spy(sw, monkeypatch):
    calls = []
    orig = sw._sorted_expert_gemm
    monkeypatch.setattr(
        sw, "_sorted_expert_gemm", lambda *a: calls.append(1) or orig(*a)
    )
    return calls


def _sorted_call(sw, rows, by_rows=False, seed=0):
    from mlx_kquant.codec_geometry import in_features

    rng = np.random.default_rng(seed)
    k = in_features(sw.kquant_type, sw.weight.shape[-1])
    ne = sw.weight.shape[0]
    idx = mx.array(np.sort(rng.integers(0, ne, rows)).astype(np.uint32))
    x = mx.array((rng.standard_normal((rows, k)) * 0.1).astype(np.float16))
    if by_rows:
        x_rows = mx.array(rng.permutation(rows).astype(np.uint32))
        return sw(x, idx, sorted_indices=True, x_rows=x_rows)
    return sw(x[:, None, :], idx, sorted_indices=True)


@pytest.fixture
def rule_env(monkeypatch):
    monkeypatch.delenv("KQ_SWITCH_GEMM_MIN_ROWS", raising=False)
    monkeypatch.delenv("KQ_GATHER_SEG_NAX", raising=False)
    return monkeypatch


def _nax(monkeypatch, on):
    # Both NAX answers the switch reads: the seg kernel and the rhs leaf.
    import mlx_kquant.nn as kqnn

    monkeypatch.setattr(kqnn.kq, "seg_nax_enabled", lambda codec, k: on)
    monkeypatch.setattr(kqnn.kq, "nax_gather_enabled", lambda codec: on)


_METAL_RULE = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="the rows-per-expert rule is for the Metal seg kernel",
)


@_METAL_RULE
@pytest.mark.parametrize("by_rows", (False, True), ids=("sorted_x", "x_rows"))
def test_seg_from_1_75_rows_per_expert_on_nax(by_rows, rule_env):
    """Where gather_qmm_seg runs its NAX kernel, a sorted call over 64
    experts takes the segment GEMM from 112 rows, not from 512, with the
    gather's output; at 111 rows it keeps gather_qmm."""
    _nax(rule_env, True)
    sw = _switch_e(64)
    calls = _seg_spy(sw, rule_env)
    mx.eval(_sorted_call(sw, 111, by_rows))
    assert not calls
    got = _sorted_call(sw, 112, by_rows)
    mx.eval(got)
    assert len(calls) == 1
    rule_env.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "0")
    ref = _sorted_call(sw, 112, by_rows)
    g = np.array(got.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-6)
    assert rel < 5e-3, f"rel {rel:.3e}"


@_METAL_RULE
def test_seg_waits_past_512_rows_over_512_experts_on_nax(rule_env):
    """Over 512 experts the NAX rule is later than the 512-row floor it
    replaces: 512 and 895 rows keep gather_qmm, 896 takes the segment
    GEMM."""
    _nax(rule_env, True)
    sw = _switch_e(512)
    calls = _seg_spy(sw, rule_env)
    mx.eval(_sorted_call(sw, 512), _sorted_call(sw, 895))
    assert not calls
    mx.eval(_sorted_call(sw, 896))
    assert len(calls) == 1


@_METAL_RULE
def test_gather_seg_nax_0_defers_from_4_rows_per_expert(rule_env):
    """KQ_GATHER_SEG_NAX=0 sends a call to the rhs leaf only where
    gather_qmm takes it, from 4 rows per expert: over 64 experts, 112 and
    255 rows keep the segment GEMM, 256 rows go to gather_qmm."""
    _nax(rule_env, True)
    rule_env.setenv("KQ_GATHER_SEG_NAX", "0")
    sw = _switch_e(64)
    calls = _seg_spy(sw, rule_env)
    mx.eval(_sorted_call(sw, 112), _sorted_call(sw, 255))
    assert len(calls) == 2
    mx.eval(_sorted_call(sw, 256))
    assert len(calls) == 2


@pytest.mark.parametrize("by_rows", (False, True), ids=("sorted_x", "x_rows"))
def test_min_rows_env_overrides_the_rule(by_rows, rule_env):
    """KQ_SWITCH_GEMM_MIN_ROWS, when set, is the row floor on every route:
    0 and 512 keep gather_qmm at 4 rows per expert, where the NAX rule
    takes the segment GEMM; 32 takes it at 1 row per expert."""
    _nax(rule_env, True)
    sw = _switch_e(32)
    calls = _seg_spy(sw, rule_env)
    for floor in ("0", "512"):
        rule_env.setenv("KQ_SWITCH_GEMM_MIN_ROWS", floor)
        mx.eval(_sorted_call(sw, 128, by_rows))
    assert not calls
    rule_env.setenv("KQ_SWITCH_GEMM_MIN_ROWS", "32")
    mx.eval(_sorted_call(sw, 32, by_rows))
    assert len(calls) == 1


@pytest.mark.parametrize("case", ("no_nax", "k_544", "cpu_device"))
def test_rule_keeps_512_rows_off_the_nax_seg_kernel(case, rule_env):
    """Off the NAX seg kernel the sorted arm starts at 512 rows: without
    NAX, at K % 64 != 0 (q8_0, K 544, as kq.seg_nax_enabled reports), and
    on a CPU default device. 128 rows over 32 experts keep gather_qmm."""
    import mlx_kquant as kq

    if case == "k_544":
        if os.environ.get("KQUANT_FORCE_CPU") or not kq.seg_nax_enabled("q8_0", 512):
            pytest.skip("needs the NAX seg kernel")
        assert not kq.seg_nax_enabled("q8_0", 544)
        sw = _switch_e(32, "q8_0", k=544)
    else:
        _nax(rule_env, case == "cpu_device")
        sw = _switch_e(32)
    calls = _seg_spy(sw, rule_env)
    dev = mx.default_device()
    if case == "cpu_device":
        mx.set_default_device(mx.cpu)
    try:
        mx.eval(_sorted_call(sw, 128))
        assert not calls
        mx.eval(_sorted_call(sw, 512))
        assert len(calls) == 1
    finally:
        mx.set_default_device(dev)


_SEG_NAX_OFF_CHILD = r"""
import mlx.core as mx
import mlx_kquant as kq
from mlx_kquant.nn import KQuantSwitchLinear

assert kq.nax_gather_enabled("q4_k") and not kq.seg_nax_enabled("q4_k", 512)
sw = KQuantSwitchLinear(64, 128, 512, False, "q4_k")
calls = []
orig = sw._sorted_expert_gemm
sw._sorted_expert_gemm = lambda *a: calls.append(1) or orig(*a)
x = mx.zeros((512, 1, 512), mx.float16)
for rows in (112, 511, 512):
    idx = mx.sort((mx.arange(rows) % 64).astype(mx.uint32))
    mx.eval(sw(x[:rows], idx, sorted_indices=True))
    print(rows, len(calls))
print("tiles", kq.seg_tile_rows(8192, 64, 512, "q4_k"))
"""


@_METAL_RULE
@pytest.mark.parametrize("value", ("1", "0"))
def test_disable_gather_seg_nax_keeps_512_rows(value, monkeypatch):
    """With KQ_DISABLE_GATHER_SEG_NAX set (read once, any value, as in C++),
    gather_qmm_seg runs its steel kernel, and the sorted arm keeps the
    512-row floor over 64 experts: 112 and 511 rows keep gather_qmm.
    seg_tile_rows keeps 64-row tiles at 128 rows per expert, where the NAX
    kernel takes 128."""
    import mlx_kquant as kq

    if not kq.seg_nax_enabled("q4_k", 512):
        pytest.skip("needs the NAX seg kernel")
    monkeypatch.delenv("KQ_SEG_TILE_ROWS", raising=False)
    assert kq.seg_tile_rows(8192, 64, 512, "q4_k") == 128
    env = {**os.environ, "KQ_DISABLE_GATHER_SEG_NAX": value}
    for name in ("KQ_SWITCH_GEMM_MIN_ROWS", "KQ_GATHER_SEG_NAX", "KQ_SEG_TILE_ROWS"):
        env.pop(name, None)
    r = subprocess.run(
        [sys.executable, "-c", _SEG_NAX_OFF_CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[:4] == ["112 0", "511 0", "512 1", "tiles 64"], r.stdout


def main() -> int:
    return int(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    sys.exit(main())
