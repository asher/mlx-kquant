#!/usr/bin/env python3
"""Small-M NAX qmm routing validation (all NAX codecs).

The batch-decode M range routes every NAX codec through four regimes: per-row
qmv (M 2 up to a per-codec limit that falls with N), the mv paths, the
double-buffered BM=32 NAX tile with split-K (from a per-codec entry through
32), and the classic BM=64 NAX tile (M >= 33). This sweeps M across every
seam and bounds each result against a dequantize-based float32 reference,
on both an aligned and a ragged N, with the qmv route on and off. The
BM=128 band tests extend the sweep so every codec dispatches the BM=128
tile on at least one tier cell. On non-NAX GPUs the small-M route falls
back to the mv paths and BM stays 64; the numeric contract is identical,
so the assertions hold on any Metal device.

Encodable codecs quantize a fresh tensor; IQ codecs use the synthetic-wire
helpers from test_codecs (gguf-py dequantize as reference), since the
encoder requires an imatrix and grid search.

Run locally on GPU (per-phase NAX gate, not hosted CI).
"""

from __future__ import annotations

import functools
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import mlx.core as mx  # noqa: E402
from kqref import synth_wire  # noqa: E402
from qmm_probe import force_cpu, run_probe  # noqa: E402
from test_codecs import CODECS  # noqa: E402

import mlx_kquant as kq  # noqa: E402

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="NAX/GPU-only routing",
)

K = 1024
# Every routing seam: mv tail (2, 6), verify_mma entries (3, 5), verify_nax
# entries (3 to 6), per-codec qmm crossover (7-10),
# NAX BM=32 body/edges (12, 13, 16, 24, 31, 32), BM=64 handoff (33, 64). The _db
# double-buffered variant of the 33-64 band is N-gated far above these
# widths; test_db64_band_dispatch covers it at the policy floors.
MS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 24, 31, 32, 33, 48, 64]

# BM=128 band: every entry has even ceil(M/64). M224/256 dispatch the
# tile for the 193 tier only (q6_k plus the IQ grid codecs); M512 adds
# the 449 tier and M1024 the 961 tier, so every codec takes BM=128 in at
# least one cell and stays on BM=64 in at least one other. The numeric
# contract is identical on both routings, and the padded M224 entry
# exercises the 32-dead-row tile edge.
BM128_MS = [224, 256, 512, 1024]

# Per-codec db64_min_n floors (kq_smallbm_policy). At these N the M33-64
# band dispatches the name-suffixed _db kernels on the default route; the
# small-N matrix below never reaches them, and env forcing cannot stand
# in because the mode reads are process-static.
DB64_N = {"q6_k": 16384, "q8_0": 8192, "q4_1": 8192, "q5_1": 8192, "q5_0": 8192}

ENCODABLE = [
    "q6_k",
    "q8_0",
    "q4_k",
    "q5_k",
    "q3_k",
    "q2_k",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
]
IQ = [
    c
    for c in CODECS
    if c.startswith("iq") or c in ("stq1_0", "pq2_0", "ptq1_0", "q2_0")
]


def _sweep(codec, w, s, ref_w, n_out, ms=MS, dtype=mx.bfloat16, k=K):
    for m in ms:
        x = (mx.random.normal((m, k)) * 0.5).astype(dtype)
        y = kq.quantized_matmul(x, w, s, codec, transpose=True)
        y = y.astype(mx.float32)
        ref = x.astype(mx.float32) @ ref_w
        mx.eval(y, ref)
        err = float((mx.abs(y - ref)).max() / (mx.abs(ref).max() + 1e-6))
        assert err < 2e-2, f"{codec} N{n_out} M{m}: rel err {err:.3e}"


def _encodable_setup(codec, n_out):
    mx.random.seed(11)
    wf = mx.random.normal((n_out, K)) * 0.1
    w, s = kq.quantize(wf, codec)
    ref_w = kq.dequantize(w, s, codec).astype(mx.float32).T
    mx.eval(w, s, ref_w)
    return w, s, ref_w


def _iq_setup(codec, n_out, **synth):
    from kqref import quants

    gtype, wpb, bpb, _, _ = CODECS[codec]
    rng = np.random.default_rng(7)
    wire = synth_wire(rng, codec, bpb, n_out * (K // wpb), **synth)
    wire = wire.reshape(n_out, (K // wpb) * bpb)
    ref = quants.dequantize(np.ascontiguousarray(wire), gtype)
    ref_w = mx.array(ref.astype(np.float32)).T
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w, s, ref_w)
    mx.random.seed(11)
    return w, s, ref_w


@pytest.fixture(params=["", "0"], ids=["qmv", "noqmv"])
def nax_qmv(request, monkeypatch):
    """Default routing, and with the NAX per-row qmv route off so the
    mat-vec and split-K bands stay covered at the N the qmv route claims."""
    if request.param:
        monkeypatch.setenv("KQ_NAX_QMV", request.param)
    else:
        monkeypatch.delenv("KQ_NAX_QMV", raising=False)


@pytest.mark.parametrize("n_out", [1024, 1000])
@pytest.mark.parametrize("codec", ENCODABLE)
def test_smallm_routing(codec, n_out, nax_qmv):
    w, s, ref_w = _encodable_setup(codec, n_out)
    _sweep(codec, w, s, ref_w, n_out)


@pytest.mark.parametrize("n_out", [1024, 1000])
@pytest.mark.parametrize("codec", ENCODABLE)
def test_bm128_band(codec, n_out):
    w, s, ref_w = _encodable_setup(codec, n_out)
    _sweep(codec, w, s, ref_w, n_out, ms=BM128_MS)


@pytest.mark.parametrize("n_out", [1024, 1000])
@pytest.mark.parametrize("codec", IQ)
def test_bm128_band_iq(codec, n_out):
    w, s, ref_w = _iq_setup(codec, n_out)
    _sweep(codec, w, s, ref_w, n_out, ms=BM128_MS)


@pytest.mark.parametrize("codec", sorted(DB64_N))
def test_db64_band_dispatch(codec):
    n_out = DB64_N[codec]
    w, s, ref_w = _encodable_setup(codec, n_out)
    _sweep(codec, w, s, ref_w, n_out, ms=[33, 48, 64])


@pytest.mark.parametrize("n_out", [1024, 1000])
@pytest.mark.parametrize("codec", IQ)
def test_smallm_routing_iq(codec, n_out, nax_qmv):
    w, s, ref_w = _iq_setup(codec, n_out)
    _sweep(codec, w, s, ref_w, n_out)


# N 500 sits in the narrowest qmv bucket (N <= 512), where most codecs
# take per-row qmv through M 7-8 before split-K.
@pytest.mark.parametrize("codec", ENCODABLE + IQ)
def test_smallm_routing_small_n(codec):
    w, s, ref_w = _setup(codec, 500)
    _sweep(codec, w, s, ref_w, 500, ms=range(2, 11))


# The mat-vec kernel at a ragged N on every codec, forced. On NAX GPUs the
# default routing reaches it at N 1000 only between the qmv limit and the
# split-K entry, which is empty for most codecs.
@pytest.mark.parametrize("codec", ENCODABLE + IQ)
def test_mv_ext_ragged_n(codec, monkeypatch):
    w, s, ref_w = _setup(codec, 1000)
    monkeypatch.setenv("KQ_QMM_ROUTE", "mv_ext")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, 1000, ms=range(2, 13))


# Non-NAX split-K band, which the rest of this file cannot reach on NAX
# silicon: M 2 sits below every codec entry, 6-8 cover the bm8 tile for
# the codecs whose entry is at or under them, 10-16 the bm16 tile, 17-32
# the BM32 tile up to its ceiling, 33-128 the mid-M band (split-K at this
# narrow N), and 129 is the handoff back to plain qmm. KQ_DISABLE_NAX is
# read live, so toggling it re-routes in-process.
ALU_SPLITK_MS = [2, 6, 7, 8, 10, 12, 16, 17, 24, 32, 33, 48, 64, 65, 100, 128, 129]


@pytest.fixture
def nax_off(monkeypatch):
    monkeypatch.setenv("KQ_DISABLE_NAX", "1")


@pytest.mark.parametrize("codec", ENCODABLE)
def test_alu_splitk_band(codec, nax_off):
    w, s, ref_w = _encodable_setup(codec, 1000)
    _sweep(codec, w, s, ref_w, 1000, ms=ALU_SPLITK_MS)


@pytest.mark.parametrize("codec", IQ)
def test_alu_splitk_band_iq(codec, nax_off):
    w, s, ref_w = _iq_setup(codec, 1000)
    _sweep(codec, w, s, ref_w, 1000, ms=ALU_SPLITK_MS)


# The mid-M rule takes split-K on non-NAX GPUs while the BM64 qmm grid,
# ceil(N/64) x ceil(M/64) threadgroups, is under three per core. With 40
# cores pinned, N 1000 at M 48 (16 threadgroups) runs the split-K kernel
# that KQ_QMM_MIDM=1 forces, bit for bit, and N 8192 (128) runs the plain
# qmm of KQ_QMM_MIDM=0. KQ_QMM_LOG names the kernel of each arm.
ALU_MIDM_CASES = [(c, n) for c in ("q4_k", "q8_0") for n in (1000, 8192)]


@functools.cache
def _alu_midm_logged():
    """_logged entries of the default, KQ_QMM_MIDM=1 and =0 arms per
    ALU_MIDM_CASES case, with NAX off and 40 cores pinned."""
    calls = [
        {"codec": codec, "shape": [48, K], "n": n_out, "env": {"KQ_QMM_MIDM": v}}
        for codec, n_out in ALU_MIDM_CASES
        for v in (None, "1", "0")
    ]
    e = _logged(calls, {"KQ_DISABLE_NAX": "1", "KQ_GPU_CORES": "40"})
    return {case: e[3 * i : 3 * i + 3] for i, case in enumerate(ALU_MIDM_CASES)}


@pytest.mark.parametrize("n_out,taken", [(1000, "1"), (8192, "0")])
@pytest.mark.parametrize("codec", ["q4_k", "q8_0"])
def test_alu_midm_splitk_rule(codec, n_out, taken, nax_off, monkeypatch):
    default, split, tile = (_one_kernel(e) for e in _alu_midm_logged()[(codec, n_out)])
    assert "_qmm_t_splitk_" in split[0] and split[1][2] > 1, split
    assert "splitk" not in tile[0] and tile[1][2] == 1, tile
    assert default == (split if taken == "1" else tile), default
    monkeypatch.setenv("KQ_GPU_CORES", "40")
    w, s, _ = _encodable_setup(codec, n_out)
    x = (mx.random.normal((48, K)) * 0.5).astype(mx.bfloat16)

    def run(route):
        if route is None:
            monkeypatch.delenv("KQ_QMM_MIDM", raising=False)
        else:
            monkeypatch.setenv("KQ_QMM_MIDM", route)
        y = kq.quantized_matmul(x, w, s, codec, transpose=True)
        mx.eval(y)
        return y

    assert _bits_equal(run(None), run(taken))


# Mid-M band on NAX GPUs, where N 1000 keeps the rule on through M 128.
# 33-48 run the BM32 split-K tile, whose last row tile (1 to 16 rows) runs
# K-split. 49-128 run the BM64 tile, whose last row tile runs K-split from
# 65 to 96 and is full at 64 and 128. 129 hands off to the BM64 qmm. On
# non-NAX GPUs the ALU mid-M route serves the same rows.
NAX_MIDM_MS = [33, 40, 48, 49, 56, 64, 65, 80, 96, 97, 112, 128, 129]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("codec", ENCODABLE)
def test_nax_midm_band(codec, dtype):
    w, s, ref_w = _encodable_setup(codec, 1000)
    _sweep(codec, w, s, ref_w, 1000, ms=NAX_MIDM_MS, dtype=dtype)


@pytest.mark.parametrize("codec", IQ)
def test_nax_midm_band_iq(codec):
    w, s, ref_w = _iq_setup(codec, 1000)
    _sweep(codec, w, s, ref_w, 1000, ms=NAX_MIDM_MS)


# The NAX mid-M rule, with 40 cores pinned. Under three threadgroups per
# core the route runs: N 1000 at M 48 and 112 (16 and 32). From M 65 to 96
# it runs up to 16 per core: N 8192 at M 96 (256). N 8192 at M 48 and 112
# (128 and 256) keep the BM64 qmm. Each default arm runs the kernel of the
# forced arm it names, bit for bit, and KQ_QMM_SPLITK_NAX=0 turns the route
# off with the small-M one. KQ_QMM_LOG names the kernel of each arm.
NAX_MIDM_CASES = [
    (48, 1000, "1"),
    (112, 1000, "1"),
    (96, 8192, "1"),
    (48, 8192, "0"),
    (112, 8192, "0"),
]


@functools.cache
def _nax_midm_logged():
    """_logged entries of the default, KQ_QMM_MIDM=1, KQ_QMM_MIDM=0 and
    KQ_QMM_SPLITK_NAX=0 arms per (codec, M, N), with 40 cores pinned."""
    cases = [(c, m, n) for c in ("q4_k", "q8_0") for m, n, _ in NAX_MIDM_CASES]
    arms = [
        {"KQ_QMM_MIDM": None, "KQ_QMM_SPLITK_NAX": None},
        {"KQ_QMM_MIDM": "1"},
        {"KQ_QMM_MIDM": "0"},
        {"KQ_QMM_MIDM": None, "KQ_QMM_SPLITK_NAX": "0"},
    ]
    calls = [
        {"codec": codec, "shape": [m, K], "n": n_out, "env": env}
        for codec, m, n_out in cases
        for env in arms
    ]
    e = _logged(calls, {"KQ_GPU_CORES": "40"})
    return {case: e[4 * i : 4 * i + 4] for i, case in enumerate(cases)}


@pytest.mark.skipif(not kq.nax_available(), reason="NAX tile only")
@pytest.mark.parametrize("m,n_out,taken", NAX_MIDM_CASES)
@pytest.mark.parametrize("codec", ["q4_k", "q8_0"])
def test_nax_midm_splitk_rule(codec, m, n_out, taken, monkeypatch):
    entries = _nax_midm_logged()[(codec, m, n_out)]
    default, split, tile, off = (_one_kernel(e) for e in entries)
    assert "_qmm_t_nax_splitk_" in split[0] and split[1][2] > 1, split
    assert "splitk" not in tile[0] and tile[1][2] == 1, tile
    assert default == (split if taken == "1" else tile), default
    assert off == tile, off
    monkeypatch.setenv("KQ_GPU_CORES", "40")
    w, s, _ = _encodable_setup(codec, n_out)
    x = (mx.random.normal((m, K)) * 0.5).astype(mx.bfloat16)

    def run(route):
        if route is None:
            monkeypatch.delenv("KQ_QMM_MIDM", raising=False)
        else:
            monkeypatch.setenv("KQ_QMM_MIDM", route)
        y = kq.quantized_matmul(x, w, s, codec, transpose=True)
        mx.eval(y)
        return y

    tile_y = run("0")
    assert _bits_equal(run(None), run(taken))
    monkeypatch.setenv("KQ_QMM_SPLITK_NAX", "0")
    assert _bits_equal(run(None), tile_y)


# Slice targets of the NAX mid-M rule with 40 cores pinned. At K 5120 q4_0,
# q4_1 and q8_0 cut 80 units of 64 weights, so the slice count is the
# target. With float partials the three codecs target 10 from M 33 to 64 and 5 from
# M 65 to 96, and 8 from M 65 to 96 above K 5120, where 5 would leave 4
# slices of the 96 or 272 units. With partials in the activation dtype they
# keep 16 under three threadgroups per core and 8 from M 65 to 96 up to 16
# per core. M 112 keeps 16 either way.
# (M, N, K): (float partials, activation-dtype partials).
NAX_MIDM_TARGETS = {
    (48, 1000, 5120): (10, 16),
    (80, 1000, 5120): (5, 16),
    (80, 5120, 5120): (5, 8),
    (80, 5120, 6144): (8, 8),
    (96, 5120, 17408): (8, 8),
    (112, 1000, 5120): (16, 16),
}
# (activation dtype, KQ_SPLITK_F32): whether the partials are float.
NAX_MIDM_PARTIALS = {
    ("float16", None): True,
    ("float16", "0"): False,
    ("bfloat16", None): False,
    ("bfloat16", "1"): True,
}


@functools.cache
def _nax_midm_targets_logged(dtype, f32_env):
    """_logged entry per (codec, M, N, K) of NAX_MIDM_TARGETS in one probe
    process with KQ_SPLITK_F32 as given and 40 cores pinned."""
    cases = [
        (c, *shape) for c in ("q4_0", "q4_1", "q8_0") for shape in NAX_MIDM_TARGETS
    ]
    calls = [
        {"codec": c, "shape": [m, k], "n": n, "dtype": dtype} for c, m, n, k in cases
    ]
    env = {"KQ_GPU_CORES": "40"}
    if f32_env is not None:
        env["KQ_SPLITK_F32"] = f32_env
    return dict(zip(cases, _logged(calls, env), strict=True))


@pytest.mark.skipif(not kq.nax_available(), reason="NAX tile only")
@pytest.mark.parametrize("dtype,f32_env", list(NAX_MIDM_PARTIALS))
@pytest.mark.parametrize("codec", ["q4_0", "q4_1", "q8_0"])
def test_nax_midm_targets(codec, dtype, f32_env):
    f32 = NAX_MIDM_PARTIALS[(dtype, f32_env)]
    logged = _nax_midm_targets_logged(dtype, f32_env)
    for (m, n, k), targets in NAX_MIDM_TARGETS.items():
        name, grid = _one_kernel(logged[(codec, m, n, k)])
        assert "_qmm_t_nax_splitk_" in name, name
        assert name.endswith("_pf32") == f32, name
        assert grid[2] == targets[0 if f32 else 1], (m, n, k, name, grid)


# Register-resident MMA verify band (kq_verify_mma.h): KQ_VERIFY_MMA=2
# forces the route at every M in 2..8 on any GPU, so the kernel is checked
# at every row count and both activation dtypes it is instantiated for,
# on an aligned and a ragged N (the row clamp past N). K=1000 blocks the
# route (the codecs need a whole number of wire blocks), so K stays 1024.
VERIFY_MMA_CODECS = ["pq2_0", "ptq1_0", "q2_0", "q4_0", "q4_1", "q8_0", "nvfp4"]
VERIFY_MMA_MS = [2, 3, 4, 5, 6, 7, 8]


@pytest.fixture
def verify_mma_forced(monkeypatch):
    monkeypatch.setenv("KQ_VERIFY_MMA", "2")
    monkeypatch.setenv("KQ_VERIFY_NAX", "0")


def _verify_mma_setup(codec, n_out, k=K):
    if codec in ENCODABLE:
        mx.random.seed(11)
        wf = mx.random.normal((n_out, k)) * 0.1
        w, s = kq.quantize(wf, codec)
        ref_w = kq.dequantize(w, s, codec).astype(mx.float32).T
        mx.eval(w, s, ref_w)
        return w, s, ref_w
    from kqref import quants

    gtype, wpb, bpb, _, _ = CODECS[codec]
    rng = np.random.default_rng(7)
    wire = synth_wire(rng, codec, bpb, n_out * (k // wpb))
    wire = wire.reshape(n_out, (k // wpb) * bpb)
    ref = quants.dequantize(np.ascontiguousarray(wire), gtype)
    ref_w = mx.array(ref.astype(np.float32)).T
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w, s, ref_w)
    mx.random.seed(11)
    return w, s, ref_w


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("n_out", [1024, 1000, 40])
@pytest.mark.parametrize("codec", VERIFY_MMA_CODECS)
def test_verify_mma_band(codec, n_out, dtype, verify_mma_forced):
    w, s, ref_w = _verify_mma_setup(codec, n_out)
    _sweep(codec, w, s, ref_w, n_out, ms=VERIFY_MMA_MS, dtype=dtype)


# Output rows per verify_mma threadgroup: 8 simdgroups of 8-row tiles, one
# tile each on pq2_0, ptq1_0 and q2_0 and two on q4_0, q4_1, q8_0 and nvfp4.
VERIFY_MMA_ROWS = {
    "pq2_0": 64,
    "ptq1_0": 64,
    "q2_0": 64,
    "q4_0": 128,
    "q4_1": 128,
    "q8_0": 128,
    "nvfp4": 128,
}


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("codec", VERIFY_MMA_CODECS)
def test_verify_mma_grid(codec, dtype):
    ns = (1024, 1000)
    calls = [{"codec": codec, "shape": [8, K], "n": n, "dtype": dtype} for n in ns]
    env = {
        "KQ_QMM_ROUTE": "verify_mma",
        "KQ_QMM_ROUTE_STRICT": "1",
        "KQ_VERIFY_MMA_SPLITS": "1",
    }
    rows = VERIFY_MMA_ROWS[codec]
    for n, entry in zip(ns, _logged(calls, env), strict=True):
        name, grid = _one_kernel(entry)
        assert "_verify_mma_" in name, name
        assert grid == (-(-n // rows), 1, 1), (name, grid)


@pytest.mark.parametrize("codec", VERIFY_MMA_CODECS)
def test_verify_mma_ragged_chunk(codec, verify_mma_forced):
    # 2176 = 17 blocks of 128: one split of 4 full 512-wide chunks plus a
    # 128-wide tail for pq2_0 and ptq1_0, 2 splits of 512 + 512 + 64 for
    # q2_0 and nvfp4, and 4 splits of 512 + 32 for q4_0, q4_1 and q8_0, so
    # the partial-chunk path runs on every block width.
    k = 2176
    w, s, ref_w = _verify_mma_setup(codec, 1000, k=k)
    _sweep(codec, w, s, ref_w, 1000, ms=[2, 8], k=k)


@pytest.mark.parametrize("codec", VERIFY_MMA_CODECS)
def test_verify_mma_default_matches_forced(codec, monkeypatch):
    # The default route at M8 and the forced route agree to the bf16
    # output rounding, whichever kernel the default picks. KQ_QMM_LOG shows
    # that the forced arm runs verify_mma and the arm with it off does not.
    # The route is chosen when the graph evaluates, so each output
    # evaluates under its own environment.
    calls = [
        {"codec": codec, "shape": [8, K], "n": 1024, "env": {"KQ_VERIFY_MMA": v}}
        for v in ("2", "0")
    ]
    forced, off = (_route_of(e) for e in _logged(calls, {"KQ_VERIFY_NAX": "0"}))
    assert forced == "verify_mma" and off != "verify_mma", (forced, off)
    w, s, ref_w = _verify_mma_setup(codec, 1024)
    x = (mx.random.normal((8, K)) * 0.5).astype(mx.bfloat16)
    monkeypatch.setenv("KQ_VERIFY_NAX", "0")
    monkeypatch.setenv("KQ_VERIFY_MMA", "2")
    y_forced = kq.quantized_matmul(x, w, s, codec, transpose=True)
    mx.eval(y_forced)
    monkeypatch.setenv("KQ_VERIFY_MMA", "0")
    y_off = kq.quantized_matmul(x, w, s, codec, transpose=True)
    mx.eval(y_off)
    err = float(
        mx.abs(y_forced.astype(mx.float32) - y_off.astype(mx.float32)).max()
        / (mx.abs(y_off.astype(mx.float32)).max() + 1e-6)
    )
    assert err < 2e-2, f"{codec}: forced vs off rel err {err:.3e}"


# verify_mma entries on GPUs without NAX (kq_verify_mma_min_m), per
# activation dtype. The default route runs verify_mma from the entry
# through M 8 and another route below it and at M 9. q8_0 and nvfp4 have
# no default entry.
VMMA_ALU_ENTRY = {
    "pq2_0": {"bfloat16": 3, "float16": 4},
    "q2_0": {"bfloat16": 3, "float16": 4},
    "ptq1_0": {"bfloat16": 3, "float16": 3},
    "q4_0": {"bfloat16": 2, "float16": 2},
    "q4_1": {"bfloat16": 4, "float16": 4},
    "q8_0": {"bfloat16": 9, "float16": 9},
    "nvfp4": {"bfloat16": 9, "float16": 9},
}


@pytest.mark.skipif(kq.nax_available() or force_cpu(), reason="GPUs without NAX")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("codec", list(VMMA_ALU_ENTRY))
def test_verify_mma_default_entry(codec, dtype):
    ms = list(range(1, 10))
    calls = [{"codec": codec, "shape": [m, K], "n": 1024, "dtype": dtype} for m in ms]
    entries = _logged(calls, {})
    for error, _ in entries:
        assert error is None, error
    names = [[n for n, _ in kernels] for _, kernels in entries]
    entry = VMMA_ALU_ENTRY[codec][dtype]
    want = [entry <= m <= 8 for m in ms]
    got = [any("_verify_mma_" in n for n in k) for k in names]
    assert got == want, (codec, dtype, names)


# KQ_QMM_ROUTE forces one small-M route per call (the probe behind
# benchmarks/bench_verify_routes.py). Every route either serves the call
# or declines it to the default routing, so each must hold the numeric
# contract at every width it can see, including the widths it declines.
QMM_ROUTES = [
    "qmv",
    "verify_qmv",
    "mv_ext",
    "verify_mma",
    "verify_nax",
    "splitk",
    "nax",
    "nax_splitk",
]


@pytest.mark.parametrize("route", QMM_ROUTES)
@pytest.mark.parametrize("codec", ["pq2_0", "ptq1_0", "q2_0", "q4_0", "q4_1", "q4_k"])
def test_qmm_route_probe(codec, route, monkeypatch):
    if codec in ENCODABLE:
        w, s, ref_w = _encodable_setup(codec, 1000)
    else:
        w, s, ref_w = _iq_setup(codec, 1000)
    monkeypatch.setenv("KQ_QMM_ROUTE", route)
    _sweep(codec, w, s, ref_w, 1000, ms=[1, 2, 5, 8, 12, 16, 33])


VMMA_CODECS = ["pq2_0", "ptq1_0", "q2_0", "q4_0", "q4_1", "q8_0", "nvfp4"]
# verify_nax entries on NAX GPUs below N 100000 (kq_verify_nax_min_m).
# q2_k enters one row earlier above N 4096. The nvfp4 entry moves with the
# shape (_nvfp4_vnax_entry); listed here at N 1000, K 1024.
VNAX_ENTRY = {
    "pq2_0": 3,
    "q2_0": 3,
    "nvfp4": 2,
    "q4_0": 3,
    "q4_1": 3,
    "q8_0": 6,
    "q4_k": 3,
    "q5_k": 3,
    "q6_k": 5,
    "q3_k": 4,
    "q2_k": 5,
}
VNAX_WIDE_N = {"q2_k": 4096}
VNAX_CODECS = list(VNAX_ENTRY)
# Lever that picks between a codec's two-block kernel and its eight-block
# (q4_0, q4_1) or four-block (nvfp4) one.
VNAX_SB_LEVER = {
    "q4_0": "KQ_VERIFY_NAX_Q4_0_SB",
    "q4_1": "KQ_VERIFY_NAX_Q4_1_SB",
    "nvfp4": "KQ_VERIFY_NAX_NVFP4_SB",
}
# The iq4 entry moves with N and K (test_verify_nax_iq4_entry).
VNAX_IQ4 = ["iq4_xs", "iq4_nl"]


def _nvfp4_vnax_entry(n, k, f16):
    """kq_verify_nax_min_m for nvfp4; 9 = no entry."""
    if n >= 100000:
        return 3
    if n <= 512:
        return 9
    if n <= 1024:
        return 2
    if n <= 2048:
        return 3 if k >= 4096 else 4
    if k >= 6144:
        return 2
    return 4 if f16 else 3


def _vnax_entry(codec, n, k=K, f16=False):
    if codec == "nvfp4":
        return _nvfp4_vnax_entry(n, k, f16)
    e = VNAX_ENTRY.get(codec, 9)
    return e - 1 if n > VNAX_WIDE_N.get(codec, n) else e


def _setup(codec, n_out, **synth):
    if codec in ENCODABLE:
        return _encodable_setup(codec, n_out)
    return _iq_setup(codec, n_out, **synth)


def _route_serves(route, codec, m):
    """The KQ_QMM_ROUTE guards in kq_forced_route for N 1000, K 1024."""
    if m > 32:
        return False
    if route == "qmv":
        return True
    if route == "verify_qmv":
        return 2 <= m <= 8
    if route == "mv_ext":
        return 2 <= m <= 12
    if route == "verify_mma":
        return codec in VMMA_CODECS and m <= 8
    if route == "verify_nax":
        return kq.nax_available() and codec in VNAX_CODECS and m <= 8
    if route == "splitk":
        return True
    return kq.nax_available()


# Under KQ_QMM_ROUTE_STRICT=1 a declined route raises instead of running
# the default routing, so a served width proves the route itself ran.
@pytest.mark.parametrize("route", QMM_ROUTES)
@pytest.mark.parametrize("codec", ["pq2_0", "ptq1_0", "q2_0", "q4_0", "q4_1", "q4_k"])
def test_qmm_route_probe_strict(codec, route, monkeypatch):
    w, s, ref_w = _setup(codec, 1000)
    monkeypatch.setenv("KQ_QMM_ROUTE", route)
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    for m in [1, 2, 5, 8, 9, 12, 16, 33]:
        if _route_serves(route, codec, m):
            _sweep(codec, w, s, ref_w, 1000, ms=[m])
        else:
            x = mx.zeros((m, K), dtype=mx.bfloat16)
            with pytest.raises(RuntimeError, match="does not serve"):
                mx.eval(kq.quantized_matmul(x, w, s, codec, transpose=True))
    # A declined call leaves the stream usable for the next one.
    monkeypatch.delenv("KQ_QMM_ROUTE")
    _sweep(codec, w, s, ref_w, 1000, ms=[8])


# A NAX matmul whose rows fit one SG-row (16 rows on the BM=32 tile, 32 on
# the BM=64 tile) splits its K walk across both SG-rows and sums the halves
# through threadgroup memory. Forced through the split-K tile and the
# un-split tile at every width to 32, both activation dtypes, aligned and
# ragged N. The codecs without a BM=32 policy run the un-split route on the
# BM=64 tile.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX tile only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("route", ["nax_splitk", "nax"])
@pytest.mark.parametrize("n_out", [1024, 1000])
@pytest.mark.parametrize("codec", ENCODABLE + IQ)
def test_nax_short_tile_ksplit(codec, n_out, route, dtype, monkeypatch):
    w, s, ref_w = _setup(codec, n_out)
    monkeypatch.setenv("KQ_QMM_ROUTE", route)
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, n_out, ms=range(1, 33), dtype=dtype)


# An odd count of BK=64 steps (K 960 is 15) still gives each SG-row one
# substep per step. Only the 32-block codecs reach such a K.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX tile only")
@pytest.mark.parametrize("route", ["nax_splitk", "nax"])
@pytest.mark.parametrize("codec", ["q8_0", "q4_0", "q4_1", "q5_1"])
def test_nax_short_tile_ksplit_odd_k_steps(codec, route, monkeypatch):
    k = 960
    w, s, ref_w = _verify_mma_setup(codec, 1000, k=k)
    monkeypatch.setenv("KQ_QMM_ROUTE", route)
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, 1000, ms=[1, 5, 8, 16], k=k)


# NAX split-K slices K in units of max(block, 64) weights. A prime count
# of 19 units has no divisor to split on, so the route cuts 9 slices of 2
# units and a last slice of 1. The default routing, with the route forced
# on through KQ_QMM_SPLITK_NAX, runs the same slices bit for bit. With
# KQ_SPLITK_RAGGED=0 the divisor count is 1 and the route declines.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX tile only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("codec", ENCODABLE + IQ)
def test_nax_splitk_ragged(codec, dtype, monkeypatch):
    monkeypatch.delenv("KQ_SPLITK_RAGGED", raising=False)
    k = 19 * max(CODECS[codec][1], 64)
    w, s, ref_w = _verify_mma_setup(codec, 1000, k=k)
    monkeypatch.setenv("KQ_QMM_ROUTE", "nax_splitk")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, 1000, ms=[1, 5, 8, 16, 32], dtype=dtype, k=k)
    x = (mx.random.normal((16, k)) * 0.5).astype(dtype)
    y_forced = kq.quantized_matmul(x, w, s, codec, transpose=True)
    monkeypatch.delenv("KQ_QMM_ROUTE")
    monkeypatch.setenv("KQ_QMM_SPLITK_NAX", "1")
    y_default = kq.quantized_matmul(x, w, s, codec, transpose=True)
    assert _bits_equal(y_forced, y_default)
    monkeypatch.delenv("KQ_QMM_SPLITK_NAX")
    monkeypatch.setenv("KQ_QMM_ROUTE", "nax_splitk")
    monkeypatch.setenv("KQ_SPLITK_RAGGED", "0")
    x = mx.zeros((8, k), dtype=dtype)
    with pytest.raises(RuntimeError, match="does not serve"):
        mx.eval(kq.quantized_matmul(x, w, s, codec, transpose=True))


def _rows_off(monkeypatch):
    """Pins of the routing under the dense row kernel run with the kernel
    off, as the _logged probe does. That routing still serves float32 x,
    GPUs without the tensor-op units, more than 16 rows, the codecs and
    row counts the kernel's entry table leaves out and the weight views it
    declines. test_dense_rows.py::test_rows_dispatch pins the default
    route where the kernel serves, and test_weight_base.py its views."""
    monkeypatch.setenv("KQ_DENSE_ROWS", "0")


def _logged(calls, env):
    """(error, kernels) per call from one probe process with KQ_QMM_LOG on.
    Two routes can agree in every output bit, the split routes most of all
    with float partials, so which route ran, and with how many K slices,
    need not show in the output; the log names both. A probe that fails
    returns its failure in every entry instead of raising, so the tests
    that share it fail on their own entries."""
    try:
        # The routes before the dense row kernel (test_dense_rows.py).
        res = run_probe(
            calls, env={"KQ_DENSE_ROWS": "0", **env, "KQ_QMM_LOG": "1"}, check=False
        )
    except (AssertionError, subprocess.TimeoutExpired) as e:
        return [(f"probe failed: {e}", [])] * len(calls)
    return [(r["error"], r["kernels"]) for r in res]


def _one_kernel(entry):
    """(name, grid) of the one kernel an entry of _logged dispatched."""
    error, kernels = entry
    assert error is None, error
    assert len(kernels) == 1, kernels
    return kernels[0]


def _depth(entry):
    return _one_kernel(entry)[1][2]


# Kernel name fragment of each route but the mat-vec routes (qmv, mv_ext,
# verify_qmv), whose kernels hold one of MATVEC_KERNEL.
MATVEC_KERNEL = ("_qmv_", "_mv_ext_")
ROUTE_KERNEL = {
    "verify_nax": "_verify_nax_",
    "verify_mma": "_verify_mma_",
    "nax_splitk": "_qmm_t_nax_splitk_",
    "splitk": "_qmm_t_splitk_",
}


def _route_of(entry):
    """The route an entry of _logged ran: "matvec" for a mat-vec kernel, a
    ROUTE_KERNEL key, or "tile" for another kernel."""
    error, kernels = entry
    assert error is None, error
    assert len(kernels) == 1, kernels
    name = kernels[0][0]
    if any(frag in name for frag in MATVEC_KERNEL):
        return "matvec"
    return next((r for r, frag in ROUTE_KERNEL.items() if frag in name), "tile")


def _family(route):
    """What _route_of reports for a route name."""
    return "matvec" if route in ("qmv", "mv_ext", "verify_qmv") else route


# Ragged slices replace the divisor count only when they more than double
# it. 68 units divide into 4 and run as 14 ragged slices. 35 units divide
# into 7, and 12 ragged slices would not double that.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX tile only")
@pytest.mark.parametrize("units, ragged", [(68, True), (35, False)])
def test_nax_splitk_ragged_rule(units, ragged, monkeypatch):
    k = 256 * units
    calls = [
        {"codec": "q4_k", "shape": [8, k], "n": 256, "env": {"KQ_SPLITK_RAGGED": v}}
        for v in ("0", "1")
    ]
    env = {"KQ_QMM_ROUTE": "nax_splitk", "KQ_QMM_ROUTE_STRICT": "1"}
    d0, d1 = (_depth(e) for e in _logged(calls, env))
    assert (d0 != d1) == ragged, (d0, d1)
    monkeypatch.setenv("KQ_SPLITK_RAGGED", "1")
    w, s, ref_w = _verify_mma_setup("q4_k", 256, k=k)
    monkeypatch.setenv("KQ_QMM_ROUTE", "nax_splitk")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep("q4_k", w, s, ref_w, 256, ms=[8], k=k)


# The verify_mma entries on float16 activations (the bfloat16 sweeps above
# cover the same widths). Per-row qmv claims the entries at N 1000 by
# default, so it is off here.
@pytest.mark.parametrize("codec", VMMA_CODECS)
def test_verify_mma_entries_f16(codec, monkeypatch):
    monkeypatch.setenv("KQ_NAX_QMV", "0")
    w, s, ref_w = _setup(codec, 1000)
    _sweep(codec, w, s, ref_w, 1000, ms=[2, 3, 4, 5, 8, 9], dtype=mx.float16)


# verify_mma sums each block in float, so one activation channel near the
# top of the half range stays finite and within the contract
# (tests/test_verify_mma_range.py goes past that range). nvfp4 takes group
# scales of 2^-6 to 2^-5, so the output stays inside the float16 range.
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("codec", VMMA_CODECS)
def test_verify_mma_outlier_channel(codec, dtype, monkeypatch):
    synth = {"nvfp4_scales": (0x08, 0x11)} if codec == "nvfp4" else {}
    w, s, ref_w = _setup(codec, 1000, **synth)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_mma")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    for m in (2, 5, 8):
        x = mx.random.normal((m, K)) * 0.5
        x[:, 7] = 3.0e4
        x = x.astype(dtype)
        y = kq.quantized_matmul(x, w, s, codec, transpose=True).astype(mx.float32)
        ref = x.astype(mx.float32) @ ref_w
        mx.eval(y, ref)
        assert bool(mx.isfinite(y).all()), f"{codec} M{m}: non-finite output"
        err = float((mx.abs(y - ref)).max() / (mx.abs(ref).max() + 1e-6))
        assert err < 2e-2, f"{codec} M{m}: rel err {err:.3e}"


# The register-fed NAX verify route (verify_nax) serves pq2_0, q4_0, q4_1,
# q8_0 and q2_k to q6_k through M 8 on NAX GPUs. Forced at every width it
# serves, both activation dtypes, aligned and ragged N (the row clamp in
# the last simdgroup's 32 rows). q4_0 and q4_1 run their eight-block
# kernels at K 1024, and the "0" arms (KQ_VERIFY_NAX_Q4_0_SB=0,
# KQ_VERIFY_NAX_Q4_1_SB=0) their two-block kernels. nvfp4 runs its
# two-block kernel at these N, and the "1" arm (KQ_VERIFY_NAX_NVFP4_SB=1)
# its four-block kernel.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("n_out", [1024, 1000, 40, 20])
@pytest.mark.parametrize(
    "codec, sb",
    [(c, None) for c in VNAX_CODECS + VNAX_IQ4]
    + [("q4_0", "0"), ("q4_1", "0"), ("nvfp4", "1")],
)
def test_verify_nax_band(codec, sb, n_out, dtype, monkeypatch):
    w, s, ref_w = _setup(codec, n_out)
    if sb is not None:
        monkeypatch.setenv(VNAX_SB_LEVER[codec], sb)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, n_out, ms=range(1, 9), dtype=dtype)


# Split counts across the K walk. K 2176 is 17 steps of 128 for pq2_0 and
# q8_0 (no split divides it), K 1920 is 15 (odd counts 3 and 5), K 4096 is
# 32. The superblock codecs take K 4352 (17 q4_k steps of 256, 34 steps
# of 128 for the others), K 3840 (15 and 30) and K 4096. q4_0 and q4_1 run
# their two-block kernels at K 2176 and 1920 (34 and 30 steps of 64) and
# their eight-block kernels at K 4096, 3840 and 4352 (16, 15 and 17 steps
# of 256). nvfp4 runs its two-block kernel at K 2176, 1920 and 4096, and
# its four-block kernel (KQ_VERIFY_NAX_NVFP4_SB=1) at K 4352, 3840 and
# 4096. The forced counts cover the partial fold wherever they divide the
# steps.
VNAX_SB = ("q4_k", "q5_k", "q6_k", "q3_k", "q2_k")
VNAX_SPLIT_K = {
    c: [4352, 3840, 4096] if c in VNAX_SB else [2176, 1920, 4096] for c in VNAX_CODECS
}
VNAX_SPLIT_K["q4_0"] += [3840, 4352]
VNAX_SPLIT_K["q4_1"] += [3840, 4352]
for _c in VNAX_IQ4:
    VNAX_SPLIT_K[_c] = [4352, 3840, 4096]
VNAX_SPLIT_CASES = [
    (c, k, None) for c in VNAX_CODECS + VNAX_IQ4 for k in VNAX_SPLIT_K[c]
] + [("nvfp4", k, "1") for k in (4352, 3840, 4096)]


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("splits", ["", "2", "3", "4", "5", "8"])
@pytest.mark.parametrize("codec, k, sb", VNAX_SPLIT_CASES)
def test_verify_nax_splits(codec, k, sb, splits, dtype, monkeypatch):
    w, s, ref_w = _verify_mma_setup(codec, 1000, k=k)
    if sb is not None:
        monkeypatch.setenv(VNAX_SB_LEVER[codec], sb)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", splits)
    _sweep(codec, w, s, ref_w, 1000, ms=[1, 5, 8], dtype=dtype, k=k)


# A K that is not a whole number of the kernel's steps declines the route:
# a q4_0 or q4_1 K with an odd count of 32-wide blocks (64-wide steps), a
# q8_0 K that is not a multiple of 128, with K % 64 of 0 and 32, and an
# iq4_nl K that is not a multiple of 256. The default routing then runs
# per-row qmv at M 5 and verify_mma at M 8 for q4_0 and q4_1, and NAX
# split-K from M 6 for q8_0.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize(
    "codec, k",
    [("q4_0", 1056), ("q4_1", 1056), ("q8_0", 1088), ("q8_0", 1056), ("iq4_nl", 1056)],
)
def test_verify_nax_k_declines(codec, k, monkeypatch):
    w, s, ref_w = _verify_mma_setup(codec, 1000, k=k)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    x = mx.zeros((8, k), dtype=mx.bfloat16)
    with pytest.raises(RuntimeError, match="does not serve"):
        mx.eval(kq.quantized_matmul(x, w, s, codec, transpose=True))
    monkeypatch.delenv("KQ_QMM_ROUTE")
    monkeypatch.delenv("KQ_QMM_ROUTE_STRICT")
    _sweep(codec, w, s, ref_w, 1000, ms=[5, 6, 7, 8], k=k)


# The q8_0, q4_1, eight-block q4_0 and q2_k kernels read their weights as
# 4-byte words, so a q8_0 or q4_0 weight view that starts 2 mod 4 declines
# the route. A base 4 bytes in runs it. Both match the reference, and the
# default route at M 8 takes the displaced route on the misaligned base
# (NAX split-K for q8_0, verify_mma for q4_0). A q4_1 or q2_k base 2 mod 4
# raises before any route runs (tests/test_weight_base.py).
VNAX_DISPLACED_M8 = {"q8_0": "nax_splitk", "q4_0": "verify_mma"}


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("offset", [2, 4])
@pytest.mark.parametrize("codec", ["q8_0", "q4_0", "q4_1", "q2_k"])
def test_verify_nax_word_weight_alignment(codec, offset, monkeypatch):
    w, s, ref_w = _setup(codec, 1000)
    pad = mx.zeros((offset,), dtype=mx.uint8)
    wv = mx.concatenate([pad, w.reshape(-1)])[offset:].reshape(w.shape)
    mx.eval(wv)
    monkeypatch.setenv("KQ_NAX_QMV", "0")
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    x = (mx.random.normal((8, K)) * 0.5).astype(mx.bfloat16)
    if offset % 4 and codec in ("q4_1", "q2_k"):
        with pytest.raises(ValueError, match="4-byte boundary"):
            mx.eval(kq.quantized_matmul(x, wv, s, codec, transpose=True))
        return
    if offset % 4:
        with pytest.raises(RuntimeError, match="does not serve"):
            mx.eval(kq.quantized_matmul(x, wv, s, codec, transpose=True))
    else:
        y_nax = kq.quantized_matmul(x, wv, s, codec, transpose=True)
        y_ref = kq.quantized_matmul(x, w, s, codec, transpose=True)
        mx.eval(y_nax, y_ref)
        assert _bits_equal(y_nax, y_ref)
    monkeypatch.delenv("KQ_QMM_ROUTE")
    monkeypatch.delenv("KQ_QMM_ROUTE_STRICT")
    _sweep(codec, wv, s, ref_w, 1000, ms=[3, 6, 8])
    if offset % 4:
        _rows_off(monkeypatch)
        y_def = _run_route(monkeypatch, x, wv, s, codec)
        y_alt = _run_route(monkeypatch, x, w, s, codec, VNAX_DISPLACED_M8[codec])
        assert _bits_equal(y_def, y_alt)


# KQ_VERIFY_NAX_Q4_0_SB=0 and KQ_VERIFY_NAX_Q4_1_SB=0 keep q4_0 and q4_1 on
# the two-block kernel at a K that is a multiple of 256, where the
# eight-block kernel runs by default. At K 3840 a split target of 4 gives
# the eight-block kernel 3 splits of its 15 steps and the two-block kernel
# 4 of its 60. KQ_QMM_LOG names the kernel and slice count of each arm,
# and both kernels match the reference.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("codec", ["q4_0", "q4_1"])
def test_verify_nax_two_block_lever(codec, dtype, monkeypatch):
    k = 3840
    lever = VNAX_SB_LEVER[codec]
    base = {"codec": codec, "shape": [8, k], "n": 1000, "dtype": dtype}
    calls = [dict(base, env={lever: None}), dict(base, env={lever: "0"})]
    env = {
        "KQ_QMM_ROUTE": "verify_nax",
        "KQ_QMM_ROUTE_STRICT": "1",
        "KQ_VERIFY_NAX_SPLITS": "4",
    }
    sb, two = (_one_kernel(e) for e in _logged(calls, env))
    assert sb[0].startswith(f"kquant_{codec}_sb_verify_nax_"), sb
    assert sb[1][2] == 3, sb
    assert two[0].startswith(f"kquant_{codec}_verify_nax_"), two
    assert two[1][2] == 4, two
    mdt = getattr(mx, dtype)
    w, s, ref_w = _verify_mma_setup(codec, 1000, k=k)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _sweep(codec, w, s, ref_w, 1000, ms=[1, 3, 8], dtype=mdt, k=k)
    monkeypatch.setenv(lever, "0")
    _sweep(codec, w, s, ref_w, 1000, ms=[1, 3, 8], dtype=mdt, k=k)


# nvfp4 runs its four-block kernel where K is a multiple of 256 and a grid
# of about a wave of simdgroups walks 2048 or more of K, and its two-block
# kernel elsewhere (kq_verify_nax_nvfp4_sb). Of the Qwen3.8-27B shapes the
# gate projection (N 17408, K 5120, a grid just under a wave) takes the
# two-block kernel, and the down projection (N 5120, K 17408) and N 10240,
# K 5120 (2 splits, walks of 2560) the four-block one, as does N 18560, K
# 4096 (one split, a grid just over a wave). KQ_VERIFY_NAX_NVFP4_SB=0 or 1
# forces either kernel at K 3840, and a K that is a multiple of 128 only
# keeps the two-block kernel under 1. KQ_QMM_LOG names the kernel and its
# slice count.
VNAX_NVFP4_CHOICE = [
    # n, k, lever, four-block, slices
    (17408, 5120, None, False, 8),
    (5120, 17408, None, True, 4),
    (10240, 5120, None, True, 2),
    (18560, 4096, None, True, 1),
    (17920, 4096, None, True, 1),  # 560 simdgroups at one split
    (17888, 4096, None, False, None),  # 559
    (10240, 4096, None, True, 2),  # walk 2048, as the Qwen3 vocab head
    (10240, 3584, None, False, None),  # walk 1792 at 2 splits, full grid
    (1000, 3840, None, False, None),
    (1000, 3840, "1", True, None),
    (5120, 17408, "0", False, None),
    (1000, 3968, "1", False, None),
]


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
def test_verify_nax_nvfp4_kernel_choice():
    calls = [
        {
            "codec": "nvfp4",
            "shape": [8, k],
            "n": n,
            "dtype": "bfloat16",
            "env": {"KQ_VERIFY_NAX_NVFP4_SB": lever},
        }
        for n, k, lever, _, _ in VNAX_NVFP4_CHOICE
    ]
    env = {"KQ_QMM_ROUTE": "verify_nax", "KQ_QMM_ROUTE_STRICT": "1"}
    for case, entry in zip(VNAX_NVFP4_CHOICE, _logged(calls, env), strict=True):
        n, k, lever, four, slices = case
        name, grid = _one_kernel(entry)
        prefix = "kquant_nvfp4_sb_" if four else "kquant_nvfp4_verify_nax_"
        assert name.startswith(prefix), (case, name)
        if slices is not None:
            assert grid[2] == slices, (case, grid)


# The default route takes the kernel the forced route takes, from N (not
# the grid rounded to 128 rows): 560 simdgroups at N 17920, 559 at N 17888.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
def test_verify_nax_nvfp4_default_kernel_choice(monkeypatch):
    _clear_levers(monkeypatch)
    cases = [
        (17920, 4096, True),
        (17888, 4096, False),
        (10240, 4096, True),
        (10240, 3584, False),
    ]
    calls = [
        {"codec": "nvfp4", "shape": [8, k], "n": n, "dtype": "bfloat16"}
        for n, k, _ in cases
    ]
    for (n, k, four), e in zip(cases, _logged(calls, {}), strict=True):
        name = _one_kernel(e)[0]
        prefix = "kquant_nvfp4_sb_" if four else "kquant_nvfp4_verify_nax_"
        assert name.startswith(prefix), (n, k, name)


# The q4_k and q5_k kernels read their weights as 16-byte words. A base
# 16 bytes in runs the route bit for bit like the aligned tensor, and a
# base 4 or 8 bytes in raises before any route runs
# (tests/test_weight_base.py).
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("offset", [4, 8, 16])
@pytest.mark.parametrize("codec", ["q4_k", "q5_k"])
def test_verify_nax_kquant_weight_alignment(codec, offset, monkeypatch):
    w, s, ref_w = _setup(codec, 1000)
    pad = mx.zeros((offset,), dtype=mx.uint8)
    wv = mx.concatenate([pad, w.reshape(-1)])[offset:].reshape(w.shape)
    mx.eval(wv)
    monkeypatch.setenv("KQ_NAX_QMV", "0")
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    x = (mx.random.normal((8, K)) * 0.5).astype(mx.bfloat16)
    if offset % 16:
        with pytest.raises(ValueError, match="16-byte boundary"):
            mx.eval(kq.quantized_matmul(x, wv, s, codec, transpose=True))
        return
    y_nax = kq.quantized_matmul(x, wv, s, codec, transpose=True)
    y_ref = kq.quantized_matmul(x, w, s, codec, transpose=True)
    mx.eval(y_nax, y_ref)
    assert _bits_equal(y_nax, y_ref)
    monkeypatch.delenv("KQ_QMM_ROUTE")
    monkeypatch.delenv("KQ_QMM_ROUTE_STRICT")
    _sweep(codec, wv, s, ref_w, 1000, ms=[3, 8])


# The q6_k and q3_k kernels read 2-byte words, since every other 210- or
# 110-byte superblock starts 2 mod 4. A base 2 or 16 bytes in runs the
# route bit for bit like the aligned tensor, and the default route matches
# the reference on it. An odd base raises before any route runs
# (tests/test_weight_base.py).
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("offset", [1, 2, 16])
@pytest.mark.parametrize("codec", ["q6_k", "q3_k"])
def test_verify_nax_half_word_weight_alignment(codec, offset, monkeypatch):
    w, s, ref_w = _setup(codec, 1000)
    pad = mx.zeros((offset,), dtype=mx.uint8)
    wv = mx.concatenate([pad, w.reshape(-1)])[offset:].reshape(w.shape)
    mx.eval(wv)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    x = (mx.random.normal((8, K)) * 0.5).astype(mx.bfloat16)
    if offset % 2:
        with pytest.raises(ValueError, match="2-byte boundary"):
            mx.eval(kq.quantized_matmul(x, wv, s, codec, transpose=True))
        return
    y_nax = kq.quantized_matmul(x, wv, s, codec, transpose=True)
    y_ref = kq.quantized_matmul(x, w, s, codec, transpose=True)
    mx.eval(y_nax, y_ref)
    assert _bits_equal(y_nax, y_ref)
    _sweep(codec, wv, s, ref_w, 1000, ms=[1, 5, 8])
    monkeypatch.delenv("KQ_QMM_ROUTE")
    monkeypatch.delenv("KQ_QMM_ROUTE_STRICT")
    _sweep(codec, wv, s, ref_w, 1000, ms=[1, 5, 8])


# The q6_k split count is the smallest divisor of the K steps (128 each) at
# or above max(ceil(1280 / simdgroups), ceil(K / 2560)), at most 16, else
# the largest divisor under it. N 3072, K 4096 targets 14 and takes 16 of
# 32 steps. N 1024, K 5120 targets 16, which does not divide 40 steps, and
# takes 10. N 20480, K 10240 targets 4 from the K walk. The default runs
# that many slices, as the lever forcing it does, and bit for bit like it;
# the lever also moves the count to the neighbouring one.
Q6_K_SPLITS = [(3072, 4096, 16, 8), (1024, 5120, 10, 8), (20480, 10240, 4, 2)]


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("n_out, k, count, other", Q6_K_SPLITS)
def test_verify_nax_q6_k_split_rule(n_out, k, count, other, monkeypatch):
    wf = mx.random.normal((64, k), key=mx.random.key(4)) * 0.1
    w1, s = kq.quantize(wf, "q6_k")
    w = mx.contiguous(mx.tile(w1, (n_out // 64, 1)))
    ref_w = kq.dequantize(w1, s, "q6_k").astype(mx.float32).T
    mx.eval(w, s, ref_w)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    monkeypatch.delenv("KQ_VERIFY_NAX_SPLITS", raising=False)
    x = (mx.random.normal((8, k)) * 0.5).astype(mx.bfloat16)

    def run(splits=None):
        if splits is not None:
            monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", str(splits))
        y = kq.quantized_matmul(x, w, s, "q6_k", transpose=True)
        mx.eval(y)
        monkeypatch.delenv("KQ_VERIFY_NAX_SPLITS", raising=False)
        return y

    y_def = run()
    assert _bits_equal(y_def, run(count))
    arms = _verify_nax_depths()[("q6_k", n_out, k)]
    assert tuple(_depth(e) for e in arms) == (count, count, other)
    ref = x.astype(mx.float32) @ ref_w
    err = float(mx.abs(y_def[:, :64].astype(mx.float32) - ref).max())
    assert err < 2e-2 * float(mx.abs(ref).max())


# q2_k, q3_k, q4_k, q5_k and the eight-block q4_0 and q4_1 kernels take
# the cheapest power-of-two split count by GPU waves of 640 simdgroups, or
# another divisor that costs at most 3/4 as much, with a partial charge of
# 640 for q4_k, q4_0 and q4_1 and 2560 for the others. At 2560, N 12288, K 5120 takes 8,
# since 5 costs less in the model but not 3/4 as much, and N 1536, K 8960
# takes 35 over 10. At 640 the same N 1536, K 8960 in 256-weight steps
# takes 7 over 35. N 2560, K 9728 takes 38 at 2560 and 19 at 640, where 2
# splits ran up to 1.65x slower than 19. N 6144, K 5120 in 256-weight steps
# takes 2 over 10. N 1024, K 5120 takes 20, above 16, which on q4_k is
# every K step. The default runs that many slices, as the lever forcing it
# does, and bit for bit like it; the lever also moves the count to the
# neighbouring one.
WAVE_SPLITS = [
    *[
        (codec, n_out, k, count, other)
        for codec in ("q5_k", "q3_k", "q2_k")
        for n_out, k, count, other in [
            (12288, 5120, 8, 5),
            (1536, 8960, 35, 10),
            (2560, 9728, 38, 19),
            (1024, 5120, 20, 10),
        ]
    ],
    ("q4_k", 6144, 5120, 2, 10),
    ("q4_k", 1536, 8960, 7, 35),
    ("q4_k", 2560, 9728, 19, 38),
    ("q4_k", 1024, 5120, 20, 10),
    ("q4_0", 6144, 5120, 2, 10),
    ("q4_0", 2560, 9728, 19, 38),
    ("q4_1", 6144, 5120, 2, 10),
    ("q4_1", 2560, 9728, 19, 38),
]


@functools.cache
def _verify_nax_depths():
    """_logged entries of the (default, count, other) arms per (codec, N,
    K) of the split rule tests, from one probe process."""
    cases = [("q6_k", n, k, c, o) for n, k, c, o in Q6_K_SPLITS] + WAVE_SPLITS
    calls = [
        {
            "codec": codec,
            "shape": [8, k],
            "n": n_out,
            "design": "tiled",
            "env": {"KQ_VERIFY_NAX_SPLITS": splits},
        }
        for codec, n_out, k, count, other in cases
        for splits in (None, count, other)
    ]
    env = {"KQ_QMM_ROUTE": "verify_nax", "KQ_QMM_ROUTE_STRICT": "1"}
    e = _logged(calls, env)
    return {
        (codec, n_out, k): tuple(e[3 * i : 3 * i + 3])
        for i, (codec, n_out, k, _, _) in enumerate(cases)
    }


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("codec, n_out, k, count, other", WAVE_SPLITS)
def test_verify_nax_wave_split_rule(codec, n_out, k, count, other, monkeypatch):
    wf = mx.random.normal((64, k), key=mx.random.key(4)) * 0.1
    w1, s = kq.quantize(wf, codec)
    w = mx.contiguous(mx.tile(w1, (n_out // 64, 1)))
    ref_w = kq.dequantize(w1, s, codec).astype(mx.float32).T
    mx.eval(w, s, ref_w)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    monkeypatch.delenv("KQ_VERIFY_NAX_SPLITS", raising=False)
    x = (mx.random.normal((8, k)) * 0.5).astype(mx.bfloat16)

    def run(splits=None):
        if splits is not None:
            monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", str(splits))
        y = kq.quantized_matmul(x, w, s, codec, transpose=True)
        mx.eval(y)
        monkeypatch.delenv("KQ_VERIFY_NAX_SPLITS", raising=False)
        return y

    y_def = run()
    assert _bits_equal(y_def, run(count))
    arms = _verify_nax_depths()[(codec, n_out, k)]
    assert tuple(_depth(e) for e in arms) == (count, count, other)
    ref = x.astype(mx.float32) @ ref_w
    err = float(mx.abs(y_def[:, :64].astype(mx.float32) - ref).max())
    assert err < 2e-2 * float(mx.abs(ref).max())


# Random q4_k and q5_k wire bytes cover every scale, min and fifth-bit
# pattern, against gguf-py's dequant. d and dmin are drawn in a sane
# half range, the other bytes uniform.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("splits", ["", "3"])
@pytest.mark.parametrize("n_out, k", [(136, 1024), (1000, 4096)])
@pytest.mark.parametrize("codec", ["q4_k", "q5_k"])
def test_verify_nax_kquant_random_wire(codec, n_out, k, splits, dtype, monkeypatch):
    from kqref import quants

    gtype, wpb, bpb, _, _ = CODECS[codec]
    rng = np.random.default_rng(5)
    wire = synth_wire(rng, codec, bpb, n_out * (k // wpb))
    dmin = rng.uniform(0.0, 0.08, wire.shape[0]).astype(np.float16)
    wire[:, 2:4] = dmin.view(np.uint8).reshape(-1, 2)
    wire = wire.reshape(n_out, (k // wpb) * bpb)
    ref = quants.dequantize(np.ascontiguousarray(wire), gtype)
    ref_w = mx.array(ref.astype(np.float32)).T
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w, s, ref_w)
    mx.random.seed(11)
    if splits:
        monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", splits)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, n_out, ms=range(1, 9), dtype=dtype, k=k)


# Random q6_k, q3_k and q2_k wire bytes cover every code, scale and high
# bit, with d (and the q2_k dmin) of both signs written at its offset,
# against gguf-py's dequant. The second d range is half-subnormal, as in
# real tensors with small weights. For q6_k the default and "5" counts
# split N 136, K 1024 into 8 and 4 and N 1000, K 3328 into 13 and 2, so
# splits also start on the second half of a superblock.
WIRE_D = {"q6_k": (208,), "q3_k": (108,), "q2_k": (80, 82)}


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("splits", ["", "5"])
@pytest.mark.parametrize("d_lo, d_hi", [(0.002, 0.01), (1e-6, 6e-5)])
@pytest.mark.parametrize("n_out, k", [(136, 1024), (1000, 3328), (40, 5120)])
@pytest.mark.parametrize("codec", list(WIRE_D))
def test_verify_nax_signed_d_random_wire(
    codec, n_out, k, d_lo, d_hi, splits, dtype, monkeypatch
):
    from kqref import quants

    gtype, wpb, bpb, _, _ = CODECS[codec]
    rng = np.random.default_rng(5)
    wire = synth_wire(rng, codec, bpb, n_out * (k // wpb))
    for off in WIRE_D[codec]:
        d = rng.uniform(d_lo, d_hi, wire.shape[0])
        d = d * rng.choice([-1, 1], wire.shape[0])
        wire[:, off : off + 2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    wire = wire.reshape(n_out, (k // wpb) * bpb)
    ref = quants.dequantize(np.ascontiguousarray(wire), gtype)
    assert np.isfinite(ref).all()
    ref_w = mx.array(ref.astype(np.float32)).T
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w, s, ref_w)
    mx.random.seed(11)
    if splits:
        monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", splits)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, n_out, ms=range(1, 9), dtype=dtype, k=k)


# Random q4_0 wire bytes cover every nibble, 0 included, and scales of
# both signs, against gguf-py's dequant. K 1024 and 4096 run the
# eight-block kernel and K 2176 the two-block kernel.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("splits", ["", "3"])
@pytest.mark.parametrize("n_out, k", [(136, 1024), (1000, 4096), (1000, 2176)])
def test_verify_nax_q4_0_random_wire(n_out, k, splits, dtype, monkeypatch):
    from kqref import quants

    gtype, wpb, bpb, _, _ = CODECS["q4_0"]
    rng = np.random.default_rng(5)
    wire = synth_wire(rng, "q4_0", bpb, n_out * (k // wpb))
    wire[:, 1] |= (rng.integers(0, 2, wire.shape[0]) << 7).astype(np.uint8)
    wire = wire.reshape(n_out, (k // wpb) * bpb)
    ref = quants.dequantize(np.ascontiguousarray(wire), gtype)
    ref_w = mx.array(ref.astype(np.float32)).T
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w, s, ref_w)
    mx.random.seed(11)
    if splits:
        monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", splits)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep("q4_0", w, s, ref_w, n_out, ms=range(1, 9), dtype=dtype, k=k)


# Random q4_1 wire bytes cover every nibble, 0 included, with d and m of
# both signs, against gguf-py's dequant. K 1024 and 4096 run the
# eight-block kernel and K 2176 the two-block kernel.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("splits", ["", "3"])
@pytest.mark.parametrize("n_out, k", [(136, 1024), (1000, 4096), (1000, 2176)])
def test_verify_nax_q4_1_random_wire(n_out, k, splits, dtype, monkeypatch):
    from kqref import quants

    gtype, wpb, bpb, _, _ = CODECS["q4_1"]
    rng = np.random.default_rng(5)
    wire = synth_wire(rng, "q4_1", bpb, n_out * (k // wpb))
    wire[:, 1] |= (rng.integers(0, 2, wire.shape[0]) << 7).astype(np.uint8)
    m = rng.uniform(-0.6, 0.3, wire.shape[0]).astype(np.float16)
    wire[:, 2:4] = m.view(np.uint8).reshape(-1, 2)
    wire = wire.reshape(n_out, (k // wpb) * bpb)
    ref = quants.dequantize(np.ascontiguousarray(wire), gtype)
    ref_w = mx.array(ref.astype(np.float32)).T
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w, s, ref_w)
    mx.random.seed(11)
    if splits:
        monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", splits)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep("q4_1", w, s, ref_w, n_out, ms=range(1, 9), dtype=dtype, k=k)


# Random iq4_xs and iq4_nl wire bytes cover every code and every 6-bit
# sub-block scale, with d of both signs, against gguf-py's dequant. The
# second d range is half-subnormal. The "3" count starts splits inside the
# K walk at K 3840 and 5376.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("splits", ["", "3"])
@pytest.mark.parametrize("d_lo, d_hi", [(0.002, 0.01), (1e-6, 6e-5)])
@pytest.mark.parametrize("n_out, k", [(136, 1024), (1000, 3840), (40, 5376)])
@pytest.mark.parametrize("codec", VNAX_IQ4)
def test_verify_nax_iq4_random_wire(
    codec, n_out, k, d_lo, d_hi, splits, dtype, monkeypatch
):
    from kqref import quants

    gtype, wpb, bpb, _, _ = CODECS[codec]
    rng = np.random.default_rng(5)
    wire = synth_wire(rng, codec, bpb, n_out * (k // wpb))
    d = rng.uniform(d_lo, d_hi, wire.shape[0])
    d = d * rng.choice([-1, 1], wire.shape[0])
    wire[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    wire = wire.reshape(n_out, (k // wpb) * bpb)
    ref = quants.dequantize(np.ascontiguousarray(wire), gtype)
    assert np.isfinite(ref).all()
    ref_w = mx.array(ref.astype(np.float32)).T
    w = mx.array(wire)
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w, s, ref_w)
    mx.random.seed(11)
    if splits:
        monkeypatch.setenv("KQ_VERIFY_NAX_SPLITS", splits)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    _sweep(codec, w, s, ref_w, n_out, ms=range(1, 9), dtype=dtype, k=k)


# The iq4_nl kernel reads 4-byte words, so a weight view that starts 2 mod
# 4 declines the route and the default routing serves it. A base 4 bytes
# in runs the route with the bits of the aligned weight.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("offset", [2, 4])
def test_verify_nax_iq4_nl_weight_alignment(offset, monkeypatch):
    k = 4096
    w, s, ref_w = _verify_mma_setup("iq4_nl", 2048, k=k)
    pad = mx.zeros((offset,), dtype=mx.uint8)
    wv = mx.concatenate([pad, w.reshape(-1)])[offset:].reshape(w.shape)
    mx.eval(wv)
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    x = (mx.random.normal((8, k)) * 0.5).astype(mx.bfloat16)
    if offset % 4:
        with pytest.raises(RuntimeError, match="does not serve"):
            mx.eval(kq.quantized_matmul(x, wv, s, "iq4_nl", transpose=True))
    else:
        y_nax = kq.quantized_matmul(x, wv, s, "iq4_nl", transpose=True)
        y_ref = kq.quantized_matmul(x, w, s, "iq4_nl", transpose=True)
        mx.eval(y_nax, y_ref)
        assert _bits_equal(y_nax, y_ref)
    monkeypatch.delenv("KQ_QMM_ROUTE")
    monkeypatch.delenv("KQ_QMM_ROUTE_STRICT")
    _sweep("iq4_nl", wv, s, ref_w, 2048, ms=[3, 4, 8], k=k)
    _rows_off(monkeypatch)
    y_def = _run_route(monkeypatch, x, wv, s, "iq4_nl")
    y_nax = _run_route(monkeypatch, x, w, s, "iq4_nl", "verify_nax")
    assert _bits_equal(y_def, y_nax) == (offset % 4 == 0)


# The iq4 entry by shape (kq_verify_nax_min_m): M 3 at K 6144 and wider
# and on a vocab head, M 4 at K 4096 to 5120 and at N 10240 and wider on a
# narrower K, M 5 on the other shapes from N 2048, none under N 2048. On
# float16 an entry under M 5 sits one row higher, except on a vocab head.
# KQ_QMM_LOG names verify_nax as the default route from the entry through
# M 8 and another route below it, and the default output carries the bits
# of verify_nax from the entry. Below it the bits can agree, since the
# split routes store float partials on float16.
VNAX_IQ4_ENTRY = [
    (2560, 6144, 3),
    (2048, 4096, 4),
    (2048, 5120, 4),
    (10240, 2560, 4),
    (10239, 2560, 5),
    (2048, 3840, 5),
    (2047, 6144, 0),
    (100000, 256, 3),
    (99999, 256, 4),
]


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("n_out, k, entry", VNAX_IQ4_ENTRY)
@pytest.mark.parametrize("codec", VNAX_IQ4)
def test_verify_nax_iq4_entry(codec, n_out, k, entry, dtype, monkeypatch):
    _clear_levers(monkeypatch)
    if dtype == mx.float16 and 0 < entry < 5 and n_out < 100000:
        entry += 1
    gtype, wpb, bpb, _, _ = CODECS[codec]
    rng = np.random.default_rng(3)
    seed = synth_wire(rng, codec, bpb, 64 * (k // wpb)).reshape(64, -1)
    w = mx.contiguous(mx.tile(mx.array(seed), (n_out // 64 + 1, 1))[:n_out])
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w)
    ms = (2, 3, 4, 5, 8)
    name = "float16" if dtype == mx.float16 else "bfloat16"
    calls = [{"codec": codec, "shape": [m, k], "n": n_out, "dtype": name} for m in ms]
    routes = [_route_of(e) for e in _logged(calls, {})]
    for m, route in zip(ms, routes, strict=True):
        x = (mx.random.normal((m, k)) * 0.5).astype(dtype)
        y_def = _run_route(monkeypatch, x, w, s, codec)
        y_nax = _run_route(monkeypatch, x, w, s, codec, "verify_nax")
        tag = f"{codec} N{n_out} K{k} M{m} entry {entry}"
        assert (route == "verify_nax") == (0 < entry <= m), (tag, route)
        if 0 < entry <= m:
            assert _bits_equal(y_def, y_nax), tag


# The nvfp4 entry by shape (kq_verify_nax_min_m): M 3 on a vocab head,
# none at N 512 and below, M 2 at N 513 to 1024, M 3 up to N 2048 from K
# 4096 and M 4 below it, and at wider N M 2 from K 6144 and below it M 3
# on bfloat16 and M 4 on float16. Checked as the iq4 entry is, with per-row
# qmv off, which runs ahead of the entry by default.
VNAX_NVFP4_SHAPES = [
    (100000, 256),
    (100000, 6144),
    (99999, 256),
    (512, 8192),
    (513, 8192),
    (2560, 6144),
    (2560, 6016),
    (1024, 2048),
    (1025, 4096),
    (2048, 4096),
    (2049, 4096),
    (2048, 3968),
]


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("n_out, k", VNAX_NVFP4_SHAPES)
def test_verify_nax_nvfp4_entry(n_out, k, dtype, monkeypatch):
    _clear_levers(monkeypatch)
    monkeypatch.setenv("KQ_NAX_QMV", "0")
    f16 = dtype == mx.float16
    entry = _nvfp4_vnax_entry(n_out, k, f16)
    rng = np.random.default_rng(3)
    seed = synth_wire(rng, "nvfp4", 36, 64 * (k // 64), nvfp4_scales=(0x08, 0x11))
    seed = seed.reshape(64, -1)
    w = mx.contiguous(mx.tile(mx.array(seed), (n_out // 64 + 1, 1))[:n_out])
    s = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(w)
    ms = (2, 3, 4, 5, 8)
    name = "float16" if f16 else "bfloat16"
    calls = [{"codec": "nvfp4", "shape": [m, k], "n": n_out, "dtype": name} for m in ms]
    routes = [_route_of(e) for e in _logged(calls, {"KQ_NAX_QMV": "0"})]
    for m, route in zip(ms, routes, strict=True):
        tag = f"nvfp4 N{n_out} K{k} M{m} entry {entry}"
        assert (route == "verify_nax") == (entry <= m), (tag, route)
        if entry <= m:
            x = (mx.random.normal((m, k)) * 0.5).astype(dtype)
            y_def = _run_route(monkeypatch, x, w, s, "nvfp4")
            y_nax = _run_route(monkeypatch, x, w, s, "nvfp4", "verify_nax")
            assert _bits_equal(y_def, y_nax), tag


# KQ_DISABLE_NAX turns the route off with the other NAX routes.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("codec", VNAX_CODECS + VNAX_IQ4)
def test_verify_nax_disable_nax(codec, monkeypatch):
    w, s, ref_w = _setup(codec, 1000)
    monkeypatch.setenv("KQ_DISABLE_NAX", "1")
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    x = mx.zeros((8, K), dtype=mx.bfloat16)
    with pytest.raises(RuntimeError, match="does not serve"):
        mx.eval(kq.quantized_matmul(x, w, s, codec, transpose=True))
    monkeypatch.delenv("KQ_QMM_ROUTE")
    monkeypatch.delenv("KQ_QMM_ROUTE_STRICT")
    _sweep(codec, w, s, ref_w, 1000, ms=[3, 5, 8])


# The verify_nax codecs that read one activation step at a time read two
# steps in one 16-byte load where x starts on a 16-byte boundary, one step
# per 8-byte load where it starts 8 bytes past one, and x from an aligned
# copy elsewhere. Each arm multiplies the same values in the same order: x
# at offset 0 (the paired load), at offset 0 with KQ_VNAX_X16=0, at every
# 2-byte offset from 2 to 14 bytes (8 bytes: one load per step; the others:
# the copy, paired) and at 16 bytes (the paired load off the buffer start).
X16_ARMS = [(0, None), (0, "0"), *[(e, None) for e in range(1, 9)]]


def x16_variant(off, lever):
    # The KQ_QMM_LOG name end of the pipeline an arm takes.
    x8 = lever is not None or (2 * off) % 16 == 8
    return "_x8(_pf32)?$" if x8 else "_x16(_pf32)?$"


def x16_reads(off, what):
    # (copies, xa): the copy an arm makes of x and the x offset its kernel
    # logs. x off an 8-byte boundary is copied; x8 reads x 8 bytes in.
    b = 2 * off
    return ([(what, b % 8)], [0]) if b % 8 else ([], [b % 16])


X16_SPLITS = [None, "3"]
X16_DTYPES = ["bfloat16", "float16"]


@functools.cache
def _x16_digests():
    cases = [
        (codec, m, dtype, splits)
        for codec in VNAX_CODECS + VNAX_IQ4
        for m in range(2, 9)
        for dtype in X16_DTYPES
        for splits in X16_SPLITS
    ]
    calls = [
        {
            "codec": codec,
            "shape": [m, K],
            "n": 1000,
            "dtype": dtype,
            "seed": m,
            "x_offset": off,
            "env": {"KQ_VNAX_X16": lever, "KQ_VERIFY_NAX_SPLITS": splits},
        }
        for codec, m, dtype, splits in cases
        for off, lever in X16_ARMS
    ]
    env = {
        "KQ_QMM_LOG": "1",
        "KQ_TUNE_LIVE": "1",
        "KQ_QMM_ROUTE": "verify_nax",
        "KQ_QMM_ROUTE_STRICT": "1",
    }
    res = run_probe(calls, env=env, check=False)
    n = len(X16_ARMS)
    return {c: res[n * i : n * i + n] for i, c in enumerate(cases)}


@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("codec", VNAX_CODECS + VNAX_IQ4)
def test_verify_nax_x16_bits(codec):
    for (c, m, dtype, splits), arms in _x16_digests().items():
        if c != codec:
            continue
        tag = f"{codec} M{m} {dtype} splits {splits}"
        for (off, lever), r in zip(X16_ARMS, arms, strict=True):
            assert r["error"] is None, (tag, off, lever, r["error"])
            ((name, _),) = r["kernels"]
            assert "_verify_nax_" in name, (tag, name)
            assert re.search(x16_variant(off, lever), name), (tag, off, lever, name)
            copies, xa = x16_reads(off, "quantized_matmul x")
            assert (r["copies"], r["xa"]) == (copies, xa), (tag, off, lever)
            assert r["digest"] == arms[0]["digest"], (tag, off, lever)


# verify_nax folds the block scale into half weights and accumulates in
# float32, so one activation channel near the top of the half range stays
# finite and within the contract.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("codec", VNAX_CODECS)
def test_verify_nax_outlier_channel(codec, dtype, monkeypatch):
    # nvfp4's default synthetic scales (0.5 to 2) put the exact outputs past
    # the float16 range; 1/64 to 1/32 matches the other codecs' weights.
    w, s, ref_w = _setup(codec, 1000, nvfp4_scales=(0x08, 0x11))
    monkeypatch.setenv("KQ_QMM_ROUTE", "verify_nax")
    monkeypatch.setenv("KQ_QMM_ROUTE_STRICT", "1")
    for m in (1, 5, 8):
        x = mx.random.normal((m, K)) * 0.5
        x[:, 7] = 3.0e4
        x = x.astype(dtype)
        y = kq.quantized_matmul(x, w, s, codec, transpose=True).astype(mx.float32)
        ref = x.astype(mx.float32) @ ref_w
        mx.eval(y, ref)
        assert bool(mx.isfinite(y).all()), f"{codec} M{m}: non-finite output"
        err = float((mx.abs(y - ref)).max() / (mx.abs(ref).max() + 1e-6))
        assert err < 2e-2, f"{codec} M{m}: rel err {err:.3e}"


def _bits_equal(a, b):
    return bool(mx.array_equal(a, b).item())


# The default route dispatches verify_nax from its entry, and
# KQ_VERIFY_NAX moves the entry both ways: KQ_QMM_LOG names the route each
# case expects, the default output is bit-identical to that route forced,
# and verify_nax agrees with a second kernel (verify_mma, or NAX split-K
# for the codecs without it) to the output rounding. Below the entry and
# with verify_nax off, the case expects the table's route: pq2_0, q4_0 and
# q4_1 fall back to verify_mma at M 8, the others to NAX split-K.
# The route is chosen when the graph evaluates, so each output evaluates
# under its own environment. Per-row qmv claims these widths at N 1000 by
# default, so it is off here.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("codec", VNAX_CODECS)
def test_verify_nax_default_dispatch(codec, dtype, monkeypatch):
    monkeypatch.setenv("KQ_NAX_QMV", "0")
    _rows_off(monkeypatch)
    w, s, _ = _setup(codec, 1000)

    def run(x, route=None):
        if route is None:
            monkeypatch.delenv("KQ_QMM_ROUTE", raising=False)
        else:
            monkeypatch.setenv("KQ_QMM_ROUTE", route)
        y = kq.quantized_matmul(x, w, s, codec, transpose=True)
        mx.eval(y)
        monkeypatch.delenv("KQ_QMM_ROUTE", raising=False)
        return y

    e = VNAX_ENTRY[codec]
    cases = [
        (e - 1, None, _nax_default_route(codec, 1000, e - 1, qmv=False)),
        (e, None, "verify_nax"),
        ((e + 8) // 2, None, "verify_nax"),
        (8, None, "verify_nax"),
        (2, "2", "verify_nax"),
        (8, "0", _nax_default_route(codec, 1000, 8, qmv=False, vnax=False)),
    ]
    dname = "float16" if dtype == mx.float16 else "bfloat16"
    calls = [
        {
            "codec": codec,
            "shape": [m, K],
            "n": 1000,
            "dtype": dname,
            "env": {"KQ_VERIFY_NAX": entry},
        }
        for m, entry, _ in cases
    ]
    routes = [_route_of(e) for e in _logged(calls, {"KQ_NAX_QMV": "0"})]
    for (m, entry, expect), route in zip(cases, routes, strict=True):
        assert route == _family(expect), (codec, m, entry, expect, route)
    for m, entry, expect in cases:
        if entry is None:
            monkeypatch.delenv("KQ_VERIFY_NAX", raising=False)
        else:
            monkeypatch.setenv("KQ_VERIFY_NAX", entry)
        x = (mx.random.normal((m, K)) * 0.5).astype(dtype)
        y_def = run(x)
        alt = "verify_mma" if codec in VMMA_CODECS else "nax_splitk"
        ys = {r: run(x, r) for r in ("verify_nax", alt, expect)}
        tag = f"{codec} M{m} KQ_VERIFY_NAX={entry}"
        assert _bits_equal(y_def, ys[expect]), f"{tag} vs {expect}"
        y_nax, y_mma = ys["verify_nax"], ys[alt]
        err = float(
            mx.abs(y_nax.astype(mx.float32) - y_mma.astype(mx.float32)).max()
            / (mx.abs(y_mma.astype(mx.float32)).max() + 1e-6)
        )
        assert err < 2e-2, f"{tag}: verify_nax vs {alt} rel err {err:.3e}"


# A forced KQ_VERIFY_MMA or KQ_QMM_SPLITK_NAX takes precedence over the
# default verify_nax entry, so an A/B arm times the route it names. An
# explicit KQ_VERIFY_NAX wins back. On a codec verify_mma does not serve,
# a forced KQ_VERIFY_MMA leaves verify_nax in place. Per-row qmv is off,
# as above. KQ_QMM_LOG names the route of each arm, and each arm matches
# that route forced bit for bit.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("codec", VNAX_CODECS)
def test_verify_nax_yields_to_forced_levers(codec, monkeypatch):
    m = max(6, VNAX_ENTRY[codec])
    mma = "verify_mma" if codec in VMMA_CODECS else "verify_nax"
    arms = [
        ({"KQ_VERIFY_MMA": "2"}, mma),
        ({"KQ_VERIFY_MMA": str(m + 1)}, "verify_nax"),
        ({"KQ_QMM_SPLITK_NAX": "8"}, "nax_splitk"),
        ({"KQ_QMM_SPLITK_NAX": "8", "KQ_VERIFY_NAX": "3"}, "verify_nax"),
    ]
    clear = {"KQ_VERIFY_MMA": None, "KQ_QMM_SPLITK_NAX": None, "KQ_VERIFY_NAX": None}
    calls = [
        {"codec": codec, "shape": [m, K], "n": 1000, "env": {**clear, **env}}
        for env, _ in arms
    ]
    got = [_route_of(e) for e in _logged(calls, {"KQ_NAX_QMV": "0"})]
    assert got == [r for _, r in arms], got
    monkeypatch.setenv("KQ_NAX_QMV", "0")
    _rows_off(monkeypatch)
    w, s, _ = _setup(codec, 1000)
    x = (mx.random.normal((m, K)) * 0.5).astype(mx.bfloat16)

    def run(route=None, **env):
        for k in ("KQ_VERIFY_MMA", "KQ_QMM_SPLITK_NAX", "KQ_VERIFY_NAX"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        if route is None:
            monkeypatch.delenv("KQ_QMM_ROUTE", raising=False)
        else:
            monkeypatch.setenv("KQ_QMM_ROUTE", route)
        y = kq.quantized_matmul(x, w, s, codec, transpose=True)
        mx.eval(y)
        return y

    y_nax = run("verify_nax")
    y_sk = run("nax_splitk", KQ_QMM_SPLITK_NAX="8")
    if codec in VMMA_CODECS:
        y_mma = run("verify_mma")
        assert _bits_equal(run(KQ_VERIFY_MMA="2"), y_mma)
    else:
        assert _bits_equal(run(KQ_VERIFY_MMA="2"), y_nax)
    assert _bits_equal(run(KQ_VERIFY_MMA=str(m + 1)), y_nax)
    assert _bits_equal(run(KQ_QMM_SPLITK_NAX="8"), y_sk)
    assert _bits_equal(run(KQ_QMM_SPLITK_NAX="8", KQ_VERIFY_NAX="3"), y_nax)


# q6_k, q3_k and q2_k enter verify_nax at M 3 on a vocab head (N >=
# 100000). One row below the boundary they take their entry for wide N,
# with mv_ext below it.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX verify only")
@pytest.mark.parametrize("codec", ["q6_k", "q3_k", "q2_k"])
def test_verify_nax_head_entry(codec, monkeypatch):
    _clear_levers(monkeypatch)
    k = 256
    wf = mx.random.normal((64, k), key=mx.random.key(3)) * 0.1
    w1, s = kq.quantize(wf, codec)
    w = mx.contiguous(mx.tile(w1, (100000 // 64 + 1, 1))[:100000])
    mx.eval(w, s)
    for n, vnax_m in ((100000, 3), (99999, _vnax_entry(codec, 99999))):
        wn = w[:n]
        for m in (3, 4, 5):
            x = (mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16)
            expect = "verify_nax" if m >= vnax_m else "mv_ext"
            other = "mv_ext" if expect == "verify_nax" else "verify_nax"
            y_def = _run_route(monkeypatch, x, wn, s, codec)
            y_exp = _run_route(monkeypatch, x, wn, s, codec, expect)
            y_oth = _run_route(monkeypatch, x, wn, s, codec, other)
            tag = f"{codec} N{n} M{m} expect {expect}"
            assert _bits_equal(y_def, y_exp), tag
            assert not _bits_equal(y_def, y_oth), tag


# nvfp4's per-row qmv stops at M 1 on a vocab head (N >= 100000), where
# mv_ext runs faster at M 2, and takes M 2 one row below it.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX routing only")
def test_nax_qmv_nvfp4_head(monkeypatch):
    _clear_levers(monkeypatch)
    calls = [{"codec": "nvfp4", "shape": [2, 256], "n": n} for n in (100000, 99999)]
    names = [_one_kernel(e)[0] for e in _logged(calls, {})]
    assert "_mv_ext_" in names[0] and "_qmv_" in names[1], names


# nvfp4's qmv limit where mv_ext runs one row above it: M 2 at N 1025 to
# 2048 (verify_nax enters at M 4 there at K 1024) and above N 2048.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX routing only")
def test_nax_qmv_nvfp4_limits(monkeypatch):
    _clear_levers(monkeypatch)
    cases = [(2048, 2, "_qmv_"), (2048, 3, "_mv_ext_"), (2049, 2, "_qmv_")]
    calls = [{"codec": "nvfp4", "shape": [m, 1024], "n": n} for n, m, _ in cases]
    for (n, m, frag), e in zip(cases, _logged(calls, {}), strict=True):
        assert frag in _one_kernel(e)[0], (n, m, frag)


# nvfp4's one-row tiling at 40 cores: fine up to N 32768, except a coarse
# band at N 2049 to 2560, and at N 1537 to 2048 from K 5120. KQ_GPU_CORES 20
# halves the band edges, and KQ_QMV_FINE forces either tiling.
@pytest.mark.skipif(force_cpu(), reason="GPU tiling")
@pytest.mark.parametrize(
    "env, cases",
    [
        (
            {"KQ_GPU_CORES": "40"},
            [
                (2048, 4096, True),
                (2049, 4096, False),
                (2560, 2048, False),
                (2561, 4096, True),
                (1536, 8192, True),
                (1537, 8192, False),
                (1792, 5056, True),
                (1792, 5120, False),
            ],
        ),
        (
            {"KQ_GPU_CORES": "20"},
            [
                (1024, 4096, True),
                (1025, 4096, False),
                (1280, 4096, False),
                (1281, 4096, True),
                (768, 8192, True),
                (769, 8192, False),
            ],
        ),
        ({"KQ_QMV_FINE": "1"}, [(2304, 4096, True), (1792, 8192, True)]),
        ({"KQ_QMV_FINE": "0"}, [(1024, 4096, False), (4096, 4096, False)]),
    ],
)
def test_nvfp4_fine_tiling_band(env, cases, monkeypatch):
    _clear_levers(monkeypatch)
    for k in ("KQ_QMV_FINE", "KQ_GPU_CORES"):
        monkeypatch.delenv(k, raising=False)
    calls = [{"codec": "nvfp4", "shape": [1, k], "n": n} for n, k, _ in cases]
    for (n, k, fine), e in zip(cases, _logged(calls, env), strict=True):
        name = _one_kernel(e)[0]
        assert ("_fine_" in name) == fine, (env, n, k, name)


# kq_nax_small_m for the codecs the dispatch tests pin: the per-row qmv
# limit per N bucket (N <= 512, 1024, 2048, larger), then the split-K
# entries for N <= 1024 and above (99: none, which the table writes as 0).
NAX_SMALL_M = {
    "mxfp4": ((1, 1, 1, 1), 99, 99),
    "q3_k": ((7, 3, 1, 1), 5, 5),
    "q2_k": ((8, 5, 3, 2), 2, 5),
    "pq2_0": ((8, 5, 3, 2), 9, 9),
    "q2_0": ((8, 5, 3, 2), 9, 9),
    "nvfp4": ((6, 3, 2, 2), 2, 6),
    "ptq1_0": ((8, 5, 3, 2), 9, 9),
    "q4_0": ((8, 6, 3, 2), 8, 8),
    "q4_1": ((8, 6, 3, 2), 8, 8),
    "q4_k": ((8, 5, 4, 2), 2, 5),
    "q5_k": ((7, 3, 2, 1), 2, 5),
    "q6_k": ((7, 2, 1, 1), 8, 9),
    "q8_0": ((7, 5, 2, 1), 2, 7),
    "iq2_xs": ((1, 1, 1, 1), 2, 4),
    "iq2_xxs": ((8, 5, 2, 1), 9, 13),
}
# verify_mma entries on NAX GPUs (kq_verify_mma_min_m_nax), which
# verify_nax shadows on the codecs it serves, and the qmv rows per
# threadgroup of the two codecs whose M 2 mat-vec route is verify_qmv.
# The Prism codecs take verify_qmv through M 4 (kq_prism_verify_max_m).
VMMA_NAX_ENTRY = {"ptq1_0": 3, "pq2_0": 5, "q2_0": 5, "q4_0": 5, "q4_1": 5}
QMV_BN = {"q4_k": 4, "q8_0": 8}
PRISM_VERIFY_MAX_M = {"pq2_0": 4, "ptq1_0": 4, "q2_0": 4}
# Per-row qmv, mv_ext and verify_qmv dot the exact weights in float32 and
# agree bit for bit on most codecs, and log no kernel, so a pin cannot tell
# them apart. verify_mma also sums the exact weights in float32, and
# KQ_QMM_LOG names it and the other logged routes.
# Read once per process, so the default routing tests skip when they are set.
STATIC_LEVERS = ("KQ_VERIFY_EXT", "KQ_QMM_SPLITK")


# The table below N 100000. Vocab-head widths move the q6_k, q3_k and q2_k
# entries, which test_verify_nax_head_entry covers.
def _nax_default_route(codec, n, m, qmv=True, vnax=True):
    assert n < 100000, n
    qmv_m, splitk_small, splitk = NAX_SMALL_M[codec]
    b = 0 if n <= 512 else 1 if n <= 1024 else 2 if n <= 2048 else 3
    if qmv and m <= qmv_m[b]:
        return "qmv"
    if vnax and _vnax_entry(codec, n) <= m <= 8:
        return "verify_nax"
    if VMMA_NAX_ENTRY.get(codec, 9) <= m <= 8:
        return "verify_mma"
    if m >= (splitk_small if n <= 1024 else splitk):
        return "nax_splitk"
    if m <= PRISM_VERIFY_MAX_M.get(codec, 0):
        return "verify_qmv"
    if m == 2 and codec in QMV_BN:
        return "verify_qmv" if n % QMV_BN[codec] == 0 else "qmv"
    return "mv_ext"


def _run_route(monkeypatch, x, w, s, codec, route=None):
    if route is None:
        monkeypatch.delenv("KQ_QMM_ROUTE", raising=False)
    else:
        monkeypatch.setenv("KQ_QMM_ROUTE", route)
    y = kq.quantized_matmul(x, w, s, codec, transpose=True)
    mx.eval(y)
    monkeypatch.delenv("KQ_QMM_ROUTE", raising=False)
    return y


def _clear_levers(monkeypatch):
    if any(os.environ.get(k) is not None for k in STATIC_LEVERS):
        pytest.skip("a process-static routing lever is set")
    for k in (
        "KQ_NAX_QMV",
        "KQ_VERIFY_NAX",
        "KQ_VERIFY_MMA",
        "KQ_QMM_SPLITK_NAX",
        "KQ_DISABLE_NAX",
        "KQ_QMM_ROUTE",
        "KQ_QMM_ROUTE_STRICT",
    ):
        monkeypatch.delenv(k, raising=False)
    _rows_off(monkeypatch)


# The default small-M routing on NAX GPUs runs the kernel the per-codec
# table names, bit for bit, on both sides of every N bucket edge and of
# the q2_k verify_nax width, and across each seam: the qmv limit, the
# verify routes, the split-K entry and the mat-vec band between. KQ_QMM_LOG
# names each default route that logs, and shows the mat-vec pins log none.
NAX_SMALL_M_N = [512, 513, 1024, 1025, 2048, 2049, 4096, 4097]


def _nax_small_m_ms(codec):
    return [2, 3, 4, 5, 6, 7, 8, 9] + ([12, 13] if codec == "iq2_xxs" else [])


@functools.cache
def _nax_small_m_routes():
    """_route_of the default call per (codec, N, M), from one probe."""
    cases = [
        (c, n, m) for c in sorted(NAX_SMALL_M) for n in NAX_SMALL_M_N
        for m in _nax_small_m_ms(c)
    ]  # fmt: skip
    calls = [{"codec": c, "shape": [m, K], "n": n} for c, n, m in cases]
    return dict(zip(cases, map(_route_of, _logged(calls, {})), strict=True))


@pytest.mark.skipif(not kq.nax_available(), reason="NAX routing only")
@pytest.mark.parametrize("n_out", NAX_SMALL_M_N)
@pytest.mark.parametrize("codec", sorted(NAX_SMALL_M))
def test_nax_small_m_default_dispatch(codec, n_out, monkeypatch):
    _clear_levers(monkeypatch)
    routes = _nax_small_m_routes()
    w, s, _ = _setup(codec, n_out)
    for m in _nax_small_m_ms(codec):
        x = (mx.random.normal((m, K)) * 0.5).astype(mx.bfloat16)
        expect = _nax_default_route(codec, n_out, m)
        tag = f"{codec} N{n_out} M{m} expect {expect}"
        assert routes[(codec, n_out, m)] == _family(expect), tag
        y_def = _run_route(monkeypatch, x, w, s, codec)
        y_exp = _run_route(monkeypatch, x, w, s, codec, expect)
        assert _bits_equal(y_def, y_exp), tag


# KQ_NAX_QMV=0 turns the route off and a value sets the limit at every N.
# The default yields to a forced KQ_VERIFY_NAX or KQ_VERIFY_MMA on a codec
# they serve and to a forced KQ_QMM_SPLITK_NAX, and an explicit
# KQ_NAX_QMV wins back. KQ_DISABLE_NAX turns it off with the NAX routes.
# KQ_QMM_LOG names the route of each arm (codec, N, M, levers, route), and
# each arm matches that route forced bit for bit.
QMV_LEVER_ARMS = [
    ("q4_0", 500, 4, {}, "qmv"),
    ("q4_0", 500, 4, {"KQ_NAX_QMV": "0"}, "verify_nax"),
    ("q4_0", 500, 4, {"KQ_VERIFY_NAX": "3"}, "verify_nax"),
    ("q4_0", 500, 4, {"KQ_VERIFY_NAX": "5"}, "qmv"),
    ("q4_0", 500, 4, {"KQ_VERIFY_MMA": "2", "KQ_VERIFY_NAX": "0"}, "verify_mma"),
    ("q4_0", 500, 4, {"KQ_QMM_SPLITK_NAX": "8"}, "nax_splitk"),
    ("q4_0", 500, 4, {"KQ_QMM_SPLITK_NAX": "8", "KQ_NAX_QMV": "4"}, "qmv"),
    ("q4_1", 500, 4, {}, "qmv"),
    ("q4_1", 500, 4, {"KQ_NAX_QMV": "0"}, "verify_nax"),
    ("q4_1", 500, 4, {"KQ_VERIFY_MMA": "2", "KQ_VERIFY_NAX": "0"}, "verify_mma"),
    ("q5_1", 500, 4, {"KQ_VERIFY_NAX": "2"}, "qmv"),
    ("q5_1", 500, 4, {"KQ_VERIFY_MMA": "2"}, "qmv"),
    ("q5_1", 4096, 6, {}, "nax_splitk"),
    ("q5_1", 4096, 6, {"KQ_NAX_QMV": "6"}, "qmv"),
    ("pq2_0", 500, 5, {"KQ_DISABLE_NAX": "1"}, "verify_mma"),
    ("pq2_0", 500, 5, {"KQ_DISABLE_NAX": "1", "KQ_NAX_QMV": "8"}, "verify_mma"),
]


@pytest.mark.skipif(not kq.nax_available(), reason="NAX routing only")
def test_nax_qmv_levers(monkeypatch):
    _clear_levers(monkeypatch)
    levers = dict.fromkeys(k for arm in QMV_LEVER_ARMS for k in arm[3])
    calls = [
        {"codec": c, "shape": [m, K], "n": n, "env": {**levers, **env}}
        for c, n, m, env, _ in QMV_LEVER_ARMS
    ]
    got = [_route_of(e) for e in _logged(calls, {})]
    assert got == [_family(arm[4]) for arm in QMV_LEVER_ARMS], got

    def run(codec, w, s, x, route=None, **env):
        _clear_levers(monkeypatch)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        y = _run_route(monkeypatch, x, w, s, codec, route)
        _clear_levers(monkeypatch)
        return y

    for c in ("q4_0", "q4_1"):
        w, s, _ = _setup(c, 500)
        x = (mx.random.normal((4, K)) * 0.5).astype(mx.bfloat16)
        y_qmv = run(c, w, s, x, "qmv")
        y_nax = run(c, w, s, x, "verify_nax")
        y_mma = run(c, w, s, x, "verify_mma")
        y_sk = run(c, w, s, x, "nax_splitk", KQ_QMM_SPLITK_NAX="8")
        assert _bits_equal(run(c, w, s, x), y_qmv)
        assert _bits_equal(run(c, w, s, x, KQ_NAX_QMV="0"), y_nax)
        assert _bits_equal(run(c, w, s, x, KQ_VERIFY_NAX="3"), y_nax)
        assert _bits_equal(run(c, w, s, x, KQ_VERIFY_NAX="5"), y_qmv)
        y = run(c, w, s, x, KQ_VERIFY_MMA="2", KQ_VERIFY_NAX="0")
        assert _bits_equal(y, y_mma)
        assert _bits_equal(run(c, w, s, x, KQ_QMM_SPLITK_NAX="8"), y_sk)
        y = run(c, w, s, x, KQ_QMM_SPLITK_NAX="8", KQ_NAX_QMV="4")
        assert _bits_equal(y, y_qmv)

    # A verify lever on a codec it does not serve leaves qmv in place: at
    # N 500 the q5_1 limit is 4 and split-K enters at 2.
    w, s, _ = _setup("q5_1", 500)
    x = (mx.random.normal((4, K)) * 0.5).astype(mx.bfloat16)
    y_qmv = run("q5_1", w, s, x, "qmv")
    assert _bits_equal(run("q5_1", w, s, x, KQ_VERIFY_NAX="2"), y_qmv)
    assert _bits_equal(run("q5_1", w, s, x, KQ_VERIFY_MMA="2"), y_qmv)

    # KQ_NAX_QMV widens the route past the table at a large N.
    w, s, _ = _setup("q5_1", 4096)
    x = (mx.random.normal((6, K)) * 0.5).astype(mx.bfloat16)
    y_qmv = run("q5_1", w, s, x, "qmv")
    y_sk = run("q5_1", w, s, x, "nax_splitk")
    assert _bits_equal(run("q5_1", w, s, x), y_sk)
    assert _bits_equal(run("q5_1", w, s, x, KQ_NAX_QMV="6"), y_qmv)

    # KQ_DISABLE_NAX turns the route off even when KQ_NAX_QMV asks for it:
    # pq2_0 at M 5 runs verify_mma either way.
    w, s, _ = _setup("pq2_0", 500)
    x = (mx.random.normal((5, K)) * 0.5).astype(mx.bfloat16)
    y_off = run("pq2_0", w, s, x, KQ_DISABLE_NAX="1")
    assert _bits_equal(y_off, run("pq2_0", w, s, x, "verify_mma"))
    y = run("pq2_0", w, s, x, KQ_DISABLE_NAX="1", KQ_NAX_QMV="8")
    assert _bits_equal(y, y_off)


# Probe for the process-static levers: prints, per named route, whether the
# default output equals that route's output bit for bit, and marks each run
# on stderr ahead of the kernels KQ_QMM_LOG names for it.
_STATIC_PROBE = """
import json, os, sys
import mlx.core as mx
import mlx_kquant as kq
codec, m = sys.argv[1], int(sys.argv[2])
mx.random.seed(11)
w, s = kq.quantize(mx.random.normal((1000, 1024)) * 0.1, codec)
x = (mx.random.normal((m, 1024)) * 0.5).astype(mx.bfloat16)
def run(route=None):
    os.environ.pop("KQ_QMM_ROUTE", None)
    if route:
        os.environ["KQ_QMM_ROUTE"] = route
    os.write(2, ("[run] " + (route or "default") + chr(10)).encode())
    y = kq.quantized_matmul(x, w, s, codec, transpose=True)
    mx.eval(y)
    return y
y = run()
print(json.dumps({r: bool(mx.array_equal(y, run(r)).item()) for r in sys.argv[3:]}))
"""


def _logged_kernels(stderr):
    """Kernel names KQ_QMM_LOG printed per [run] marker of _STATIC_PROBE."""
    names, cur = {}, None
    for line in stderr.splitlines():
        if line.startswith("[run] "):
            cur = line.split()[1]
            names[cur] = []
        elif line.startswith("[kq qmm] ") and cur is not None:
            names[cur].append(line.split()[2])
    return names


# KQ_VERIFY_EXT and KQ_QMM_SPLITK are read once per process, so each case
# runs in a fresh interpreter. A set KQ_VERIFY_EXT keeps per-row qmv and
# NAX split-K off the mat-vec band, and a forced KQ_QMM_SPLITK keeps them
# off its band. At N 1000 the q5_1 qmv limit is 3 and split-K enters at 2,
# and pq2_0 runs verify_nax from M 3, which neither lever moves.
@pytest.mark.skipif(not kq.nax_available(), reason="NAX routing only")
@pytest.mark.parametrize(
    "lever, codec, m, expect, other",
    [
        ("KQ_VERIFY_EXT=1", "q5_1", 3, "mv_ext", "nax_splitk"),
        ("KQ_VERIFY_EXT=1", "pq2_0", 3, "verify_nax", "qmv"),
        ("KQ_VERIFY_EXT=0", "q5_1", 3, "verify_qmv", "nax_splitk"),
        ("KQ_VERIFY_EXT=0", "pq2_0", 3, "verify_nax", "qmv"),
        ("KQ_QMM_SPLITK=8", "q5_1", 3, "splitk", "qmv,nax_splitk"),
    ],
)
def test_nax_small_m_yields_to_static_levers(lever, codec, m, expect, other):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    name, value = lever.split("=")
    env[name] = value
    env["KQ_QMM_LOG"] = "1"
    others = other.split(",")
    out = subprocess.run(
        [sys.executable, "-c", _STATIC_PROBE, codec, str(m), expect, *others],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    bits = json.loads(out.stdout.strip().splitlines()[-1])
    names = _logged_kernels(out.stderr)
    # A route matches the default when its output bits and its logged
    # kernels both do: two routes can agree in every bit, split routes most
    # of all with float partials.
    res = {r: bits[r] and names[r] == names["default"] for r in bits}
    assert res[expect] and not any(res[o] for o in others), (lever, codec, m, res)
