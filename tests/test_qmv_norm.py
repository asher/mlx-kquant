"""Quantized matmul with an RMSNorm epilogue (quantized_matmul_rms_norm).

One row of a float16 or bfloat16 x by a q8_0 weight, on a GPU where
quantized_matmul takes the split-K mat-vec, runs as one dispatch with the
bits of quantized_matmul then mx.fast.rms_norm. Where a lever moves
quantized_matmul to another route, that route runs and the same kernel
norms its output in place, so the bits stay the two ops'. Every other case
builds the two ops.
"""

from __future__ import annotations

import functools
import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

GPU = not os.environ.get("KQUANT_FORCE_CPU") and mx.default_device() == mx.gpu
gpu_only = pytest.mark.skipif(not GPU, reason="Metal kernel")

NO_SCALES = mx.zeros((1,), mx.uint8)
KERNEL = "qmv_splitk_norm"


def _weight(n, k, codec="q8_0", seed=0):
    rng = np.random.default_rng(n + k + seed)
    wf = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    w, _ = kq.quantize(mx.array(wf), codec)
    mx.eval(w)
    return w


def _x(shape, dtype, seed=3):
    rng = np.random.default_rng(seed)
    return mx.array((rng.standard_normal(shape) * 0.7).astype(np.float32)).astype(dtype)


def _nw(n, dtype, seed=5):
    rng = np.random.default_rng(seed)
    return mx.array(rng.uniform(0.5, 1.5, (n,)).astype(np.float32)).astype(dtype)


def _ops(x, w, nw, eps, codec="q8_0"):
    y = kq.quantized_matmul(x, w, NO_SCALES, codec, transpose=True)
    return mx.fast.rms_norm(y, nw, eps)


def _same(a, b):
    mx.eval(a, b)
    assert a.shape == b.shape and a.dtype == b.dtype
    return mx.array_equal(a, b).item()


def _kernels(fn):
    """The pipelines one call of fn launches, with their grids."""
    mx.eval(fn())
    mx.synchronize()
    kq.encoder_trace_begin()
    y = fn()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    out, pso = [], None
    for line in lines:
        if line.startswith("pso "):
            pso = line[4:]
        elif line.startswith(("groups", "threads")) and pso:
            out.append((pso, line))
    return out


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "n,k",
    [(1024, 4096), (1536, 7168), (4096, 2048), (1000, 512), (2, 256), (130, 768)],
)
def test_one_row_gives_the_two_ops_bits(n, k, dtype):
    # The deployed MLA query projection (1024 by 4096) and another; the
    # widest row a norm takes in one threadgroup; rows whose last run of
    # 128 is partial or whose last thread holds part of four; a K under
    # the 8 steps the simdgroups split.
    w = _weight(n, k)
    nw = _nw(n, dtype)
    for seed in range(3):
        x = _x((1, 1, k), dtype, seed)
        for eps in (1e-6, 1e-5):
            got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, eps)
            assert _same(got, _ops(x, w, nw, eps)), (seed, eps)
    names = [
        p
        for p, _ in _kernels(
            lambda: kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
        )
    ]
    assert len(names) == 1 and KERNEL in names[0], names


@gpu_only
def test_the_norm_sums_the_row_as_mlx_does():
    # A summation order off rms_single_row's moves the inverse by an ulp of
    # float32, which flips a 16-bit rounding of a 1024-wide row on a few
    # seeds in a hundred: 96 seeds of float16 see it.
    w = _weight(1024, 4096)
    nw = _nw(1024, mx.float16)
    for seed in range(96):
        x = _x((1, 4096), mx.float16, seed)
        got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
        assert _same(got, _ops(x, w, nw, 1e-6)), seed


@gpu_only
def test_the_counter_starts_clear_on_every_call():
    # Calls in one graph and across graphs, each with its own counter: a
    # count left from a call before would end a later call before its last
    # threadgroup published.
    w = _weight(1024, 4096)
    nw = _nw(1024, mx.bfloat16)
    xs = [_x((1, 4096), mx.bfloat16, s) for s in range(6)]
    for _ in range(3):
        got = [
            kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6) for x in xs
        ]
        want = [_ops(x, w, nw, 1e-6) for x in xs]
        mx.eval(got, want)
        for g, r in zip(got, want, strict=True):
            assert _same(g, r)


@gpu_only
@pytest.mark.parametrize(
    "lever,value",
    [("KQ_QMV_SPLITK", "0"), ("KQ_QMV_FINE", "1"), ("KQ_QMM_ROUTE", "qmv")],
)
def test_a_route_lever_keeps_the_two_ops_bits(monkeypatch, lever, value):
    # A lever that moves one row off the split-K mat-vec: quantized_matmul's
    # own route runs, and the kernel norms its output in one threadgroup.
    w = _weight(1024, 4096)
    nw = _nw(1024, mx.bfloat16)
    monkeypatch.setenv(lever, value)
    for seed in range(8):
        x = _x((1, 4096), mx.bfloat16, seed)
        got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
        assert _same(got, _ops(x, w, nw, 1e-6)), seed
    runs = _kernels(
        lambda: kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
    )
    seen = [p for p, _ in runs]
    assert len(seen) == 2 and KERNEL in seen[1] and KERNEL not in seen[0], seen
    assert "1x1x1" in runs[1][1], runs[1]


@gpu_only
def test_the_off_lever_and_other_calls_build_the_two_ops(monkeypatch):
    # KQ_QMV_NORM=0, two rows, a float32 x, another codec, a norm weight in
    # another dtype, a row wider than one threadgroup norms, an odd N.
    cases = [
        (_weight(1024, 4096), _x((1, 2, 4096), mx.bfloat16), "q8_0", mx.bfloat16),
        (_weight(1024, 4096), _x((1, 4096), mx.float32), "q8_0", mx.bfloat16),
        (_weight(1024, 4096, "q4_k"), _x((1, 4096), mx.bfloat16), "q4_k", mx.bfloat16),
        (_weight(1024, 4096), _x((1, 4096), mx.bfloat16), "q8_0", mx.float32),
        (_weight(4352, 1024), _x((1, 1024), mx.bfloat16), "q8_0", mx.bfloat16),
        (_weight(1022, 1024)[:1021], _x((1, 1024), mx.bfloat16), "q8_0", mx.bfloat16),
    ]
    for w, x, codec, ndt in cases:
        nw = _nw(w.shape[0], ndt)
        fn = functools.partial(
            kq.quantized_matmul_rms_norm, x, w, NO_SCALES, codec, nw, 1e-6
        )
        assert _same(fn(), _ops(x, w, nw, 1e-6, codec))
        assert not any(KERNEL in p for p, _ in _kernels(fn))
    w, x = _weight(1024, 4096), _x((1, 4096), mx.bfloat16)
    nw = _nw(1024, mx.bfloat16)
    monkeypatch.setenv("KQ_QMV_NORM", "0")
    fn = lambda: kq.quantized_matmul_rms_norm(  # noqa: E731
        x, w, NO_SCALES, "q8_0", nw, 1e-6
    )
    assert _same(fn(), _ops(x, w, nw, 1e-6))
    assert not any(KERNEL in p for p, _ in _kernels(fn))


def test_the_cpu_builds_the_two_ops():
    w = _weight(256, 512)
    nw = _nw(256, mx.bfloat16)
    x = _x((1, 512), mx.bfloat16)
    with mx.stream(mx.cpu):
        got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
        want = _ops(x, w, nw, 1e-6)
        assert _same(got, want)


def test_bad_arguments_raise():
    w = _weight(256, 512)
    x = _x((1, 512), mx.bfloat16)
    with pytest.raises(ValueError, match="norm_weight"):
        kq.quantized_matmul_rms_norm(
            x, w, NO_SCALES, "q8_0", _nw(255, mx.bfloat16), 1e-6
        )
    with pytest.raises(ValueError, match="kquant_type"):
        kq.quantized_matmul_rms_norm(
            x, w, NO_SCALES, "q9_9", _nw(256, mx.bfloat16), 1e-6
        )
