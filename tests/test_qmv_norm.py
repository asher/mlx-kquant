"""Quantized matmul with an RMSNorm epilogue (quantized_matmul_rms_norm).

1 to 8 rows of a float16 or bfloat16 x by a q8_0 weight run as one dispatch
with the bits of quantized_matmul then mx.fast.rms_norm, on a GPU where
quantized_matmul takes the split-K mat-vec (one row) or the row-class kernel
with no K split (2 to 8 rows). Over 2 to 8 rows on another route (the
split-K rows kernel among them) the op builds the two ops, as it does past
8 rows and off the GPU. On one row on another route, quantized_matmul's own
route runs and the norm kernel norms the row in place, so the bits stay the
two ops'.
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
# The levers that pick quantized_matmul's route over 2 to 8 rows.
ROUTE_LEVERS = (
    "KQ_QMV_SPLITK_ROWS",
    "KQ_DENSE_ROWS",
    "KQ_DENSE_ROWS_SPLIT",
    "KQ_DENSE_ROWS_NSG",
    "KQ_DENSE_ROWS_FORM",
    "KQ_QMM_ROUTE",
)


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
    [
        (1024, 3072),
        (1024, 4096),
        (1536, 7168),
        (4096, 2048),
        (1000, 512),
        (2, 256),
        (130, 768),
    ],
)
def test_one_row_gives_the_two_ops_bits(n, k, dtype):
    # An MLA query projection (1024 by 3072) and others; the widest row a
    # norm takes in one threadgroup; rows whose last run of 128 is partial
    # or whose last thread holds part of four; a K under the 8 steps the
    # simdgroups split.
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


def _calls(x, w, nw):
    """The fused call, quantized_matmul alone and the two ops, at eps 1e-6."""
    return (
        functools.partial(
            kq.quantized_matmul_rms_norm, x, w, NO_SCALES, "q8_0", nw, 1e-6
        ),
        functools.partial(kq.quantized_matmul, x, w, NO_SCALES, "q8_0", transpose=True),
        functools.partial(_ops, x, w, nw, 1e-6),
    )


def _rows_runs(fn_fused, fn_mm, fn_ops):
    """True where the fused call is one dispatch, the matmul's own kernel and
    grid with the epilogue; False where it runs the two ops' dispatches."""
    fused, mm = _kernels(fn_fused), _kernels(fn_mm)
    if len(fused) == 1:
        assert len(mm) == 1, (fused, mm)
        assert fused[0][0] == mm[0][0] + "_rms" and fused[0][1] == mm[0][1], (
            fused,
            mm,
        )
        return True
    assert fused == _kernels(fn_ops), fused
    return False


ALL_ROWS = "2,3,4,5,6,7,8"


@pytest.fixture
def route_levers(monkeypatch):
    # The epilogue at every row count it can take (KQ_QMV_NORM_M), so the
    # route terms are tested apart from the default row set.
    for k in ROUTE_LEVERS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KQ_QMV_NORM_M", ALL_ROWS)

    def set_(**kv):
        for k in ROUTE_LEVERS:
            monkeypatch.delenv(k, raising=False)
        for k, v in kv.items():
            monkeypatch.setenv(k, str(v))

    return set_


@gpu_only
@pytest.mark.parametrize(
    "rows,want",
    [(None, {4}), ("2,7", {2, 7}), ("none", set()), (ALL_ROWS, set(range(2, 9)))],
    ids=["default", "listed", "none", "all"],
)
def test_the_row_set_names_the_rows_the_epilogue_takes(monkeypatch, rows, want):
    # 4 rows by default; KQ_QMV_NORM_M lists others. The row-class kernel
    # forced (KQ_QMV_SPLITK_ROWS=0); every row count keeps the two ops' bits.
    if not kq.nax_available():
        pytest.skip("row-class kernel")
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "0")
    if rows is None:
        monkeypatch.delenv("KQ_QMV_NORM_M", raising=False)
    else:
        monkeypatch.setenv("KQ_QMV_NORM_M", rows)
    w = _weight(1024, 3072)
    nw = _nw(1024, mx.bfloat16)
    took = set()
    for m in range(2, 9):
        x = _x((1, m, 3072), mx.bfloat16, m)
        got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
        assert _same(got, _ops(x, w, nw, 1e-6)), m
        if _rows_runs(*_calls(x, w, nw)):
            took.add(m)
    assert took == want, took


# N, K: an MLA query projection (1024 by 3072) and an indexer key (128 by
# 3072), whose routes at 2 to 8 rows on an 80-core GPU are the split-K rows
# kernel (the two ops) and the row-class kernel (the epilogue); a 4096-wide
# row; N under one row tile of 32 and not a multiple of it; a K of 3 steps
# of 256.
ROW_SHAPES = [(1024, 3072), (128, 3072), (4096, 1024), (130, 768), (66, 768)]


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("n,k", ROW_SHAPES)
@pytest.mark.parametrize(
    "levers",
    [{}, {"KQ_QMV_SPLITK_ROWS": 1}, {"KQ_QMV_SPLITK_ROWS": 0}],
    ids=["default", "splitk_rows", "row_class"],
)
def test_rows_give_the_two_ops_bits(route_levers, levers, n, k, dtype):
    # Every row count from 2 to 8 on the default routes, then with the
    # split-K rows kernel forced on (the two ops at every row count) and
    # off, which moves rows to the row-class kernel on a NAX GPU.
    route_levers(**levers)
    w = _weight(n, k)
    nw = _nw(n, dtype)
    covered = 0
    for m in range(2, 9):
        for seed in range(2):
            x = _x((1, m, k), dtype, seed)
            got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
            assert _same(got, _ops(x, w, nw, 1e-6)), (m, seed)
        covered += _rows_runs(*_calls(x, w, nw))
    if levers.get("KQ_QMV_SPLITK_ROWS") == 1:
        assert covered == 0, covered
    elif levers.get("KQ_QMV_SPLITK_ROWS") == 0 and kq.nax_available():
        assert covered == 7, covered


@gpu_only
@pytest.mark.parametrize("m", [2, 4, 7])
def test_rows_sum_the_norm_as_mlx_does(route_levers, m):
    # The row-class kernel at 4 and 7 rows and the split-K rows kernel at 2
    # (the two ops) on an 80-core GPU, over 48 seeds of float16 each.
    w = _weight(1024, 3072)
    nw = _nw(1024, mx.float16)
    for seed in range(48):
        x = _x((m, 3072), mx.float16, seed)
        got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
        assert _same(got, _ops(x, w, nw, 1e-6)), seed


@gpu_only
@pytest.mark.parametrize(
    "levers",
    [
        {"KQ_DENSE_ROWS_SPLIT": 2, "KQ_QMV_SPLITK_ROWS": 0},
        {"KQ_DENSE_ROWS": 0},
        {"KQ_QMM_ROUTE": "qmv"},
        {"KQ_DENSE_ROWS_NSG": 1, "KQ_QMV_SPLITK_ROWS": 0},
        {"KQ_DENSE_ROWS_NSG": 32, "KQ_QMV_SPLITK_ROWS": 0},
    ],
    ids=["k_split", "dense_rows_off", "route_qmv", "nsg1", "nsg32"],
)
def test_a_rows_route_lever_keeps_the_two_ops_bits(route_levers, levers):
    # A K split, the row-class kernel off, a forced route: the two ops. One
    # simdgroup a threadgroup, whose rows store
    # without the threadgroup sum, and the most simdgroups the units allow:
    # the epilogue on a NAX GPU.
    route_levers(**levers)
    w = _weight(1024, 3072)
    nw = _nw(1024, mx.bfloat16)
    for m in (2, 4, 7):
        x = _x((1, m, 3072), mx.bfloat16, m)
        got = kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6)
        assert _same(got, _ops(x, w, nw, 1e-6)), m
        covered = _rows_runs(*_calls(x, w, nw))
        if "KQ_DENSE_ROWS_NSG" in levers:
            assert covered or not kq.nax_available(), (levers, m)
        else:
            assert not covered, (levers, m)


def _offset_view(w):
    """w's bytes in a view whose base is 2 mod 4 (one q8_0 block into a
    fresh buffer), which the verify_nax rows kernel does not fit."""
    flat = w.reshape(-1)
    buf = mx.concatenate([flat[:34], flat])
    mx.eval(buf)
    view = buf[34:].reshape(w.shape)
    mx.eval(view)
    return view


@gpu_only
@pytest.mark.parametrize("pick", ["form2", "offset_base"])
def test_a_gen_rows_pick_keeps_the_two_ops_bits(route_levers, pick):
    # The row-class call on the chunk decode form (_gen), which has no
    # epilogue: KQ_DENSE_ROWS_FORM=2, or a weight base 2 mod 4. The matmul
    # runs on its own route, then the norm.
    if not kq.nax_available():
        pytest.skip("row-class kernel")
    levers = {"KQ_QMV_SPLITK_ROWS": 0}
    if pick == "form2":
        levers["KQ_DENSE_ROWS_FORM"] = 2
    route_levers(**levers)
    w = _weight(1024, 3072)
    if pick == "offset_base":
        w = _offset_view(w)
    nw = _nw(1024, mx.bfloat16)
    for m in (2, 4, 7):
        x = _x((1, m, 3072), mx.bfloat16, m)
        fused, mm, ops = _calls(x, w, nw)
        assert _same(fused(), ops()), m
        mm_runs = _kernels(mm)
        assert len(mm_runs) == 1 and "_gen_rows_" in mm_runs[0][0], mm_runs
        assert not any(p.endswith("_rms") for p, _ in _kernels(fused)), m


@gpu_only
def test_the_rows_counter_starts_clear_on_every_call(route_levers):
    w = _weight(1024, 3072)
    nw = _nw(1024, mx.bfloat16)
    xs = [_x((m, 3072), mx.bfloat16, m) for m in (2, 3, 4, 7, 8, 4)]
    for _ in range(3):
        got = [
            kq.quantized_matmul_rms_norm(x, w, NO_SCALES, "q8_0", nw, 1e-6) for x in xs
        ]
        want = [_ops(x, w, nw, 1e-6) for x in xs]
        mx.eval(got, want)
        for g, r in zip(got, want, strict=True):
            assert _same(g, r)


@gpu_only
def test_the_off_lever_and_other_calls_build_the_two_ops(monkeypatch):
    # KQ_QMV_NORM=0, nine rows, a float32 x, another codec, a norm weight in
    # another dtype, a row wider than one threadgroup norms, an odd N.
    cases = [
        (_weight(1024, 4096), _x((1, 9, 4096), mx.bfloat16), "q8_0", mx.bfloat16),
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
