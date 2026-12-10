"""Two q8_0 projections of one x, the first normed (quantized_matmul_rms_norm_pair).

Where each weight alone takes the split-K mat-vec (one row) or the split-K
mat-vec over rows (2 to 8), one dispatch computes both with the bits of
quantized_matmul_rms_norm and quantized_matmul. KQ_QMV_NORM_PAIR=1 takes
the kernel whatever route each weight takes alone. Every other case builds
those two ops. KQ_QMV_NORM_PAIR_M names the rows of x it takes (one by
default); the tests take every count unless they set it.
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
KERNEL = "qmv_splitk_norm_pair"
ALL_ROWS = "1,2,3,4,5,6,7,8"


@pytest.fixture(autouse=True)
def _all_rows(monkeypatch):
    monkeypatch.setenv("KQ_QMV_NORM_PAIR_M", ALL_ROWS)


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


def _ops(x, w, nw, eps, w2, codec="q8_0"):
    return [
        kq.quantized_matmul_rms_norm(x, w, NO_SCALES, codec, nw, eps),
        kq.quantized_matmul(x, w2, NO_SCALES, codec, transpose=True),
    ]


def _pair(x, w, nw, eps, w2, codec="q8_0"):
    return kq.quantized_matmul_rms_norm_pair(
        x, w, NO_SCALES, codec, nw, eps, w2, NO_SCALES
    )


def _same(a, b):
    mx.eval(a, b)
    return all(
        p.shape == q.shape and p.dtype == q.dtype and mx.array_equal(p, q).item()
        for p, q in zip(a, b, strict=True)
    )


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


def _one_launch(fn):
    runs = _kernels(fn)
    assert len(runs) == 1 and KERNEL in runs[0][0], runs
    return runs[0]


SHAPES = [
    # The deployed MLA query and key-value projections (Hy4-flash), the
    # widest row the norm takes, rows whose last run of 128 is partial,
    # and a K under the 8 steps the simdgroups split.
    (1024, 576, 3072),
    (1536, 576, 7168),
    (4096, 512, 2048),
    (1000, 130, 512),
    (2, 2, 256),
]


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("na,nb,k", SHAPES)
def test_one_row_gives_the_two_ops_bits(na, nb, k, dtype):
    w, w2, nw = _weight(na, k), _weight(nb, k, seed=1), _nw(na, dtype)
    for seed in range(3):
        x = _x((1, 1, k), dtype, seed)
        for eps in (1e-6, 1e-5):
            assert _same(_pair(x, w, nw, eps, w2), _ops(x, w, nw, eps, w2)), (
                seed,
                eps,
            )
    _one_launch(lambda: _pair(x, w, nw, 1e-6, w2))


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("m", [2, 3, 4, 8])
@pytest.mark.parametrize("na,nb,k", SHAPES)
def test_rows_give_the_two_ops_bits_on_the_rows_route(monkeypatch, na, nb, k, m, dtype):
    # KQ_QMV_SPLITK_ROWS=1 puts each weight on the split-K mat-vec over rows
    # on any GPU, where the pair takes it without its own lever.
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "1")
    w, w2, nw = _weight(na, k), _weight(nb, k, seed=1), _nw(na, dtype)
    for seed in range(3):
        x = _x((1, m, k), dtype, seed)
        assert _same(_pair(x, w, nw, 1e-6, w2), _ops(x, w, nw, 1e-6, w2)), seed
    _one_launch(lambda: _pair(x, w, nw, 1e-6, w2))


@gpu_only
@pytest.mark.parametrize("m", [2, 4])
def test_the_norm_sums_each_row_as_mlx_does(monkeypatch, m):
    # A summation order off rms_single_row's moves the inverse by an ulp of
    # float32, which flips a 16-bit rounding on a few seeds in a hundred.
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "1")
    w, w2, nw = _weight(1024, 3072), _weight(576, 3072, seed=1), _nw(1024, mx.float16)
    for seed in range(96 // m):
        x = _x((m, 3072), mx.float16, seed)
        assert _same(_pair(x, w, nw, 1e-6, w2), _ops(x, w, nw, 1e-6, w2)), seed


@gpu_only
def test_the_counter_starts_clear_on_every_call(monkeypatch):
    # Calls in one graph and across graphs, at one row and at four, each
    # with its own counter.
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "1")
    w, w2, nw = _weight(1024, 3072), _weight(576, 3072, seed=1), _nw(1024, mx.bfloat16)
    xs = [_x((1 + 3 * (s % 2), 3072), mx.bfloat16, s) for s in range(6)]
    for _ in range(3):
        got = [_pair(x, w, nw, 1e-6, w2) for x in xs]
        want = [_ops(x, w, nw, 1e-6, w2) for x in xs]
        mx.eval(got, want)
        for g, r in zip(got, want, strict=True):
            assert _same(g, r)


@gpu_only
@pytest.mark.parametrize("m", [1, 3])
def test_the_force_lever_takes_the_kernel_on_any_route(monkeypatch, m):
    # KQ_QMV_NORM_PAIR=1 where the rows route is off: the kernel runs with
    # the bits each weight gets on the split-K routes.
    w, w2, nw = _weight(1024, 3072), _weight(576, 3072, seed=1), _nw(1024, mx.bfloat16)
    x = _x((m, 3072), mx.bfloat16)
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "1")
    want = _ops(x, w, nw, 1e-6, w2)
    mx.eval(want)
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "0")
    monkeypatch.setenv("KQ_QMV_NORM_PAIR", "1")
    assert _same(_pair(x, w, nw, 1e-6, w2), want)
    _one_launch(lambda: _pair(x, w, nw, 1e-6, w2))


@gpu_only
def test_by_default_the_kernel_takes_one_row(monkeypatch):
    # KQ_QMV_NORM_PAIR_M unset: the kernel at one row, the two ops at 2 to 4
    # rows on the split-K rows route, each with today's bits.
    monkeypatch.delenv("KQ_QMV_NORM_PAIR_M")
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "1")
    w, w2, nw = _weight(1024, 3072), _weight(576, 3072, seed=1), _nw(1024, mx.bfloat16)
    for m in (1, 2, 3, 4):
        x = _x((m, 3072), mx.bfloat16, m)
        fn = functools.partial(_pair, x, w, nw, 1e-6, w2)
        assert _same(fn(), _ops(x, w, nw, 1e-6, w2)), m
        took = any(KERNEL in p for p, _ in _kernels(fn))
        assert took == (m == 1), m


@gpu_only
def test_the_width_lever_takes_the_listed_rows(monkeypatch):
    # KQ_QMV_NORM_PAIR_M=2,4: the kernel at 2 and 4 rows, the two ops at 1
    # and 3, each with today's bits.
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "1")
    monkeypatch.setenv("KQ_QMV_NORM_PAIR_M", "2,4")
    w, w2, nw = _weight(1024, 3072), _weight(576, 3072, seed=1), _nw(1024, mx.bfloat16)
    for m in (1, 2, 3, 4):
        x = _x((m, 3072), mx.bfloat16, m)
        fn = functools.partial(_pair, x, w, nw, 1e-6, w2)
        assert _same(fn(), _ops(x, w, nw, 1e-6, w2)), m
        took = any(KERNEL in p for p, _ in _kernels(fn))
        assert took == (m in (2, 4)), m


@gpu_only
@pytest.mark.parametrize(
    "env,m",
    [
        ({"KQ_QMV_NORM_PAIR": "0"}, 1),
        ({"KQ_QMV_NORM": "0"}, 1),
        ({"KQ_QMV_SPLITK": "0"}, 1),
        ({"KQ_QMM_ROUTE": "qmv"}, 1),
        ({"KQ_QMV_SPLITK_ROWS": "0"}, 2),
        ({"KQ_QMV_NORM_PAIR": "0", "KQ_QMV_SPLITK_ROWS": "1"}, 2),
        ({"KQ_QMV_NORM_PAIR_M": "2,4"}, 1),
        ({"KQ_QMV_NORM_PAIR_M": "1,4", "KQ_QMV_SPLITK_ROWS": "1"}, 2),
        ({"KQ_QMV_NORM_PAIR_M": "none", "KQ_QMV_NORM_PAIR": "1"}, 3),
    ],
)
def test_off_levers_and_other_routes_keep_the_two_ops(monkeypatch, env, m):
    # The off levers, and a lever that moves a weight off the split-K
    # routes: each op's own route runs, with its bits.
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    w, w2, nw = _weight(1024, 3072), _weight(576, 3072, seed=1), _nw(1024, mx.bfloat16)
    x = _x((m, 3072), mx.bfloat16)
    fn = functools.partial(_pair, x, w, nw, 1e-6, w2)
    assert _same(fn(), _ops(x, w, nw, 1e-6, w2))
    assert not any(KERNEL in p for p, _ in _kernels(fn))


@gpu_only
@pytest.mark.parametrize("pick", ["form2", "offset_base"])
def test_a_gen_rows_pick_keeps_the_plain_ops_bits(monkeypatch, pick):
    # Off the split-K rows route the pair builds quantized_matmul_rms_norm,
    # whose row-class call can land on the chunk decode form (_gen), which
    # has no epilogue: KQ_DENSE_ROWS_FORM=2, or a weight base 2 mod 4. The
    # bits are quantized_matmul then mx.fast.rms_norm.
    if not kq.nax_available():
        pytest.skip("row-class kernel")
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "0")
    w, w2, nw = _weight(1024, 3072), _weight(576, 3072, seed=1), _nw(1024, mx.bfloat16)
    if pick == "form2":
        monkeypatch.setenv("KQ_DENSE_ROWS_FORM", "2")
    else:
        flat = w.reshape(-1)
        buf = mx.concatenate([flat[:34], flat])
        mx.eval(buf)
        w = buf[34:].reshape(w.shape)
        mx.eval(w)
    for m in (2, 4, 7):
        x = _x((m, 3072), mx.bfloat16, m)
        want = [
            mx.fast.rms_norm(
                kq.quantized_matmul(x, w, NO_SCALES, "q8_0", transpose=True), nw, 1e-6
            ),
            kq.quantized_matmul(x, w2, NO_SCALES, "q8_0", transpose=True),
        ]
        assert _same(_pair(x, w, nw, 1e-6, w2), want), m
        mm = _kernels(
            functools.partial(
                kq.quantized_matmul, x, w, NO_SCALES, "q8_0", transpose=True
            )
        )
        assert len(mm) == 1 and "_gen_rows_" in mm[0][0], mm


@gpu_only
def test_other_calls_build_the_two_ops():
    # Nine rows, a float32 x, another codec, a norm weight in another
    # dtype, a row wider than one threadgroup norms, an odd N, an odd N2.
    k = 1024
    cases = [
        (
            _weight(1024, k),
            _weight(576, k, seed=1),
            _x((9, k), mx.bfloat16),
            "q8_0",
            mx.bfloat16,
        ),
        (
            _weight(1024, k),
            _weight(576, k, seed=1),
            _x((1, k), mx.float32),
            "q8_0",
            mx.bfloat16,
        ),
        (
            _weight(1024, k, "q4_k"),
            _weight(576, k, "q4_k", seed=1),
            _x((1, k), mx.bfloat16),
            "q4_k",
            mx.bfloat16,
        ),
        (
            _weight(1024, k),
            _weight(576, k, seed=1),
            _x((1, k), mx.bfloat16),
            "q8_0",
            mx.float32,
        ),
        (
            _weight(4352, k),
            _weight(576, k, seed=1),
            _x((1, k), mx.bfloat16),
            "q8_0",
            mx.bfloat16,
        ),
        (
            _weight(1022, k)[:1021],
            _weight(576, k, seed=1),
            _x((1, k), mx.bfloat16),
            "q8_0",
            mx.bfloat16,
        ),
        (
            _weight(1024, k),
            _weight(578, k, seed=1)[:577],
            _x((1, k), mx.bfloat16),
            "q8_0",
            mx.bfloat16,
        ),
    ]
    for w, w2, x, codec, ndt in cases:
        nw = _nw(w.shape[0], ndt)
        fn = functools.partial(_pair, x, w, nw, 1e-6, w2, codec)
        assert _same(fn(), _ops(x, w, nw, 1e-6, w2, codec))
        assert not any(KERNEL in p for p, _ in _kernels(fn))


@gpu_only
def test_grad_runs_on_the_two_ops(monkeypatch):
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "1")
    w, w2 = _weight(1024, 3072), _weight(576, 3072, seed=1)
    nw = _nw(1024, mx.float32).astype(mx.bfloat16)
    x = _x((2, 3072), mx.bfloat16)

    def loss(fn, x, nw):
        a, b = fn(x, w, nw, 1e-6, w2)
        return (a.astype(mx.float32) ** 2).sum() + b.astype(mx.float32).sum()

    got = mx.grad(functools.partial(loss, _pair), argnums=(0, 1))(x, nw)
    want = mx.grad(functools.partial(loss, _ops), argnums=(0, 1))(x, nw)
    assert _same(list(got), list(want))


def test_the_cpu_builds_the_two_ops():
    w, w2, nw = _weight(256, 512), _weight(128, 512, seed=1), _nw(256, mx.bfloat16)
    x = _x((1, 512), mx.bfloat16)
    with mx.stream(mx.cpu):
        assert _same(_pair(x, w, nw, 1e-6, w2), _ops(x, w, nw, 1e-6, w2))


def test_bad_arguments_raise():
    w, w2 = _weight(256, 512), _weight(128, 512, seed=1)
    x = _x((1, 512), mx.bfloat16)
    with pytest.raises(ValueError, match="norm_weight"):
        _pair(x, w, _nw(255, mx.bfloat16), 1e-6, w2)
    with pytest.raises(ValueError, match="kquant_type"):
        _pair(x, w, _nw(256, mx.bfloat16), 1e-6, w2, "q9_9")
    with pytest.raises(ValueError, match="uint8"):
        _pair(x, w, _nw(256, mx.bfloat16), 1e-6, w2.astype(mx.float32))
