"""moe_router_matmul_topk: the router on logits the op computes itself.

The op runs the skinny_matmul kernels and then the router kernel, so its
outputs are those of moe_router_topk(skinny_matmul(x, weight)) bit for bit.
Against a float32 matmul the logits differ in their last bits (another
dot order): scores are compared to a float32 tolerance, and indices exactly
on rows whose top logits sit further apart than that rounding.

Metal-only kernels (eval_cpu throws): skipped under KQUANT_FORCE_CPU.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="the router kernels are Metal-only; no CPU path.",
)

DTYPES = [mx.bfloat16, mx.float16, mx.float32]


def _mk(seed, T, D, E, shared, dtype):
    rng = np.random.default_rng(seed)
    x = mx.array((rng.standard_normal((T, D)) * 0.5).astype(np.float32)).astype(dtype)
    w = mx.array((rng.standard_normal((E + shared, D)) * 0.05).astype(np.float32))
    mx.eval(x, w)
    return rng, x, w


def _same(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and np.array_equal(np.array(a), np.array(b))
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("T", [1, 2, 5, 16])
def test_router_matmul_topk_is_the_two_ops(T, dtype):
    """Shared gate, 256 experts, top 8 of a 2048-wide row."""
    _, x, w = _mk(T, T, 2048, 256, 1, dtype)
    inds, sc = kq.moe_router_matmul_topk(x, w, 8, True)
    want_i, want_s = kq.moe_router_topk(kq.skinny_matmul(x, w), 8, True)
    assert inds.shape == (T, 8) and sc.shape == (T, 9)
    assert _same(inds, want_i) and _same(sc, want_s)


@pytest.mark.parametrize("T", [1, 5])
def test_router_matmul_topk_column_kernel(T):
    """A D that is a multiple of 4 and not of 8 runs the column kernel."""
    _, x, w = _mk(7, T, 1028, 64, 1, mx.bfloat16)
    inds, sc = kq.moe_router_matmul_topk(x, w, 4, True)
    want_i, want_s = kq.moe_router_topk(kq.skinny_matmul(x, w), 4, True)
    assert _same(inds, want_i) and _same(sc, want_s)


def test_router_matmul_topk_widest():
    """1024 experts, top 16, 16 rows: the caps of the op."""
    _, x, w = _mk(9, 16, 512, 1024, 1, mx.bfloat16)
    inds, sc = kq.moe_router_matmul_topk(x, w, 16, True)
    want_i, want_s = kq.moe_router_topk(kq.skinny_matmul(x, w), 16, True)
    assert inds.shape == (16, 16) and sc.shape == (16, 17)
    assert _same(inds, want_i) and _same(sc, want_s)


ARMS = {
    "softmax, no norm": dict(norm_topk_prob=False),
    "shared gate, per expert scale, bias": dict(pes=True, bias=True),
    "per expert scale": dict(shared_gate=False, pes=True),
    "sqrtsoftplus, bias, scale": dict(
        shared_gate=False, bias=True, scoring="sqrtsoftplus", scale=1.5
    ),
    "sigmoid, bias, scale": dict(
        norm_topk_prob=False, shared_gate=False, bias=True, scoring="sigmoid", scale=2.5
    ),
}


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("T", [1, 7])
def test_router_matmul_topk_options(T, arm):
    kw = dict(ARMS[arm])
    shared = 1 if kw.get("shared_gate", True) else 0
    E, D = 128, 1024
    rng, x, w = _mk(11, T, D, E, shared, mx.bfloat16)
    if kw.pop("pes", False):
        kw["per_expert_scale"] = mx.array(rng.uniform(0.5, 1.5, E).astype(np.float32))
    if kw.pop("bias", False):
        kw["bias"] = mx.array((rng.standard_normal(E) * 0.1).astype(np.float32))
    norm = kw.pop("norm_topk_prob", True)
    inds, sc = kq.moe_router_matmul_topk(x, w, 6, norm, **kw)
    want_i, want_s = kq.moe_router_topk(kq.skinny_matmul(x, w), 6, norm, **kw)
    assert _same(inds, want_i) and _same(sc, want_s)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("T", [1, 16])
def test_router_matmul_topk_vs_float32_matmul(T, dtype):
    E, D, R = 256, 2048, 8
    _, x, w = _mk(100 + T, T, D, E, 1, dtype)
    inds, sc = kq.moe_router_matmul_topk(x, w, R, True)
    # The CPU float32 matmul is the fixed reference.
    with mx.stream(mx.cpu):
        logits = x.astype(mx.float32) @ w.T
        mx.eval(logits)
    lg = np.array(logits).astype(np.float64)
    got_i, got_s = np.array(inds), np.array(sc)
    order = np.argsort(-lg[:, :E], axis=-1, kind="stable")
    clear = 0
    for t in range(T):
        top = lg[t, order[t, : R + 1]]
        # Ranks 1 to 9 further apart than the logits' rounding (a few
        # float32 ulp of values near 1): the picks and their order are
        # then the reference's.
        if np.min(top[:-1] - top[1:]) > 1e-4:
            clear += 1
            assert got_i[t].tolist() == order[t, :R].tolist(), t
        else:
            assert set(got_i[t]) <= set(order[t, : R + 2]), t
        p = np.exp(lg[t, got_i[t]] - lg[t, got_i[t]].max())
        np.testing.assert_allclose(got_s[t, :R], p / p.sum(), rtol=2e-4, atol=1e-6)
        gate = 1.0 / (1.0 + np.exp(-lg[t, E]))
        np.testing.assert_allclose(got_s[t, R], gate, rtol=2e-4, atol=1e-6)
    assert clear >= (T + 1) // 2


@pytest.mark.parametrize("T", [1, 8, 16])
def test_router_matmul_topk_dispatch_count(T, monkeypatch):
    """Single-dispatch MMA fusion when KQ_SKINNY_MMA is active and K % 8 == 0;
    two dispatches when KQ_SKINNY_MMA=0 or K % 8 != 0."""
    _, x, w = _mk(41, T, 2048, 256, 1, mx.bfloat16)
    monkeypatch.setenv("KQ_SKINNY_MMA", "1")
    mx.eval(kq.moe_router_matmul_topk(x, w, 8, True))
    out = kq.moe_router_matmul_topk(x, w, 8, True)
    mx.synchronize()
    kq.encoder_trace_begin()
    mx.async_eval(out)
    lines = kq.encoder_trace_end()
    mx.eval(out)
    kinds = [line.split()[0] for line in lines]
    assert kinds.count("groups") + kinds.count("threads") == 1, lines

    monkeypatch.setenv("KQ_SKINNY_MMA", "0")
    mx.eval(kq.moe_router_matmul_topk(x, w, 8, True))
    out2 = kq.moe_router_matmul_topk(x, w, 8, True)
    mx.synchronize()
    kq.encoder_trace_begin()
    mx.async_eval(out2)
    lines2 = kq.encoder_trace_end()
    mx.eval(out2)
    kinds2 = [line.split()[0] for line in lines2]
    assert kinds2.count("groups") + kinds2.count("threads") == 2, lines2

    monkeypatch.setenv("KQ_SKINNY_MMA", "1")
    _, x_col, w_col = _mk(43, T, 1028, 64, 1, mx.bfloat16)
    mx.eval(kq.moe_router_matmul_topk(x_col, w_col, 4, True))
    out3 = kq.moe_router_matmul_topk(x_col, w_col, 4, True)
    mx.synchronize()
    kq.encoder_trace_begin()
    mx.async_eval(out3)
    lines3 = kq.encoder_trace_end()
    mx.eval(out3)
    kinds3 = [line.split()[0] for line in lines3]
    assert kinds3.count("groups") + kinds3.count("threads") == 2, lines3


@pytest.mark.parametrize("T", [1, 5, 16])
def test_router_matmul_topk_direct_replay(T, monkeypatch):
    """Single-dispatch MMA router resets its arrival counter for direct Metal
    graph replay and matches eager bit for bit across repeated calls."""
    if not hasattr(kq, "fuse_graph"):
        pytest.skip("fuse_graph required")
    monkeypatch.setenv("KQ_SKINNY_MMA", "1")
    _, x, w = _mk(71 + T, T, 2048, 384, 0, mx.bfloat16)
    bias = mx.random.normal((384,), key=mx.random.key(9)) * 0.1
    mx.eval(bias)
    kq.env_cache(True)
    tape = None
    try:
        outs = kq.moe_router_matmul_topk(
            x, w, 6, True, shared_gate=False, bias=bias, scoring="sigmoid", scale=2.5
        )
        tape = kq.fuse_graph([x], list(outs), direct=True, level=1)
        for i in range(6):
            xi = (mx.random.normal((T, 2048), key=mx.random.key(80 + i)) * 0.5).astype(
                mx.bfloat16
            )
            mx.eval(xi)
            got = kq.fused_call(tape, [xi])
            ref = kq.moe_router_matmul_topk(
                xi,
                w,
                6,
                True,
                shared_gate=False,
                bias=bias,
                scoring="sigmoid",
                scale=2.5,
            )
            mx.eval(*got, *ref)
            assert _same(got[0], ref[0]) and _same(got[1], ref[1]), i
        info = kq.fused_direct_info(tape)
        assert info.get("state") == "replay", info
    finally:
        if tape is not None:
            kq.fuse_release(tape)
        kq.env_cache(False)


def test_router_matmul_topk_operand_views():
    """x and the weight as views: strided rows, a start off a 16-byte
    boundary, a column-major weight, with and without memory at the call."""
    T, D, E = 3, 512, 64
    _, x, w = _mk(21, T, D, E, 1, mx.bfloat16)
    want = kq.moe_router_matmul_topk(x, w, 4, True)
    mx.eval(want)
    wide = mx.concatenate([mx.zeros((T, 1), x.dtype), x, mx.zeros((T, 3), x.dtype)], 1)
    tall = mx.concatenate([mx.zeros((1, D), w.dtype), w], 0)
    flat = mx.concatenate([mx.zeros((1,), w.dtype), w.reshape(-1)], 0)
    w_t = mx.contiguous(w.T)
    mx.eval(wide, tall, flat, w_t)
    cases = [
        (wide[:, 1 : D + 1], w),
        ((wide + 0)[:, 1 : D + 1], w),
        (x, tall[1:]),
        (x, w_t.T),
        (x, flat[1:].reshape(E + 1, D)),
    ]
    for i, (xv, wv) in enumerate(cases):
        got = kq.moe_router_matmul_topk(xv, wv, 4, True)
        assert _same(got[0], want[0]) and _same(got[1], want[1]), i


def test_router_matmul_topk_bad_operands():
    _, x, w = _mk(31, 2, 256, 32, 1, mx.bfloat16)
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(mx.zeros((17, 256), mx.bfloat16), w, 4, True)
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(x, w.astype(mx.int32), 4, True)  # non-float weight
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(
            mx.zeros((33, 256), mx.bfloat16), w.astype(mx.bfloat16), 4, True
        )
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(x, w[:, :128], 4, True)  # D mismatch
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(x[:, :254], w[:, :254], 4, True)  # D % 4
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(x, w, 17, True)  # top_k > 16
    with pytest.raises(ValueError):  # E > 1024
        kq.moe_router_matmul_topk(x, mx.zeros((1026, 256), mx.float32), 4, True)
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(x.astype(mx.int32), w, 4, True)


def test_router_matmul_topk_shapeless_compile_keeps_the_row_cap():
    """A shapeless compiled graph called with more than 16 rows raises as
    the call itself does."""
    _, x, w = _mk(51, 20, 256, 32, 1, mx.bfloat16)

    def route(x, w):
        return kq.moe_router_matmul_topk(x, w, 4, True)

    f = mx.compile(route, shapeless=True)
    got, want = f(x[:4], w), route(x[:4], w)
    mx.eval(got, want)
    assert _same(got[0], want[0]) and _same(got[1], want[1])
    with pytest.raises(ValueError):
        mx.eval(f(x, w))
