"""Fused hyper-connection glue ops vs float64 numpy references.

The kernels accumulate in f32 and round once at each write, so references
are computed in f64 and compared with an f32-reduction tolerance. The
fused front_expand_reduce is specified bit-identical to hc_expand followed
by hc_front_reduce and is checked exactly against that composition.

Metal-only kernels (eval_cpu throws): skipped under KQUANT_FORCE_CPU.

Usage: test_hc_glue.py
"""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

HC = 4
MIX = 24
ITERS = 20
HC_EPS = 1e-6
NORM_EPS = 1e-6

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="hc glue ops are Metal-only kernels; no CPU path.",
)


def _mk(seed, D=2048, dtype=mx.bfloat16):
    mx.random.seed(seed)
    x = (mx.random.normal((1, 1, HC, D)) * 0.05).astype(dtype)
    fn = (mx.random.normal((MIX, HC * D)) * 0.02).astype(mx.float32)
    scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)
    base = (mx.random.normal((MIX,)) * 0.1).astype(mx.float32)
    w = (mx.random.normal((D,)) * 0.1 + 1.0).astype(dtype)
    mx.eval(x, fn, scale, base, w)
    return x, fn, scale, base, w


def _np64(a):
    return np.array(a.astype(mx.float32)).astype(np.float64)


def _sinkhorn_ref(mix, ssq, scale, base, D):
    factor = 1.0 / np.sqrt(ssq / (HC * D) + NORM_EPS)
    pre = 1.0 / (1.0 + np.exp(-(mix[:HC] * scale[0] * factor + base[:HC])))
    pre = pre + HC_EPS
    post = 2.0 / (
        1.0 + np.exp(-(mix[HC : 2 * HC] * scale[1] * factor + base[HC : 2 * HC]))
    )
    v = (mix[2 * HC :] * scale[2] * factor + base[2 * HC :]).reshape(HC, HC)
    e = np.exp(v - v.max(axis=1, keepdims=True))
    r = e / (e.sum(axis=1, keepdims=True) + HC_EPS) + HC_EPS
    r = r / (r.sum(axis=0, keepdims=True) + HC_EPS)
    for _ in range(1, ITERS):
        r = r / (r.sum(axis=1, keepdims=True) + HC_EPS)
        r = r / (r.sum(axis=0, keepdims=True) + HC_EPS)
    return pre, post, r


@pytest.mark.parametrize("D", [2048, 4096])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_front_reduce_and_collapse(D, dtype):
    x, fn, scale, base, w = _mk(7, D, dtype)
    mr, ssq = kq.hc_front_reduce(x, fn)
    col, post, comb = kq.hc_sinkhorn_collapse(
        x, mr, ssq, scale, base, w, iters=ITERS, hc_eps=HC_EPS, norm_eps=NORM_EPS
    )
    mx.eval(mr, ssq, col, post, comb)

    xf = _np64(x).reshape(HC * D)
    fnf = _np64(fn)
    mr_ref = fnf @ xf
    ssq_ref = float(xf @ xf)
    assert np.abs(np.array(mr).ravel() - mr_ref).max() < 1e-3
    assert abs(float(ssq.item()) - ssq_ref) / ssq_ref < 1e-5

    pre_ref, post_ref, comb_ref = _sinkhorn_ref(
        mr_ref, ssq_ref, _np64(scale), _np64(base), D
    )
    assert np.abs(np.array(post).ravel() - post_ref).max() < 1e-4
    assert np.abs(np.array(comb).reshape(HC, HC) - comb_ref).max() < 5e-4

    xs = _np64(x).reshape(HC, D)
    collapsed = pre_ref @ xs
    inv = 1.0 / np.sqrt((collapsed * collapsed).mean() + NORM_EPS)
    col_ref = collapsed * inv * _np64(w)
    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    denom = np.abs(col_ref).max() + 1e-6
    assert np.abs(_np64(col).ravel() - col_ref).max() / denom < tol


@pytest.mark.parametrize("D", [2048, 4096])
def test_expand(D):
    x, fn, scale, base, w = _mk(11, D)
    mr, ssq = kq.hc_front_reduce(x, fn)
    col, post, comb = kq.hc_sinkhorn_collapse(
        x, mr, ssq, scale, base, w, iters=ITERS, hc_eps=HC_EPS, norm_eps=NORM_EPS
    )
    out = kq.hc_expand(col, x, post, comb)
    mx.eval(out)

    xf = _np64(col).reshape(D)
    rf = _np64(x).reshape(HC, D)
    pf = np.array(post).ravel().astype(np.float64)
    cf = np.array(comb).reshape(HC, HC).astype(np.float64)
    ref = pf[:, None] * xf[None, :] + cf.T @ rf
    denom = np.abs(ref).max() + 1e-6
    assert np.abs(_np64(out).reshape(HC, D) - ref).max() / denom < 2e-2


@pytest.mark.parametrize("D", [2048, 4096])
def test_front_expand_reduce_matches_composition(D):
    # D a multiple of 1024 keeps the fused kernel's reduction order
    # identical to hc_front_reduce, which the bit-exact claim needs.
    x, fn, scale, base, w = _mk(13, D)
    mr, ssq = kq.hc_front_reduce(x, fn)
    col, post, comb = kq.hc_sinkhorn_collapse(
        x, mr, ssq, scale, base, w, iters=ITERS, hc_eps=HC_EPS, norm_eps=NORM_EPS
    )

    h_ref = kq.hc_expand(col, x, post, comb)
    mr_ref, ssq_ref = kq.hc_front_reduce(h_ref, fn)
    h, mr2, ssq2 = kq.hc_front_expand_reduce(col, x, post, comb, fn)
    mx.eval(h_ref, mr_ref, ssq_ref, h, mr2, ssq2)

    assert np.array_equal(
        np.array(h.astype(mx.float32)), np.array(h_ref.astype(mx.float32))
    )
    assert np.array_equal(np.array(mr2), np.array(mr_ref))
    assert np.array_equal(np.array(ssq2), np.array(ssq_ref))


@pytest.mark.parametrize("D", [1024, 2048, 4096, 8192, 1032])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("iters", [1, 2, ITERS])
@pytest.mark.parametrize("rep", range(3))
def test_front_expand_collapse_matches_split_pair(D, dtype, iters, rep):
    # The continuation runs the same two inline bodies the split pair
    # runs, so every output is bit identical, not merely close. Repeated
    # because the arrival protocol is a race between threadgroups and one
    # passing run is not evidence that it always converges.
    x, fn, scale, base, w = _mk(23 + rep, D, dtype)
    col = (mx.random.normal((1, 1, D)) * 0.05).astype(dtype)
    post = mx.random.uniform(0.5, 1.5, (1, 1, HC)).astype(mx.float32)
    comb = mx.random.uniform(0.1, 0.9, (1, 1, HC, HC)).astype(mx.float32)
    comb = comb / comb.sum(axis=-1, keepdims=True)
    mx.eval(col, post, comb)

    h_ref, mr, ssq = kq.hc_front_expand_reduce(col, x, post, comb, fn)
    c_ref, p_ref, cb_ref = kq.hc_sinkhorn_collapse(
        h_ref,
        mr,
        ssq,
        scale,
        base,
        w,
        iters=iters,
        hc_eps=HC_EPS,
        norm_eps=NORM_EPS,
    )
    h, c, p, cb = kq.hc_front_expand_collapse(
        col,
        x,
        post,
        comb,
        fn,
        scale,
        base,
        w,
        iters=iters,
        hc_eps=HC_EPS,
        norm_eps=NORM_EPS,
    )
    mx.eval(h_ref, c_ref, p_ref, cb_ref, h, c, p, cb)

    assert np.array_equal(_np64(h), _np64(h_ref))
    assert np.array_equal(_np64(c), _np64(c_ref))
    assert np.array_equal(np.array(p), np.array(p_ref))
    assert np.array_equal(np.array(cb), np.array(cb_ref))


@pytest.mark.parametrize("rows", [2, 3, 8])
@pytest.mark.parametrize("D", [1024, 4096])
def test_front_expand_collapse_multi_row(rows, D):
    # One arrival counter per row: a batch of rows collapses each row on
    # its own last-arriving threadgroup, bit identical to the split pair
    # on the same inputs. Launched repeatedly on the same inputs so an
    # arrival race would show as a run-to-run difference.
    mx.random.seed(41 + rows)
    dtype = mx.bfloat16
    x = (mx.random.normal((1, rows, HC, D)) * 0.05).astype(dtype)
    _, fn, scale, base, w = _mk(7, D, dtype)
    col = (mx.random.normal((1, rows, D)) * 0.05).astype(dtype)
    post = mx.random.uniform(0.5, 1.5, (1, rows, HC)).astype(mx.float32)
    comb = mx.random.uniform(0.1, 0.9, (1, rows, HC, HC)).astype(mx.float32)
    comb = comb / comb.sum(axis=-1, keepdims=True)
    mx.eval(x, col, post, comb)

    h_ref, mr, ssq = kq.hc_front_expand_reduce(col, x, post, comb, fn)
    c_ref, p_ref, cb_ref = kq.hc_sinkhorn_collapse(
        h_ref,
        mr,
        ssq,
        scale,
        base,
        w,
        iters=ITERS,
        hc_eps=HC_EPS,
        norm_eps=NORM_EPS,
    )
    mx.eval(h_ref, c_ref, p_ref, cb_ref)
    for _ in range(16):
        h, c, p, cb = kq.hc_front_expand_collapse(
            col,
            x,
            post,
            comb,
            fn,
            scale,
            base,
            w,
            iters=ITERS,
            hc_eps=HC_EPS,
            norm_eps=NORM_EPS,
        )
        mx.eval(h, c, p, cb)
        assert np.array_equal(_np64(h), _np64(h_ref))
        assert np.array_equal(_np64(c), _np64(c_ref))
        assert np.array_equal(np.array(p), np.array(p_ref))
        assert np.array_equal(np.array(cb), np.array(cb_ref))


# GLM-5.3's hyper-connection decode: hidden 4096, 20 sinkhorn iterations,
# norm eps 1e-5, and 92 cycles per token.
GLM_D, GLM_NORM_EPS, GLM_CYCLES = 4096, 1e-5, 92


def _glm_inputs(rows, dtype, seed):
    ks = mx.random.split(mx.random.key(seed), 8)
    x_sub = (mx.random.normal((1, rows, GLM_D), key=ks[0]) * 0.5).astype(dtype)
    resid = (mx.random.normal((1, rows, HC, GLM_D), key=ks[1]) * 2.0).astype(dtype)
    post = 2 * mx.sigmoid(mx.random.normal((1, rows, HC), key=ks[2]))
    c = mx.softmax(mx.random.normal((1, rows, HC, HC), key=ks[3]), axis=-1)
    comb = c / c.sum(axis=-2, keepdims=True)
    fn = mx.random.normal((MIX, HC * GLM_D), key=ks[4]) * 0.02
    scale = mx.array([0.3, 0.2, 0.25], dtype=mx.float32)
    base = mx.random.normal((MIX,), key=ks[5]) * 0.5
    w = (1.0 + 0.1 * mx.random.normal((GLM_D,), key=ks[6])).astype(dtype)
    mx.eval(x_sub, resid, post, comb, fn, scale, base, w)
    return x_sub, resid, post, comb, fn, scale, base, w


def _glm_fused(x_sub, resid, post, comb, fn, scale, base, w):
    return kq.hc_front_expand_collapse(
        x_sub,
        resid,
        post,
        comb,
        fn,
        scale,
        base,
        w,
        iters=ITERS,
        hc_eps=HC_EPS,
        norm_eps=GLM_NORM_EPS,
    )


def _glm_pair(x_sub, resid, post, comb, fn, scale, base, w):
    h, mixes, ssq = kq.hc_front_expand_reduce(x_sub, resid, post, comb, fn)
    x, p, cb = kq.hc_sinkhorn_collapse(
        h,
        mixes,
        ssq,
        scale,
        base,
        w,
        iters=ITERS,
        hc_eps=HC_EPS,
        norm_eps=GLM_NORM_EPS,
    )
    return h, x, p, cb


def _glm_chain(fun, args):
    # The cycles of one token in one evaluation, each fed by the last; the
    # collapsed output stands in for the sublayer's.
    x_sub, resid, post, comb, fn, scale, base, w = args
    outs = []
    for _ in range(GLM_CYCLES):
        h, x, p, cb = fun(x_sub, resid, post, comb, fn, scale, base, w)
        outs.append((h, x, p, cb))
        x_sub, resid, post, comb = x, h, p, cb
    mx.eval(outs)
    return outs


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_front_expand_collapse_glm53_chain(rows, dtype):
    # At GLM-5.3's decode shapes the fused cycle equals the split pair bit
    # for bit, every cycle of a token's chain.
    args = _glm_inputs(rows, dtype, 211 + rows)
    fused = _glm_chain(_glm_fused, args)
    pair = _glm_chain(_glm_pair, args)
    for i, (f, p) in enumerate(zip(fused, pair, strict=True)):
        for name, a, b in zip(("h", "x", "post", "comb"), f, p, strict=True):
            assert mx.array_equal(a, b).item(), (i, name)


_NT_CHILD = r"""
import mlx.core as mx
import mlx_kquant as kq
x = mx.zeros((1, 1, 4, 1024), dtype=mx.bfloat16)
fn = mx.zeros((24, 4096), dtype=mx.float32)
try:
    mx.eval(kq.hc_front_reduce(x, fn))
    print("no error")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
"""


@pytest.mark.parametrize("nt", ["32", "63"])
def test_family_width_floor(nt):
    # The collapse gives one simdgroup to the sinkhorn and the rest to the
    # columns, so a launch of one simdgroup would have no column workers.
    # Capped below two simdgroups, the family raises before any launch.
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env["KQ_HC_NT"] = nt
    r = subprocess.run(
        [sys.executable, "-c", _NT_CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    out = r.stdout.strip().splitlines()[-1]
    assert out.startswith("RuntimeError: [mlx_kquant.hc] kq_hc_front_reduce_"), out
    assert "below the 64 it needs" in out, out


def test_input_validation():
    x, fn, scale, base, w = _mk(17, 2048)
    with pytest.raises(ValueError):
        kq.hc_front_reduce(x[..., :2, :], fn)
    with pytest.raises(ValueError):
        kq.hc_front_reduce(x, fn[:, :100])
    with pytest.raises(ValueError):
        kq.hc_sinkhorn_collapse(
            x,
            mx.zeros((1, 1, MIX)),
            mx.zeros((1, 1, 1)),
            scale,
            base,
            w.astype(mx.float32),
            iters=ITERS,
            hc_eps=HC_EPS,
            norm_eps=NORM_EPS,
        )


@pytest.mark.parametrize("D", [128, 1024, 4096, 5120, 1032])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 5])
def test_lag_collapse_and_fused_matches_split_and_f64(D, dtype, rows):
    x, fn, scale, base, w = _mk(31, D, dtype)
    x = mx.broadcast_to(x, (1, rows, HC, D))
    col = (mx.random.normal((1, rows, D)) * 0.05).astype(dtype)
    pre_in = mx.random.uniform(0.1, 1.0, (1, rows, HC)).astype(mx.float32)
    post = mx.random.uniform(0.5, 1.5, (1, rows, HC)).astype(mx.float32)
    comb = mx.random.uniform(0.1, 0.9, (1, rows, HC, HC)).astype(mx.float32)
    comb = comb / comb.sum(axis=-1, keepdims=True)
    mx.eval(x, col, pre_in, post, comb)

    h_ref, mr, ssq = kq.hc_front_expand_reduce(col, x, post, comb, fn)
    c_ref, pre_ref, p_ref, cb_ref = kq.hc_sinkhorn_collapse_lag(
        h_ref,
        mr,
        ssq,
        scale,
        base,
        w,
        pre_in,
        iters=ITERS,
        hc_eps=HC_EPS,
        norm_eps=NORM_EPS,
    )
    h, c, pre, p, cb = kq.hc_front_expand_collapse_lag(
        col,
        x,
        post,
        comb,
        fn,
        scale,
        base,
        w,
        pre_in,
        iters=ITERS,
        hc_eps=HC_EPS,
        norm_eps=NORM_EPS,
    )
    mx.eval(h_ref, c_ref, pre_ref, p_ref, cb_ref, h, c, pre, p, cb)

    assert np.array_equal(_np64(h), _np64(h_ref))
    c_tol = 2e-2 if dtype == mx.bfloat16 else 3e-3
    c_denom = np.abs(_np64(c_ref)).max() + 1e-6
    assert np.abs(_np64(c) - _np64(c_ref)).max() / c_denom < c_tol
    assert np.abs(np.array(pre) - np.array(pre_ref)).max() < 1e-5
    assert np.abs(np.array(p) - np.array(p_ref)).max() < 1e-5
    assert np.abs(np.array(cb) - np.array(cb_ref)).max() < 5e-5

    for r in range(rows):
        hf = _np64(h)[0, r].reshape(HC, D)
        mr_f = _np64(fn) @ hf.reshape(HC * D)
        ssq_f = float(hf.reshape(HC * D) @ hf.reshape(HC * D))
        pre_f, post_f, comb_f = _sinkhorn_ref(mr_f, ssq_f, _np64(scale), _np64(base), D)
        assert np.abs(np.array(pre)[0, r] - pre_f).max() < 1e-4
        assert np.abs(np.array(p)[0, r] - post_f).max() < 1e-4
        assert np.abs(np.array(cb)[0, r] - comb_f).max() < 5e-4
        collapsed = _np64(pre_in)[0, r] @ hf
        inv = 1.0 / np.sqrt((collapsed * collapsed).mean() + NORM_EPS)
        col_ref = collapsed * inv * _np64(w)
        tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
        denom = np.abs(col_ref).max() + 1e-6
        assert np.abs(_np64(c)[0, r] - col_ref).max() / denom < tol


def test_front_expand_collapse_lag_direct_replay():
    if not hasattr(kq, "fuse_graph"):
        pytest.skip("fuse_graph required")
    D = 5120
    x, fn, scale, base, w = _mk(55, D, mx.bfloat16)
    col = (mx.random.normal((1, 1, D)) * 0.05).astype(mx.bfloat16)
    pre_in = mx.random.uniform(0.1, 1.0, (1, 1, HC)).astype(mx.float32)
    post = mx.random.uniform(0.5, 1.5, (1, 1, HC)).astype(mx.float32)
    comb = mx.random.uniform(0.1, 0.9, (1, 1, HC, HC)).astype(mx.float32)
    comb = comb / comb.sum(axis=-1, keepdims=True)
    mx.eval(col, pre_in, post, comb)

    kq.env_cache(True)
    tape = None
    try:
        outs = kq.hc_front_expand_collapse_lag(
            col,
            x,
            post,
            comb,
            fn,
            scale,
            base,
            w,
            pre_in,
            iters=ITERS,
            hc_eps=HC_EPS,
            norm_eps=NORM_EPS,
        )
        tape = kq.fuse_graph(
            [col, x, post, comb, pre_in], list(outs), direct=True, level=1
        )
        for i in range(6):
            ci = (mx.random.normal((1, 1, D), key=mx.random.key(60 + i)) * 0.05).astype(
                mx.bfloat16
            )
            mx.eval(ci)
            got = kq.fused_call(tape, [ci, x, post, comb, pre_in])
            ref = kq.hc_front_expand_collapse_lag(
                ci,
                x,
                post,
                comb,
                fn,
                scale,
                base,
                w,
                pre_in,
                iters=ITERS,
                hc_eps=HC_EPS,
                norm_eps=NORM_EPS,
            )
            mx.eval(*got, *ref)
            for a, b in zip(got, ref, strict=True):
                assert mx.array_equal(a, b).item(), i
        info = kq.fused_direct_info(tape)
        assert info.get("state") == "replay", info
    finally:
        if tape is not None:
            kq.fuse_release(tape)
        kq.env_cache(False)


def test_hc_lag_edge_cases():
    if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
        pytest.skip("Metal-only HC ops")
    D = 64
    scale = mx.ones((3,), dtype=mx.float32)
    base = mx.zeros((24,), dtype=mx.float32)
    w = mx.ones((D,), dtype=mx.bfloat16)
    fn = mx.zeros((24, 4 * D), dtype=mx.float32)

    # D == 0 must be rejected cleanly (no divide-by-zero).
    with pytest.raises(ValueError):
        kq.hc_sinkhorn_collapse_lag(
            mx.zeros((1, 1, 4, 0), dtype=mx.bfloat16),
            mx.zeros((1, 1, 24), dtype=mx.float32),
            mx.zeros((1, 1, 1), dtype=mx.float32),
            scale,
            base,
            mx.zeros((0,), dtype=mx.bfloat16),
            mx.zeros((1, 1, 4), dtype=mx.float32),
            iters=ITERS,
            hc_eps=HC_EPS,
            norm_eps=NORM_EPS,
        )

    # 0-D x_sub must be rejected cleanly.
    with pytest.raises(ValueError):
        kq.hc_front_expand_collapse_lag(
            mx.array(0.0, dtype=mx.bfloat16),
            mx.zeros((1, 1, 4, D), dtype=mx.bfloat16),
            mx.zeros((1, 1, 4), dtype=mx.float32),
            mx.zeros((1, 1, 4, 4), dtype=mx.float32),
            fn,
            scale,
            base,
            w,
            mx.zeros((1, 1, 4), dtype=mx.float32),
            iters=ITERS,
            hc_eps=HC_EPS,
            norm_eps=NORM_EPS,
        )

    # Zero-row tensors return matching empty outputs without launching empty grids.
    out_c = kq.hc_sinkhorn_collapse_lag(
        mx.zeros((1, 0, 4, D), dtype=mx.bfloat16),
        mx.zeros((1, 0, 24), dtype=mx.float32),
        mx.zeros((1, 0, 1), dtype=mx.float32),
        scale,
        base,
        w,
        mx.zeros((1, 0, 4), dtype=mx.float32),
        iters=ITERS,
        hc_eps=HC_EPS,
        norm_eps=NORM_EPS,
    )
    out_f = kq.hc_front_expand_collapse_lag(
        mx.zeros((1, 0, D), dtype=mx.bfloat16),
        mx.zeros((1, 0, 4, D), dtype=mx.bfloat16),
        mx.zeros((1, 0, 4), dtype=mx.float32),
        mx.zeros((1, 0, 4, 4), dtype=mx.float32),
        fn,
        scale,
        base,
        w,
        mx.zeros((1, 0, 4), dtype=mx.float32),
        iters=ITERS,
        hc_eps=HC_EPS,
        norm_eps=NORM_EPS,
    )
    mx.eval(*out_c, *out_f)
    assert out_c[0].shape == (1, 0, D)
    assert out_f[0].shape == (1, 0, 4, D)
    assert out_f[1].shape == (1, 0, D)
