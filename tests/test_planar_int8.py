"""Correctness, host-guard, and fallback tests for planar INT8 ops."""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq


def _make_weights(rng, shape, group_size, scale_dtype):
    """Symmetric int8 weights in [-127, 127] and scales."""
    w8_np = rng.integers(-127, 128, size=shape, dtype=np.int8)
    k = shape[-1]
    if group_size is None:
        s_shape = shape[:-1]
    else:
        assert k % group_size == 0
        s_shape = (*shape[:-1], k // group_size)
    s_np = rng.uniform(0.005, 0.05, size=s_shape).astype(np.float32)
    w8 = mx.array(w8_np)
    ws = mx.array(s_np).astype(scale_dtype)
    mx.eval(w8, ws)
    return w8, ws


def _ref_dequant(w8: mx.array, ws: mx.array) -> np.ndarray:
    w_f = np.array(w8, dtype=np.float32)
    s_f = np.array(ws.astype(mx.float32), dtype=np.float32)
    k = w_f.shape[-1]
    if s_f.ndim == w_f.ndim - 1:
        return w_f * s_f[..., None]
    g = s_f.shape[-1]
    gs = k // g
    return (w_f.reshape(*w_f.shape[:-1], g, gs) * s_f[..., None]).reshape(w_f.shape)


def _ref_act_glu(g: np.ndarray, u: np.ndarray, act: str) -> np.ndarray:
    if act == "gelu_tanh":
        t = np.tanh(0.7978845608028654 * (g + 0.044715 * (g**3)))
        return (0.5 * g * (1.0 + t)) * u
    return (g / (1.0 + np.exp(np.clip(-g, -80.0, 80.0)))) * u


def _rel_err(got: mx.array, ref: np.ndarray) -> float:
    g = np.array(got.astype(mx.float32), dtype=np.float32)
    return float(np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-6))


# ---------------------------------------------------------------------------
# 1. Dequantize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, 1), (7, 13), (33, 128), (4, 19, 256)])
@pytest.mark.parametrize("group_size", [None, 32, 128])
@pytest.mark.parametrize("scale_dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("out_dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_planar_int8_dequantize(shape, group_size, scale_dtype, out_dtype):
    if group_size is not None and shape[-1] % group_size != 0:
        pytest.skip("K not divisible by group_size")
    rng = np.random.default_rng(101)
    w8, ws = _make_weights(rng, shape, group_size, scale_dtype)
    got = kq.planar_int8_dequantize(w8, ws, dtype=out_dtype)
    mx.eval(got)
    assert got.dtype == out_dtype
    assert got.shape == shape
    ref = _ref_dequant(w8, ws)
    tol = (
        2e-2
        if out_dtype == mx.bfloat16
        else (2e-3 if out_dtype == mx.float16 else 1e-5)
    )
    assert _rel_err(got, ref) < tol


# ---------------------------------------------------------------------------
# 2. Dense Matmul (all routes: qmv, rows_nax, w8a16, w8a8, CPU, non-NAX)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 2, 7, 16, 17, 63, 65, 130])
@pytest.mark.parametrize("n,k", [(31, 32), (65, 128), (130, 256), (256, 384)])
@pytest.mark.parametrize("group_size", [None, 32, 128])
@pytest.mark.parametrize("scale_dtype", [mx.float32, mx.float16])
@pytest.mark.parametrize("act_dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_planar_int8_matmul_auto(m, n, k, group_size, scale_dtype, act_dtype):
    if group_size is not None and k % group_size != 0:
        pytest.skip("K not divisible by group_size")
    rng = np.random.default_rng(202 + m + n + k)
    w8, ws = _make_weights(rng, (n, k), group_size, scale_dtype)
    x = mx.array(rng.standard_normal((m, k)).astype(np.float32) * 0.5).astype(act_dtype)
    mx.eval(x)

    got = kq.planar_int8_matmul(x, w8, ws)
    mx.eval(got)
    assert got.shape == (m, n)
    assert got.dtype == act_dtype

    ref = np.array(x.astype(mx.float32)) @ _ref_dequant(w8, ws).T
    tol = 3e-2 if act_dtype == mx.bfloat16 else 2.5e-2
    assert _rel_err(got, ref) < tol


@pytest.mark.parametrize("mode", ["qmv", "w8a16", "w8a8"])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize(
    "m,n,k", [(1, 35, 128), (9, 67, 256), (70, 135, 256), (135, 1040, 256)]
)
def test_planar_int8_matmul_modes(mode, group_size, m, n, k):
    rng = np.random.default_rng(303)
    w8, ws = _make_weights(
        rng, (n, k), group_size, mx.float16 if group_size else mx.float32
    )
    x = mx.array(rng.standard_normal((m, k)).astype(np.float32) * 0.5).astype(
        mx.bfloat16
    )
    mx.eval(x)
    got = kq.planar_int8_matmul(x, w8, ws, mode=mode)
    mx.eval(got)
    ref = np.array(x.astype(mx.float32)) @ _ref_dequant(w8, ws).T
    tol = 3e-2 if mode == "w8a8" else 1.5e-2
    assert _rel_err(got, ref) < tol


def test_planar_int8_matmul_nd_and_1d():
    rng = np.random.default_rng(304)
    w8, ws = _make_weights(rng, (64, 128), None, mx.float32)
    x1 = mx.array(rng.standard_normal((128,)).astype(np.float32)).astype(mx.bfloat16)
    x3 = mx.array(rng.standard_normal((2, 5, 128)).astype(np.float32)).astype(
        mx.bfloat16
    )
    mx.eval(x1, x3)
    y1 = kq.planar_int8_matmul(x1, w8, ws)
    y3 = kq.planar_int8_matmul(x3, w8, ws)
    mx.eval(y1, y3)
    assert y1.shape == (64,)
    assert y3.shape == (2, 5, 64)
    w_ref = _ref_dequant(w8, ws)
    assert _rel_err(y1, np.array(x1.astype(mx.float32)) @ w_ref.T) < 1.5e-2
    assert _rel_err(y3, np.array(x3.astype(mx.float32)) @ w_ref.T) < 1.5e-2


# ---------------------------------------------------------------------------
# 3. Host guards (alignment offsets, strided views, OOB tail poison)
# ---------------------------------------------------------------------------


def test_planar_int8_host_guards_unaligned_and_strided():
    """Verify non-16B-aligned offsets and strided views produce exact results."""
    rng = np.random.default_rng(404)
    m, n, k = 19, 37, 128

    # Row-contiguous views starting at non-16B offsets inside a larger buffer.
    w_buf = mx.array(rng.integers(-127, 128, size=(n * k + 7,), dtype=np.int8))
    w8_off = w_buf[3 : 3 + n * k].reshape(n, k)
    x_buf = mx.array(rng.standard_normal((m * k + 5,)).astype(np.float32)).astype(
        mx.bfloat16
    )
    x_off = x_buf[1 : 1 + m * k].reshape(m, k)
    ws_buf = mx.array(rng.uniform(0.01, 0.05, size=(n * 2 + 1,)).astype(np.float32))
    ws_strided = ws_buf[::2][:n]

    # Strided non-contiguous w8 and x.
    w8_big = mx.array(rng.integers(-127, 128, size=(n * 2, k), dtype=np.int8))
    w8_strided = w8_big[::2]
    x_big = mx.array(rng.standard_normal((m * 2, k)).astype(np.float32)).astype(
        mx.bfloat16
    )
    x_strided = x_big[::2]
    mx.eval(w8_off, x_off, ws_strided, w8_strided, x_strided)

    for w_in, x_in, mode in [
        (w8_off, x_off, "qmv"),
        (w8_off, x_off, "w8a16"),
        (w8_off, x_off, "w8a8"),
        (w8_strided, x_strided, "auto"),
    ]:
        got = kq.planar_int8_matmul(x_in, w_in, ws_strided, mode=mode)
        mx.eval(got)
        ref = np.array(x_in.astype(mx.float32)) @ _ref_dequant(w_in, ws_strided).T
        assert _rel_err(got, ref) < 3e-2, f"failed guard case mode={mode}"

    # Dequantize with unaligned offset & strided scales.
    dq = kq.planar_int8_dequantize(w8_off, ws_strided, dtype=mx.float32)
    mx.eval(dq)
    assert _rel_err(dq, _ref_dequant(w8_off, ws_strided)) < 1e-5


def test_planar_int8_boundary_oob_poison():
    """Tail tiles immediately preceding poisoned 127 memory must not read OOB."""
    rng = np.random.default_rng(405)
    for m, n, k in [(1, 13, 128), (7, 31, 128), (19, 63, 128), (65, 129, 256)]:
        x_full = np.full((m + 64, k), 10.0, dtype=np.float32)
        x_full[:m] = rng.standard_normal((m, k)).astype(np.float32) * 0.5
        w_full = np.full((n + 128, k), 127, dtype=np.int8)
        w_full[:n] = rng.integers(-64, 65, size=(n, k), dtype=np.int8)
        ws_full = np.full((n + 128,), 100.0, dtype=np.float32)
        ws_full[:n] = rng.uniform(0.01, 0.03, size=(n,)).astype(np.float32)

        x = mx.array(x_full).astype(mx.bfloat16)[:m]
        w8 = mx.array(w_full)[:n]
        ws = mx.array(ws_full)[:n]
        mx.eval(x, w8, ws)

        ref = np.array(x.astype(mx.float32)) @ _ref_dequant(w8, ws).T
        for mode in ["w8a16", "w8a8", "auto"]:
            got = kq.planar_int8_matmul(x, w8, ws, mode=mode)
            mx.eval(got)
            assert _rel_err(got, ref) < 3e-2, f"OOB leak m={m} n={n} mode={mode}"


# ---------------------------------------------------------------------------
# 4. MoE GLU Gather + Down Mix (+ shared expert & 8-way dedupe stress)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t", [1, 2, 4, 8, 16, 18])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("with_shexp", [False, True])
def test_planar_int8_moe_glu_and_mix(t, group_size, act, with_shexp):
    rng = np.random.default_rng(505 + t)
    e, n_inter, k_hidden, top_k = 6, 37, 256, 3
    sdtype = mx.float16 if group_size else mx.float32

    wg, sg = _make_weights(rng, (e, n_inter, k_hidden), group_size, sdtype)
    wu, su = _make_weights(rng, (e, n_inter, k_hidden), group_size, sdtype)
    # Use a small number of experts (e=6) with t up to 18 so experts repeat
    # 1..8+ times, exercising every branch of 8-way dedupe.
    idx_np = rng.integers(0, e, size=(t, top_k), dtype=np.uint32)
    idx = mx.array(idx_np)
    x = mx.array(rng.standard_normal((t, k_hidden)).astype(np.float32) * 0.4).astype(
        mx.bfloat16
    )
    mx.eval(x, idx)

    if with_shexp:
        swg, ssg = _make_weights(rng, (n_inter, k_hidden), None, mx.float32)
        swu, ssu = _make_weights(rng, (n_inter, k_hidden), None, mx.float32)
        h = kq.planar_int8_moe_glu_gather(
            x,
            wg,
            sg,
            wu,
            su,
            idx,
            activation=act,
            sw_gate=swg,
            ss_gate=ssg,
            sw_up=swu,
            ss_up=ssu,
        )
    else:
        h = kq.planar_int8_moe_glu_gather(x, wg, sg, wu, su, idx, activation=act)
    mx.eval(h)

    wg_f = _ref_dequant(wg, sg)
    wu_f = _ref_dequant(wu, su)
    x_f = np.array(x.astype(mx.float32))
    h_ref = np.zeros((t, top_k + (1 if with_shexp else 0), n_inter), dtype=np.float32)
    for ti in range(t):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            h_ref[ti, si] = _ref_act_glu(
                x_f[ti] @ wg_f[ei].T, x_f[ti] @ wu_f[ei].T, act
            )
        if with_shexp:
            swg_f = _ref_dequant(swg, ssg)
            swu_f = _ref_dequant(swu, ssu)
            h_ref[ti, top_k] = _ref_act_glu(x_f[ti] @ swg_f.T, x_f[ti] @ swu_f.T, act)
    assert _rel_err(h, h_ref) < 2e-2

    # Now test gather_qmv_mix with K_down = 128 (multiple of 32) and N_out = 41.
    k_down, n_out = 128, 41
    wd, sd = _make_weights(rng, (e, n_out, k_down), group_size, sdtype)
    h_in = mx.array(
        rng.standard_normal((t, top_k + (1 if with_shexp else 0), k_down)).astype(
            np.float32
        )
        * 0.4
    ).astype(mx.bfloat16)
    scores_np = rng.uniform(0.1, 0.9, size=(t, top_k)).astype(np.float32)
    scores = mx.array(scores_np)
    mx.eval(h_in, scores)

    wd_f = _ref_dequant(wd, sd)
    h_in_f = np.array(h_in.astype(mx.float32))
    y_ref = np.zeros((t, n_out), dtype=np.float32)
    for ti in range(t):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            y_ref[ti] += scores_np[ti, si] * (h_in_f[ti, si] @ wd_f[ei].T)

    if with_shexp:
        swd, ssd = _make_weights(rng, (n_out, k_down), group_size, sdtype)
        swd_f = _ref_dequant(swd, ssd)
        for ti in range(t):
            y_ref[ti] += h_in_f[ti, top_k] @ swd_f.T
        y = kq.planar_int8_gather_qmv_mix(
            h_in, wd, sd, idx, scores, sw_down=swd, ss_down=ssd
        )
        mx.eval(y)
        assert _rel_err(y, y_ref) < 2e-2

        # Also test shexp_pre path.
        shexp_pre = mx.array(
            np.stack([h_in_f[ti, top_k] @ swd_f.T for ti in range(t)])
        ).astype(mx.bfloat16)
        mx.eval(shexp_pre)
        y_pre = kq.planar_int8_gather_qmv_mix(
            h_in[:, :top_k, :], wd, sd, idx, scores, shexp_pre=shexp_pre
        )
        mx.eval(y_pre)
        assert _rel_err(y_pre, y_ref) < 2e-2
    else:
        y = kq.planar_int8_gather_qmv_mix(h_in, wd, sd, idx, scores)
        mx.eval(y)
        assert _rel_err(y, y_ref) < 2e-2


# ---------------------------------------------------------------------------
# 5. Segmented MoE Prefill (tile_rows 32 & 64, x_rows, shared x8, W8A8/W8A16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_rows", [32, 64])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize("mode", ["auto", "w8a16", "w8a8"])
@pytest.mark.parametrize("use_x_rows", [False, True])
def test_planar_int8_gather_seg(tile_rows, group_size, mode, use_x_rows):
    rng = np.random.default_rng(606 + tile_rows)
    e, n_out, k_in = 8, 135, 256
    t_tokens, top_k = 45, 3
    rows = t_tokens * top_k
    sdtype = mx.float16 if group_size else mx.float32

    w8, ws = _make_weights(rng, (e, n_out, k_in), group_size, sdtype)
    expert_ids = rng.integers(0, e, size=(rows,), dtype=np.uint32)
    order = np.argsort(expert_ids, kind="stable")
    sorted_e = mx.array(expert_ids[order].astype(np.uint32))
    tmap, counts = kq.expert_tile_map(sorted_e, e, tile_rows=tile_rows)
    mx.eval(tmap, counts)

    x_unique = mx.array(
        rng.standard_normal((t_tokens, k_in)).astype(np.float32) * 0.4
    ).astype(mx.bfloat16)
    x_rows_np = (order // top_k).astype(np.uint32)
    x_rows = mx.array(x_rows_np)
    x_sorted = mx.take(x_unique, x_rows, axis=0)
    mx.eval(x_unique, x_rows, x_sorted)

    if use_x_rows:
        got = kq.planar_int8_gather_seg(
            x_unique,
            w8,
            ws,
            tmap,
            counts,
            tile_rows=tile_rows,
            x_rows=x_rows,
            mode=mode,
        )
    else:
        got = kq.planar_int8_gather_seg(
            x_sorted,
            w8,
            ws,
            tmap,
            counts,
            tile_rows=tile_rows,
            mode=mode,
        )
    mx.eval(got)

    w_f = _ref_dequant(w8, ws)
    xs_f = np.array(x_sorted.astype(mx.float32))
    se_np = expert_ids[order]
    ref = np.zeros((rows, n_out), dtype=np.float32)
    for r in range(rows):
        ref[r] = xs_f[r] @ w_f[int(se_np[r])].T
    tol = 3e-2 if mode == "w8a8" else 2e-2
    assert _rel_err(got, ref) < tol

    # Also test pre-quantized (x8, x_scales) path on GPU.
    if mx.default_device() == mx.gpu and not os.environ.get("KQUANT_FORCE_CPU"):
        x8_u, xs_u = kq.int8_quantize_rows(x_unique, group_size=group_size)
        got_pq = kq.planar_int8_gather_seg(
            x_unique,
            w8,
            ws,
            tmap,
            counts,
            tile_rows=tile_rows,
            x_rows=x_rows,
            x8=x8_u,
            x_scales=xs_u,
        )
        mx.eval(got_pq)
        assert _rel_err(got_pq, ref) < 3e-2


# ---------------------------------------------------------------------------
# 6. Cache-limit-0 eager + compiled + shapeless + non-NAX GPU fallback
# ---------------------------------------------------------------------------


def test_planar_int8_cache_limit_zero_and_compile():
    rng = np.random.default_rng(707)
    w8, ws = _make_weights(rng, (96, 256), 128, mx.float16)
    x1 = mx.array(rng.standard_normal((1, 256)).astype(np.float32)).astype(mx.bfloat16)
    x2 = mx.array(rng.standard_normal((70, 256)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x1, x2)

    old_limit = mx.set_cache_limit(0)
    try:
        ref1 = np.array(x1.astype(mx.float32)) @ _ref_dequant(w8, ws).T
        ref2 = np.array(x2.astype(mx.float32)) @ _ref_dequant(w8, ws).T

        fn = mx.compile(lambda a: kq.planar_int8_matmul(a, w8, ws), shapeless=True)
        for _ in range(4):
            y1 = kq.planar_int8_matmul(x1, w8, ws)
            y2 = kq.planar_int8_matmul(x2, w8, ws)
            yc1 = fn(x1)
            yc2 = fn(x2)
            mx.eval(y1, y2, yc1, yc2)
            assert _rel_err(y1, ref1) < 2e-2
            assert _rel_err(y2, ref2) < 3e-2
            assert _rel_err(yc1, ref1) < 2e-2
            assert _rel_err(yc2, ref2) < 3e-2
    finally:
        mx.set_cache_limit(old_limit)


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="Non-NAX Metal fallback test requires Metal GPU.",
)
def test_planar_int8_non_nax_gpu_fallback():
    """Child process with KQ_DISABLE_NAX=1 exercises non-NAX GPU paths."""
    code = """
import mlx.core as mx, mlx_kquant as kq, numpy as np
rng = np.random.default_rng(808)
w8 = mx.array(rng.integers(-127, 128, size=(67, 256), dtype=np.int8))
ws = mx.array(rng.uniform(0.01, 0.05, size=(67, 2)).astype(np.float16))
for m in (1, 4, 32, 70):
    x = mx.array(rng.standard_normal((m, 256)).astype(np.float32)).astype(mx.bfloat16)
    y = kq.planar_int8_matmul(x, w8, ws)
    w_f = np.array(kq.planar_int8_dequantize(w8, ws, dtype=mx.float32))
    ref = np.array(x.astype(mx.float32)) @ w_f.T
    g = np.array(y.astype(mx.float32))
    rel = np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-6)
    assert rel < 2e-2, f"m={m} rel={rel}"

ew8 = mx.array(rng.integers(-127, 128, size=(4, 65, 256), dtype=np.int8))
ews = mx.array(rng.uniform(0.01, 0.05, size=(4, 65)).astype(np.float32))
idx = mx.array(np.sort(rng.integers(0, 4, size=(40,), dtype=np.uint32)))
tmap, cnt = kq.expert_tile_map(idx, 4, tile_rows=32)
x = mx.array(rng.standard_normal((40, 256)).astype(np.float32)).astype(mx.bfloat16)
ys = kq.planar_int8_gather_seg(x, ew8, ews, tmap, cnt, tile_rows=32)
x8, xs = kq.int8_quantize_rows(x)
ys2 = kq.planar_int8_gather_seg(
    x, ew8, ews, tmap, cnt, tile_rows=32, x8=x8, x_scales=xs
)
mx.eval(ys, ys2)
wf = np.array(kq.planar_int8_dequantize(ew8, ews, dtype=mx.float32))
xf = np.array(x.astype(mx.float32))
idn = np.array(idx)
ref_s = np.stack([xf[i] @ wf[int(idn[i])].T for i in range(40)])
for tag, arr in (("f", ys), ("q8", ys2)):
    g = np.array(arr.astype(mx.float32))
    rel = np.linalg.norm(g - ref_s) / (np.linalg.norm(ref_s) + 1e-6)
    assert rel < 3e-2, f"seg {tag} rel={rel}"
print("OK")
"""
    env = dict(os.environ, KQ_DISABLE_NAX="1")
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "OK" in res.stdout


# ---------------------------------------------------------------------------
# 7. Single-pass int8_quantize_rows exactness & validation checks
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="int8_quantize_rows is GPU-only.",
)
@pytest.mark.parametrize("gs", [32, 64, 128, 256, 512])
@pytest.mark.parametrize("k", [32, 96, 128, 200, 256, 512])
def test_int8_quantize_rows_single_pass_exact(gs, k):
    rng = np.random.default_rng(909 + gs + k)
    x_np = rng.standard_normal((17, k)).astype(np.float32) * 3.0
    x_np[3] = 0.0  # all-zero row edge case
    x = mx.array(x_np)
    q, s = kq.int8_quantize_rows(x, group_size=gs)
    mx.eval(q, s)
    q_np = np.array(q)
    s_np = np.array(s)
    n_g = (k + gs - 1) // gs
    assert s_np.shape == (17, n_g)
    for r in range(17):
        for g in range(n_g):
            seg = x_np[r, g * gs : min(k, (g + 1) * gs)]
            m = float(np.max(np.abs(seg)))
            sc = max(m / 127.0, np.finfo(np.float32).tiny) if m > 0.0 else 1.0 / 127.0
            np.testing.assert_allclose(s_np[r, g], sc, rtol=1e-6, atol=0.0)
            ref_q = np.clip(np.rint(seg / np.float32(sc)), -127.0, 127.0).astype(
                np.int8
            )
            np.testing.assert_array_equal(q_np[r, g * gs : min(k, (g + 1) * gs)], ref_q)


def test_planar_int8_validation_errors():
    w8 = mx.zeros((16, 64), dtype=mx.int8)
    ws = mx.ones((16,), dtype=mx.float32)
    x = mx.zeros((2, 64), dtype=mx.bfloat16)

    with pytest.raises(ValueError):
        kq.planar_int8_matmul(x, mx.zeros((16, 48), dtype=mx.int8), ws)
    with pytest.raises(ValueError):
        kq.planar_int8_matmul(x, w8, mx.ones((16, 4), dtype=mx.float32))  # gs=16
    with pytest.raises(ValueError):
        kq.planar_int8_matmul(x, w8, ws, mode="bogus")
    with pytest.raises(ValueError):
        kq.planar_int8_dequantize(w8.astype(mx.float32), ws)

    ew = mx.zeros((4, 16, 64), dtype=mx.int8)
    es = mx.ones((4, 16), dtype=mx.float32)
    idx = mx.zeros((2, 2), dtype=mx.uint32)
    with pytest.raises(ValueError):
        kq.planar_int8_moe_glu_gather(x, ew, es, ew, es, idx, activation="relu")
    with pytest.raises(ValueError):
        kq.planar_int8_moe_glu_gather(x, ew, es, ew, es, idx, sw_gate=w8)

    h = mx.zeros((2, 2, 64), dtype=mx.bfloat16)
    sc = mx.ones((2, 2), dtype=mx.float32)
    with pytest.raises(ValueError):
        kq.planar_int8_gather_qmv_mix(
            h,
            ew,
            es,
            idx,
            sc,
            sw_down=w8,
            ss_down=ws,
            shexp_pre=mx.zeros((2, 16), dtype=mx.bfloat16),
        )

    tmap, cnt = kq.expert_tile_map(
        mx.array([0, 0, 1, 1], dtype=mx.uint32), 4, tile_rows=32
    )
    with pytest.raises(ValueError):
        kq.planar_int8_gather_seg(
            mx.zeros((4, 64), dtype=mx.bfloat16), ew, es, tmap, cnt, tile_rows=96
        )


@pytest.mark.parametrize("t", [1, 4, 8, 16])
@pytest.mark.parametrize("group_size", [None, 128])
def test_planar_int8_moe_decode_wide_and_fast16(t, group_size):
    """Covers K=512 fast16, coarse 4-rows/SG (T=4,8), and grouped 8-way down (T=16)."""
    rng = np.random.default_rng(1001 + t + (group_size or 0))
    e, n_inter, k_in, n_out, top_k = 6, 67, 512, 1027, 4
    sdtype = mx.float16 if group_size else mx.float32

    wg, sg = _make_weights(rng, (e, n_inter, k_in), group_size, sdtype)
    wu, su = _make_weights(rng, (e, n_inter, k_in), group_size, sdtype)
    swg, ssg = _make_weights(rng, (n_inter, k_in), group_size, sdtype)
    swu, ssu = _make_weights(rng, (n_inter, k_in), group_size, sdtype)

    x = mx.array(rng.standard_normal((t, k_in)).astype(np.float32) * 0.4).astype(
        mx.bfloat16
    )
    # Heavy expert reuse across tokens to hit 8-way grouped runs (cnt > 4 at T=16).
    idx_np = rng.integers(0, e, size=(t, top_k), dtype=np.uint32)
    idx_np[:, 0] = 0
    idx = mx.array(idx_np)
    mx.eval(x, idx)

    h = kq.planar_int8_moe_glu_gather(
        x,
        wg,
        sg,
        wu,
        su,
        idx,
        activation="silu",
        sw_gate=swg,
        ss_gate=ssg,
        sw_up=swu,
        ss_up=ssu,
    )
    mx.eval(h)

    wg_f, wu_f = _ref_dequant(wg, sg), _ref_dequant(wu, su)
    swg_f, swu_f = _ref_dequant(swg, ssg), _ref_dequant(swu, ssu)
    x_f = np.array(x.astype(mx.float32))
    h_ref = np.zeros((t, top_k + 1, n_inter), dtype=np.float32)
    for ti in range(t):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            h_ref[ti, si] = _ref_act_glu(
                x_f[ti] @ wg_f[ei].T, x_f[ti] @ wu_f[ei].T, "silu"
            )
        h_ref[ti, top_k] = _ref_act_glu(x_f[ti] @ swg_f.T, x_f[ti] @ swu_f.T, "silu")
    assert _rel_err(h, h_ref) < 2e-2

    # K_down=512, N_out=1027 -> exercises fast16, coarse (T=4,8) & grp+nt=2 (T=16).
    k_down = 512
    wd, sd = _make_weights(rng, (e, n_out, k_down), group_size, sdtype)
    swd, ssd = _make_weights(rng, (n_out, k_down), group_size, sdtype)
    h_in = mx.array(
        rng.standard_normal((t, top_k + 1, k_down)).astype(np.float32) * 0.3
    ).astype(mx.bfloat16)
    scores_np = rng.uniform(0.1, 0.9, size=(t, top_k + 1)).astype(np.float32)
    scores = mx.array(scores_np)
    mx.eval(h_in, scores)

    y = kq.planar_int8_gather_qmv_mix(
        h_in, wd, sd, idx, scores, sw_down=swd, ss_down=ssd
    )
    mx.eval(y)

    wd_f, swd_f = _ref_dequant(wd, sd), _ref_dequant(swd, ssd)
    h_in_f = np.array(h_in.astype(mx.float32))
    y_ref = np.zeros((t, n_out), dtype=np.float32)
    for ti in range(t):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            y_ref[ti] += scores_np[ti, si] * (h_in_f[ti, si] @ wd_f[ei].T)
        y_ref[ti] += scores_np[ti, top_k] * (h_in_f[ti, top_k] @ swd_f.T)
    assert _rel_err(y, y_ref) < 2e-2


@pytest.mark.parametrize("group_size", [0, 64])
def test_convert_gguf_to_planar_int8(tmp_path, group_size):
    gguf = pytest.importorskip("gguf")
    from mlx_kquant.convert_int8 import convert_gguf_to_planar_int8

    src = tmp_path / "src.gguf"
    dst = tmp_path / f"dst_g{group_size}.gguf"
    rng = np.random.default_rng(1234 + group_size)

    w2d = (rng.standard_normal((64, 128)) * 0.5).astype(np.float16)
    w3d = (rng.standard_normal((4, 32, 128)) * 0.5).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
    router = (rng.standard_normal((4, 128)) * 0.2).astype(np.float32)

    writer = gguf.GGUFWriter(str(src), "qwen4exp")
    writer.add_name("tiny-test")
    writer.add_tensor("blk.0.attn_q.weight", w2d)
    writer.add_tensor("blk.0.ffn_gate_exps.weight", w3d)
    writer.add_tensor("blk.0.attn_norm.weight", norm)
    writer.add_tensor("blk.0.ffn_gate_inp.weight", router)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    stats = convert_gguf_to_planar_int8(str(src), str(dst), group_size=group_size)
    assert stats["quantized"] == 2
    assert stats["kept"] == 2

    reader = gguf.GGUFReader(str(dst))
    assert reader.get_field("quantization.int8.layout").contents() == "planar"
    assert int(reader.get_field("quantization.int8.version").contents()) == 1
    assert (
        int(reader.get_field("quantization.int8.group_size").contents()) == group_size
    )

    by_name = {t.name: t for t in reader.tensors}
    assert by_name["blk.0.attn_q.weight"].tensor_type == gguf.GGMLQuantizationType.I8
    assert "blk.0.attn_q.qscale" in by_name
    assert (
        by_name["blk.0.ffn_gate_exps.weight"].tensor_type
        == gguf.GGMLQuantizationType.I8
    )
    assert "blk.0.ffn_gate_exps.qscale" in by_name
    assert (
        by_name["blk.0.attn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    )
    assert "blk.0.attn_norm.qscale" not in by_name
    assert (
        by_name["blk.0.ffn_gate_inp.weight"].tensor_type
        == gguf.GGMLQuantizationType.F32
    )
    assert "blk.0.ffn_gate_inp.qscale" not in by_name

    # Verify dequantized values match original tensors within symmetric INT8 error.
    w2d_q = mx.array(np.array(by_name["blk.0.attn_q.weight"].data, copy=True))
    s2d = mx.array(np.array(by_name["blk.0.attn_q.qscale"].data, copy=True))
    deq2d = kq.planar_int8_dequantize(w2d_q, s2d, dtype=mx.float32)
    mx.eval(deq2d)
    assert _rel_err(deq2d, w2d.astype(np.float32)) < 2e-2

    w3d_q = mx.array(np.array(by_name["blk.0.ffn_gate_exps.weight"].data, copy=True))
    s3d = mx.array(np.array(by_name["blk.0.ffn_gate_exps.qscale"].data, copy=True))
    deq3d = kq.planar_int8_dequantize(w3d_q, s3d, dtype=mx.float32)
    mx.eval(deq3d)
    assert _rel_err(deq3d, w3d) < 2e-2


@pytest.mark.parametrize("m,n", [(1024, 1536), (1029, 1541)])
def test_planar_int8_matmul_w8a8_128x128_tile(m, n):
    """Exercise the ungrouped 128x128 NAX W8A8 tile (both aligned and tail)."""
    rng = np.random.default_rng(707 + m)
    k = 128
    w8, ws = _make_weights(rng, (n, k), None, mx.float32)
    x = mx.array(rng.standard_normal((m, k)).astype(np.float32) * 0.4).astype(
        mx.bfloat16
    )
    mx.eval(x)
    got = kq.planar_int8_matmul(x, w8, ws, mode="w8a8")
    mx.eval(got)
    ref = np.array(x.astype(mx.float32)) @ _ref_dequant(w8, ws).T
    assert _rel_err(got, ref) < 3e-2


def test_planar_int8_gather_seg_float32_w8a16_fallback():
    """float32 x with mode='w8a16' routes cleanly to the float ALU fallback."""
    rng = np.random.default_rng(708)
    e, n, k, rows = 4, 67, 128, 72
    w8, ws = _make_weights(rng, (e, n, k), None, mx.float32)
    idx = np.sort(rng.integers(0, e, size=(rows,), dtype=np.uint32))
    x = mx.array(rng.standard_normal((rows, k)).astype(np.float32) * 0.4)
    mx.eval(x)
    tmap, counts = kq.expert_tile_map(mx.array(idx), e, tile_rows=32)
    got = kq.planar_int8_gather_seg(x, w8, ws, tmap, counts, tile_rows=32, mode="w8a16")
    mx.eval(got)
    assert got.dtype == mx.float32
    w_ref = _ref_dequant(w8, ws)
    x_np = np.array(x)
    ref = np.stack([x_np[r] @ w_ref[idx[r]].T for r in range(rows)], axis=0)
    assert _rel_err(got, ref) < 1e-4


def test_convert_gguf_sharded_and_skips_stale_meta(tmp_path):
    gguf = pytest.importorskip("gguf")
    from mlx_kquant.convert_int8 import convert_gguf_to_planar_int8

    src = tmp_path / "src_meta.gguf"
    dst = tmp_path / "dst_sharded.gguf"
    rng = np.random.default_rng(1235)
    w1 = (rng.standard_normal((64, 128)) * 0.5).astype(np.float16)
    w2 = (rng.standard_normal((64, 128)) * 0.5).astype(np.float16)

    writer = gguf.GGUFWriter(str(src), "qwen4exp")
    writer.add_file_type(1)
    writer.add_quantization_version(2)
    writer.add_tensor("blk.0.attn_q.weight", w1)
    writer.add_tensor("blk.0.attn_k.weight", w2)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    stats = convert_gguf_to_planar_int8(
        str(src), str(dst), group_size=0, split_max_size=12000, progress=False
    )
    assert stats["quantized"] == 2
    assert stats["bytes"] > 0
    shards = sorted(tmp_path.glob("dst_sharded-*.gguf"))
    assert len(shards) >= 2
    assert stats["bytes"] == sum(p.stat().st_size for p in shards)
    r0 = gguf.GGUFReader(str(shards[0]))
    assert r0.get_field("general.file_type") is None
    assert r0.get_field("general.quantization_version") is None


# ---------------------------------------------------------------------------
# 8. Fused Dense GLU Matmul + Fused Segmented MoE GLU + 16-way Dedup Stress
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize("m,n", [(1, 64), (8, 67), (70, 135), (70, 1093), (70, 1152)])
def test_planar_int8_glu_matmul(act, group_size, m, n):
    """Covers qmv (M=1), rows_nax (M=8), fused NAX W8A8 64x64 (N<=1024) and
    64x128 (N>1024, aligned and unaligned tail), grouped fallback, and
    pre-quantized x8."""
    rng = np.random.default_rng(1401 + m + n + (group_size or 0))
    k = 256
    sdtype = mx.float16 if group_size else mx.float32
    wg, sg = _make_weights(rng, (n, k), group_size, sdtype)
    wu, su = _make_weights(rng, (n, k), group_size, sdtype)
    x = mx.array(rng.standard_normal((m, k)).astype(np.float32) * 0.4).astype(
        mx.bfloat16
    )
    mx.eval(x)

    got = kq.planar_int8_glu_matmul(x, wg, sg, wu, su, activation=act)
    mx.eval(got)
    assert got.shape == (m, n) and got.dtype == mx.bfloat16

    x_f = np.array(x.astype(mx.float32))
    ref = _ref_act_glu(x_f @ _ref_dequant(wg, sg).T, x_f @ _ref_dequant(wu, su).T, act)
    assert _rel_err(got, ref) < 3.5e-2

    # Pre-quantized (x8, x_scales) input (both GPU and CPU).
    if mx.default_device() == mx.gpu and not os.environ.get("KQUANT_FORCE_CPU"):
        x8, xs = kq.int8_quantize_rows(x, group_size=group_size)
    else:
        g_cnt = 1 if group_size is None else k // group_size
        gs = k // g_cnt
        xr = x_f.reshape(m, g_cnt, gs)
        sc = np.maximum(np.max(np.abs(xr), axis=-1) / 127.0, 1e-7).astype(np.float32)
        q_np = np.clip(np.rint(xr / sc[..., None]), -127.0, 127.0).astype(np.int8)
        x8 = mx.array(q_np.reshape(m, k))
        xs = mx.array(sc)
    mx.eval(x8, xs)
    got_q = kq.planar_int8_glu_matmul(
        x, wg, sg, wu, su, activation=act, x8=x8, x_scales=xs
    )
    mx.eval(got_q)
    assert _rel_err(got_q, ref) < 4e-2


def test_planar_int8_glu_matmul_dtypes_nd_views_and_cache_zero():
    """3-D shape, float16/float32 dtypes, explicit modes, unaligned views,
    cache_limit=0 eager + compiled, and validation errors."""
    rng = np.random.default_rng(1450)
    k, n = 256, 135
    wg, sg = _make_weights(rng, (n, k), None, mx.float32)
    wu, su = _make_weights(rng, (n, k), None, mx.float32)
    wg_f, wu_f = _ref_dequant(wg, sg), _ref_dequant(wu, su)

    for n_case in (n, 1152):
        wg_c, sg_c = (
            (wg, sg)
            if n_case == n
            else _make_weights(rng, (n_case, k), None, mx.float32)
        )
        wu_c, su_c = (
            (wu, su)
            if n_case == n
            else _make_weights(rng, (n_case, k), None, mx.float32)
        )
        wg_cf, wu_cf = (
            (wg_f, wu_f)
            if n_case == n
            else (_ref_dequant(wg_c, sg_c), _ref_dequant(wu_c, su_c))
        )
        for dt in (mx.float16, mx.float32):
            x3 = mx.array(
                rng.standard_normal((2, 35, k)).astype(np.float32) * 0.3
            ).astype(dt)
            mx.eval(x3)
            y3 = kq.planar_int8_glu_matmul(
                x3, wg_c, sg_c, wu_c, su_c, activation="silu"
            )
            mx.eval(y3)
            assert y3.shape == (2, 35, n_case) and y3.dtype == dt
            xf = np.array(x3.astype(mx.float32))
            ref = _ref_act_glu(xf @ wg_cf.T, xf @ wu_cf.T, "silu")
            assert _rel_err(y3, ref) < 3.5e-2

    # Explicit non-w8a8 mode with pre-quantized (x8, x_scales) honors mode.
    xb_m = mx.array(rng.standard_normal((70, k)).astype(np.float32) * 0.3).astype(
        mx.bfloat16
    )
    mx.eval(xb_m)
    if mx.default_device() == mx.gpu and not os.environ.get("KQUANT_FORCE_CPU"):
        x8_m, xs_m = kq.int8_quantize_rows(xb_m)
    else:
        xf_m = np.array(xb_m.astype(mx.float32))
        sc_m = np.maximum(np.max(np.abs(xf_m), axis=-1, keepdims=True) / 127.0, 1e-7)
        sc_m = sc_m.astype(np.float32)
        q_m = np.clip(np.rint(xf_m / sc_m), -127.0, 127.0).astype(np.int8)
        x8_m, xs_m = mx.array(q_m), mx.array(sc_m)
    mx.eval(x8_m, xs_m)
    ref_m = _ref_act_glu(
        np.array(xb_m.astype(mx.float32)) @ wg_f.T,
        np.array(xb_m.astype(mx.float32)) @ wu_f.T,
        "silu",
    )
    for explicit_mode in ("w8a16", "qmv"):
        ym = kq.planar_int8_glu_matmul(
            xb_m,
            wg,
            sg,
            wu,
            su,
            activation="silu",
            mode=explicit_mode,
            x8=x8_m,
            x_scales=xs_m,
        )
        mx.eval(ym)
        assert _rel_err(ym, ref_m) < 3.5e-2, explicit_mode

    # Unaligned buffer offsets (host alignment guard).
    m = 70
    x_buf = mx.array(rng.standard_normal((m * k + 5,)).astype(np.float32) * 0.3).astype(
        mx.bfloat16
    )
    x_off = x_buf[1 : 1 + m * k].reshape(m, k)
    wg_buf = mx.array(rng.integers(-127, 128, size=(n * k + 7,), dtype=np.int8))
    wg_off = wg_buf[3 : 3 + n * k].reshape(n, k)
    mx.eval(x_off, wg_off)
    ref_off = _ref_act_glu(
        np.array(x_off.astype(mx.float32)) @ _ref_dequant(wg_off, sg).T,
        np.array(x_off.astype(mx.float32)) @ wu_f.T,
        "silu",
    )
    for mode in ("w8a8", "w8a16", "qmv"):
        got_off = kq.planar_int8_glu_matmul(
            x_off, wg_off, sg, wu, su, activation="silu", mode=mode
        )
        mx.eval(got_off)
        assert _rel_err(got_off, ref_off) < 3.5e-2

    # cache_limit=0 eager + compiled.
    prev = mx.set_cache_limit(0)
    try:
        fn = mx.compile(
            lambda a: kq.planar_int8_glu_matmul(a, wg, sg, wu, su, activation="silu"),
            shapeless=True,
        )
        for _ in range(3):
            e = kq.planar_int8_glu_matmul(x_off, wg, sg, wu, su, activation="silu")
            c = fn(x_off)
            mx.eval(e, c)
            ref_c = _ref_act_glu(
                np.array(x_off.astype(mx.float32)) @ wg_f.T,
                np.array(x_off.astype(mx.float32)) @ wu_f.T,
                "silu",
            )
            assert _rel_err(e, ref_c) < 3.5e-2
            assert _rel_err(c, ref_c) < 3.5e-2
    finally:
        mx.set_cache_limit(prev)

    # Validation errors.
    x2 = mx.zeros((4, k), dtype=mx.bfloat16)
    with pytest.raises(ValueError):
        kq.planar_int8_glu_matmul(x2, wg, sg, wu, su, activation="relu")
    with pytest.raises(ValueError):
        kq.planar_int8_glu_matmul(x2, wg, sg, wu[:64], su[:64])
    with pytest.raises(ValueError):
        kq.planar_int8_glu_matmul(
            x2, wg, sg, wu, su, x8=mx.zeros((4, k), dtype=mx.int8)
        )


@pytest.mark.parametrize("tile_rows", [32, 64])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("use_x_rows", [False, True])
def test_planar_int8_gather_seg_glu(tile_rows, group_size, act, use_x_rows):
    """Covers fused NAX W8A8 segmented GLU (32x64 and 64x64), grouped fallback,
    coalesced 16B x_rows gather (uint32 and int32), and pre-quantized x8."""
    rng = np.random.default_rng(1501 + tile_rows + (group_size or 0))
    e, n_out, k_in = 8, 135, 256
    t_tokens, top_k = 45, 3
    rows = t_tokens * top_k
    sdtype = mx.float16 if group_size else mx.float32

    wg, sg = _make_weights(rng, (e, n_out, k_in), group_size, sdtype)
    wu, su = _make_weights(rng, (e, n_out, k_in), group_size, sdtype)
    expert_ids = rng.integers(0, e, size=(rows,), dtype=np.uint32)
    order = np.argsort(expert_ids, kind="stable")
    sorted_e = mx.array(expert_ids[order].astype(np.uint32))
    tmap, counts = kq.expert_tile_map(sorted_e, e, tile_rows=tile_rows)
    mx.eval(tmap, counts)

    x_unique = mx.array(
        rng.standard_normal((t_tokens, k_in)).astype(np.float32) * 0.4
    ).astype(mx.bfloat16)
    x_rows_np = (order // top_k).astype(np.uint32)
    x_rows = mx.array(x_rows_np if tile_rows == 64 else x_rows_np.astype(np.int32))
    x_sorted = mx.take(x_unique, mx.array(x_rows_np), axis=0)
    mx.eval(x_unique, x_rows, x_sorted)

    wg_f, wu_f = _ref_dequant(wg, sg), _ref_dequant(wu, su)
    xs_f = np.array(x_sorted.astype(mx.float32))
    se_np = expert_ids[order]
    ref = np.zeros((rows, n_out), dtype=np.float32)
    for r in range(rows):
        ei = int(se_np[r])
        ref[r] = _ref_act_glu(xs_f[r] @ wg_f[ei].T, xs_f[r] @ wu_f[ei].T, act)

    for mode in ("w8a8", "w8a16"):
        if use_x_rows:
            got = kq.planar_int8_gather_seg_glu(
                x_unique,
                wg,
                sg,
                wu,
                su,
                tmap,
                counts,
                tile_rows=tile_rows,
                activation=act,
                x_rows=x_rows,
                mode=mode,
            )
        else:
            got = kq.planar_int8_gather_seg_glu(
                x_sorted,
                wg,
                sg,
                wu,
                su,
                tmap,
                counts,
                tile_rows=tile_rows,
                activation=act,
                mode=mode,
            )
        mx.eval(got)
        assert got.shape == (rows, n_out) and got.dtype == mx.bfloat16
        assert _rel_err(got, ref) < 4e-2, f"mode={mode}"

    # Pre-quantized (x8, x_scales) + x_rows path (GPU and CPU).
    if mx.default_device() == mx.gpu and not os.environ.get("KQUANT_FORCE_CPU"):
        x8_u, xs_u = kq.int8_quantize_rows(x_unique, group_size=group_size)
    else:
        xu_f = np.array(x_unique.astype(mx.float32))
        g_cnt = 1 if group_size is None else k_in // group_size
        gs = k_in // g_cnt
        xr = xu_f.reshape(t_tokens, g_cnt, gs)
        sc = np.maximum(np.max(np.abs(xr), axis=-1) / 127.0, 1e-7).astype(np.float32)
        q_np = np.clip(np.rint(xr / sc[..., None]), -127.0, 127.0).astype(np.int8)
        x8_u = mx.array(q_np.reshape(t_tokens, k_in))
        xs_u = mx.array(sc)
    mx.eval(x8_u, xs_u)
    got_pq = kq.planar_int8_gather_seg_glu(
        x_unique,
        wg,
        sg,
        wu,
        su,
        tmap,
        counts,
        tile_rows=tile_rows,
        activation=act,
        x_rows=x_rows if use_x_rows else None,
        x8=x8_u if use_x_rows else mx.take(x8_u, mx.array(x_rows_np), axis=0),
        x_scales=xs_u if use_x_rows else mx.take(xs_u, mx.array(x_rows_np), axis=0),
    )
    mx.eval(got_pq)
    assert _rel_err(got_pq, ref) < 4e-2


def test_planar_int8_gather_seg_glu_f32_cache_zero_and_errors():
    """float32 ALU fallback, empty rows, cache_limit=0 eager/compiled, and errors."""
    rng = np.random.default_rng(1555)
    e, n, k, rows = 4, 128, 128, 72
    wg, sg = _make_weights(rng, (e, n, k), None, mx.float32)
    wu, su = _make_weights(rng, (e, n, k), None, mx.float32)
    idx = np.sort(rng.integers(0, e, size=(rows,), dtype=np.uint32))
    x = mx.array(rng.standard_normal((rows, k)).astype(np.float32) * 0.3)
    tmap, counts = kq.expert_tile_map(mx.array(idx), e, tile_rows=32)
    mx.eval(x, tmap, counts)

    got = kq.planar_int8_gather_seg_glu(
        x, wg, sg, wu, su, tmap, counts, tile_rows=32, mode="w8a16"
    )
    mx.eval(got)
    assert got.dtype == mx.float32
    wg_f, wu_f = _ref_dequant(wg, sg), _ref_dequant(wu, su)
    x_np = np.array(x)
    ref = np.stack(
        [
            _ref_act_glu(x_np[r] @ wg_f[idx[r]].T, x_np[r] @ wu_f[idx[r]].T, "silu")
            for r in range(rows)
        ],
        axis=0,
    )
    assert _rel_err(got, ref) < 1e-4

    # cache_limit=0 eager + compiled on bf16 fused NAX path.
    xb = x.astype(mx.bfloat16)
    mx.eval(xb)
    prev = mx.set_cache_limit(0)
    try:
        fn = mx.compile(
            lambda a: kq.planar_int8_gather_seg_glu(
                a, wg, sg, wu, su, tmap, counts, tile_rows=32, mode="w8a8"
            )
        )
        for _ in range(3):
            e_out = kq.planar_int8_gather_seg_glu(
                xb, wg, sg, wu, su, tmap, counts, tile_rows=32, mode="w8a8"
            )
            c_out = fn(xb)
            mx.eval(e_out, c_out)
            assert _rel_err(e_out, ref) < 4e-2
            assert _rel_err(c_out, ref) < 4e-2
    finally:
        mx.set_cache_limit(prev)

    # Validation errors.
    with pytest.raises(ValueError):
        kq.planar_int8_gather_seg_glu(x, wg, sg, wu, su, tmap, counts, tile_rows=96)
    with pytest.raises(ValueError):
        kq.planar_int8_gather_seg_glu(
            x, wg, sg, wu, su, tmap, counts, activation="relu"
        )
    with pytest.raises(ValueError):
        kq.planar_int8_gather_seg_glu(
            mx.zeros((0, k), dtype=mx.bfloat16),
            wg,
            sg,
            wu,
            su,
            tmap,
            counts,
            x_rows=mx.array([0], dtype=mx.uint32),
        )


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="Non-NAX Metal fallback test requires Metal GPU.",
)
def test_planar_int8_glu_non_nax_gpu_fallback():
    """Child process with KQ_DISABLE_NAX=1 exercises non-NAX GPU paths for
    planar_int8_glu_matmul and planar_int8_gather_seg_glu."""
    code = """
import math, mlx.core as mx, mlx_kquant as kq, numpy as np
rng = np.random.default_rng(1601)
def act_glu(g, u, act):
    if act == "silu":
        return (g / (1.0 + np.exp(np.clip(-g, -80.0, 80.0)))) * u
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * g * (1.0 + np.tanh(c * (g + 0.044715 * g ** 3))) * u

wg = mx.array(rng.integers(-127, 128, size=(67, 256), dtype=np.int8))
sg = mx.array(rng.uniform(0.01, 0.05, size=(67,)).astype(np.float32))
wu = mx.array(rng.integers(-127, 128, size=(67, 256), dtype=np.int8))
su = mx.array(rng.uniform(0.01, 0.05, size=(67,)).astype(np.float32))
wg_f = np.array(kq.planar_int8_dequantize(wg, sg, dtype=mx.float32))
wu_f = np.array(kq.planar_int8_dequantize(wu, su, dtype=mx.float32))
for act in ("silu", "gelu_tanh"):
    for m in (1, 4, 70):
        x = mx.array((rng.standard_normal((m, 256)) * 0.3).astype(np.float32))
        x = x.astype(mx.bfloat16)
        y = kq.planar_int8_glu_matmul(x, wg, sg, wu, su, activation=act)
        x8, xs = kq.int8_quantize_rows(x)
        yq = kq.planar_int8_glu_matmul(
            x, wg, sg, wu, su, activation=act, x8=x8, x_scales=xs
        )
        mx.eval(y, yq)
        xf = np.array(x.astype(mx.float32))
        ref = act_glu(xf @ wg_f.T, xf @ wu_f.T, act)
        for tag, arr in (("f", y), ("q8", yq)):
            g = np.array(arr.astype(mx.float32))
            err = np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-6)
            assert err < 3.5e-2, (act, m, tag, err)

ewg = mx.array(rng.integers(-127, 128, size=(4, 65, 256), dtype=np.int8))
esg = mx.array(rng.uniform(0.01, 0.05, size=(4, 65)).astype(np.float32))
ewu = mx.array(rng.integers(-127, 128, size=(4, 65, 256), dtype=np.int8))
esu = mx.array(rng.uniform(0.01, 0.05, size=(4, 65)).astype(np.float32))
idx = np.sort(rng.integers(0, 4, size=(40,), dtype=np.uint32))
tmap, cnt = kq.expert_tile_map(mx.array(idx), 4, tile_rows=32)
xu = mx.array((rng.standard_normal((20, 256)) * 0.3).astype(np.float32))
xu = xu.astype(mx.bfloat16)
x_rows = mx.array(rng.integers(0, 20, size=(40,), dtype=np.uint32))
x8u, xsu = kq.int8_quantize_rows(xu)
ewg_f = np.array(kq.planar_int8_dequantize(ewg, esg, dtype=mx.float32))
ewu_f = np.array(kq.planar_int8_dequantize(ewu, esu, dtype=mx.float32))
xuf = np.array(xu.astype(mx.float32))
xrn = np.array(x_rows)
for act in ("silu", "gelu_tanh"):
    ys1 = kq.planar_int8_gather_seg_glu(
        xu, ewg, esg, ewu, esu, tmap, cnt, tile_rows=32, activation=act,
        x_rows=x_rows,
    )
    ys2 = kq.planar_int8_gather_seg_glu(
        xu, ewg, esg, ewu, esu, tmap, cnt, tile_rows=32, activation=act,
        x_rows=x_rows, x8=x8u, x_scales=xsu,
    )
    mx.eval(ys1, ys2)
    ref_s = np.stack([
        act_glu(xuf[xrn[i]] @ ewg_f[idx[i]].T, xuf[xrn[i]] @ ewu_f[idx[i]].T, act)
        for i in range(40)
    ])
    for tag, arr in (("f", ys1), ("q8", ys2)):
        g = np.array(arr.astype(mx.float32))
        err = np.linalg.norm(g - ref_s) / (np.linalg.norm(ref_s) + 1e-6)
        assert err < 4e-2, (act, tag, err)
print("OK")
"""
    env = dict(os.environ, KQ_DISABLE_NAX="1")
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "OK" in res.stdout


@pytest.mark.parametrize("n_out", [1024, 1027])
def test_planar_int8_moe_16way_dedup_and_sum_tail(n_out, monkeypatch):
    """T=16 with exact multiplicity counts 1, 2, 3, 4, 7, 9, 11, 12, 13, 16, and
    18 (>16 wrap) hits every register-only dedup pass (1, 2, 3..4, 5..8, 8+{1..4},
    8+5, 8+8, 16+2) and both float4 and tail loops of kq_pi8_mix_grp_sum, plus
    nx=4/nt=2 levers and has_shexp at T=13."""
    rng = np.random.default_rng(1701 + n_out)
    t, e, k_in, n_inter, top_k = 16, 12, 256, 64, 6
    wg, sg = _make_weights(rng, (e, n_inter, k_in), None, mx.float32)
    wu, su = _make_weights(rng, (e, n_inter, k_in), None, mx.float32)
    wd, sd = _make_weights(rng, (e, n_out, n_inter), None, mx.float32)

    # Exact multiplicities summing to 16 * 6 = 96 routed slots:
    # e0:18 (>16 wrap), e1:16, e2:13, e3:12, e4:11, e5:9, e6:7, e7:4, e8:3, e9:2, e10:1
    flat = (
        [0] * 18
        + [1] * 16
        + [2] * 13
        + [3] * 12
        + [4] * 11
        + [5] * 9
        + [6] * 7
        + [7] * 4
        + [8] * 3
        + [9] * 2
        + [10]
    )
    idx_np = np.array(flat, dtype=np.uint32).reshape(t, top_k)
    idx = mx.array(idx_np)
    x = mx.array((rng.standard_normal((t, k_in)) * 0.3).astype(np.float32)).astype(
        mx.bfloat16
    )
    scores_np = rng.uniform(0.1, 0.9, size=(t, top_k)).astype(np.float32)
    scores = mx.array(scores_np)
    shexp_pre = mx.array(
        (rng.standard_normal((t, n_out)) * 0.2).astype(np.float32)
    ).astype(mx.bfloat16)
    mx.eval(x, idx, scores, shexp_pre)

    wg_f, wu_f, wd_f = _ref_dequant(wg, sg), _ref_dequant(wu, su), _ref_dequant(wd, sd)
    x_f = np.array(x.astype(mx.float32))
    sp_f = np.array(shexp_pre.astype(mx.float32))
    h_ref = np.zeros((t, top_k, n_inter), dtype=np.float32)
    y_ref = sp_f.copy()
    for ti in range(t):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            h_ref[ti, si] = _ref_act_glu(
                x_f[ti] @ wg_f[ei].T, x_f[ti] @ wu_f[ei].T, "silu"
            )
            y_ref[ti] += scores_np[ti, si] * (h_ref[ti, si] @ wd_f[ei].T)

    # Default levers and explicit nx=4 / nt=2 levers.
    for env_cfg in (
        {},
        {"KQ_PI8_GLU_NX": "4", "KQ_PI8_DN_NX": "4", "KQ_PI8_GLU_NT": "2"},
    ):
        for k_env, v_env in env_cfg.items():
            monkeypatch.setenv(k_env, v_env)
        h = kq.planar_int8_moe_glu_gather(x, wg, sg, wu, su, idx, activation="silu")
        y = kq.planar_int8_gather_qmv_mix(h, wd, sd, idx, scores, shexp_pre=shexp_pre)
        mx.eval(h, y)
        assert _rel_err(h, h_ref) < 2e-2, env_cfg
        assert _rel_err(y, y_ref) < 2.5e-2, env_cfg
        for k_env in env_cfg:
            monkeypatch.delenv(k_env, raising=False)

    # Shared expert (has_shexp=True) at T=13 exercises 8+5 shared_slot passes.
    t_sh = 13
    swg, ssg = _make_weights(rng, (n_inter, k_in), None, mx.float32)
    swu, ssu = _make_weights(rng, (n_inter, k_in), None, mx.float32)
    swd, ssd = _make_weights(rng, (n_out, n_inter), None, mx.float32)
    sc_sh_np = rng.uniform(0.1, 0.9, size=(t_sh, top_k + 1)).astype(np.float32)
    sc_sh = mx.array(sc_sh_np)
    x_sh = x[:t_sh]
    idx_sh = idx[:t_sh]
    mx.eval(sc_sh, x_sh, idx_sh)
    h_sh = kq.planar_int8_moe_glu_gather(
        x_sh,
        wg,
        sg,
        wu,
        su,
        idx_sh,
        activation="silu",
        sw_gate=swg,
        ss_gate=ssg,
        sw_up=swu,
        ss_up=ssu,
    )
    y_sh = kq.planar_int8_gather_qmv_mix(
        h_sh,
        wd,
        sd,
        idx_sh,
        sc_sh,
        sw_down=swd,
        ss_down=ssd,
    )
    mx.eval(h_sh, y_sh)
    swg_f, swu_f, swd_f = (
        _ref_dequant(swg, ssg),
        _ref_dequant(swu, ssu),
        _ref_dequant(swd, ssd),
    )
    h_sh_ref = np.zeros((t_sh, top_k + 1, n_inter), dtype=np.float32)
    y_sh_ref = np.zeros((t_sh, n_out), dtype=np.float32)
    for ti in range(t_sh):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            h_sh_ref[ti, si] = _ref_act_glu(
                x_f[ti] @ wg_f[ei].T, x_f[ti] @ wu_f[ei].T, "silu"
            )
            y_sh_ref[ti] += sc_sh_np[ti, si] * (h_sh_ref[ti, si] @ wd_f[ei].T)
        h_sh_ref[ti, top_k] = _ref_act_glu(x_f[ti] @ swg_f.T, x_f[ti] @ swu_f.T, "silu")
        y_sh_ref[ti] += sc_sh_np[ti, top_k] * (h_sh_ref[ti, top_k] @ swd_f.T)
    assert _rel_err(h_sh, h_sh_ref) < 2e-2
    assert _rel_err(y_sh, y_sh_ref) < 2.5e-2


# ---------------------------------------------------------------------------
# 9. Verify-width NAX rows/GLU, T<=64 dedup, tile_rows=16 seg, moe_pack_tiles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize("m", [2, 7, 8, 9, 16, 17, 32, 33, 64, 65, 128])
def test_planar_int8_matmul_rows_nax_verify_widths(m, group_size, dtype):
    """Covers kq_pi8_rows_nax across BM=8/16/32, grid.y tiling, tail live_m,
    and tail live_n (N=135) for per-channel and grouped scales."""
    rng = np.random.default_rng(1801 + m + (group_size or 0))
    n, k = 135, 256
    sdtype = mx.float16 if group_size else mx.float32
    w8, ws = _make_weights(rng, (n, k), group_size, sdtype)
    x = mx.array((rng.standard_normal((m, k)) * 0.3).astype(np.float32)).astype(dtype)
    mx.eval(x)

    got = kq.planar_int8_matmul(x, w8, ws, mode="w8a16")
    mx.eval(got)
    assert got.shape == (m, n) and got.dtype == dtype
    ref = np.array(x.astype(mx.float32)) @ _ref_dequant(w8, ws).T
    assert _rel_err(got, ref) < (2.5e-2 if dtype == mx.bfloat16 else 5e-3)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize("m", [2, 7, 8, 16, 17, 32, 64, 128])
def test_planar_int8_glu_matmul_rows_nax(m, group_size, act, dtype):
    """Covers kq_pi8_glu_rows_nax across BM=8/16, grid.y tiling, both half
    dtypes, per-channel and grouped scales, and unaligned tail N=135."""
    rng = np.random.default_rng(1851 + m + (group_size or 0))
    n, k = 135, 256
    sdtype = mx.float16 if group_size else mx.float32
    wg, sg = _make_weights(rng, (n, k), group_size, sdtype)
    wu, su = _make_weights(rng, (n, k), group_size, sdtype)
    x = mx.array((rng.standard_normal((m, k)) * 0.3).astype(np.float32)).astype(dtype)
    mx.eval(x)

    got = kq.planar_int8_glu_matmul(x, wg, sg, wu, su, activation=act, mode="w8a16")
    mx.eval(got)
    assert got.shape == (m, n) and got.dtype == dtype
    xf = np.array(x.astype(mx.float32))
    ref = _ref_act_glu(xf @ _ref_dequant(wg, sg).T, xf @ _ref_dequant(wu, su).T, act)
    assert _rel_err(got, ref) < (3e-2 if dtype == mx.bfloat16 else 6e-3)


@pytest.mark.parametrize("t", [17, 32, 48, 64])
def test_planar_int8_moe_dedup_t32_t64(t):
    """Extended T <= 64 deduped MoE (glu + down mix) exercises multi-chunk
    shared_slot ((t & 15) == 0) and expert groups wrapping past 16 members."""
    rng = np.random.default_rng(1901 + t)
    e, k_in, n_inter, n_out, top_k = 16, 256, 64, 131, 4
    wg, sg = _make_weights(rng, (e, n_inter, k_in), None, mx.float32)
    wu, su = _make_weights(rng, (e, n_inter, k_in), None, mx.float32)
    wd, sd = _make_weights(rng, (e, n_out, n_inter), None, mx.float32)
    swg, ssg = _make_weights(rng, (n_inter, k_in), None, mx.float32)
    swu, ssu = _make_weights(rng, (n_inter, k_in), None, mx.float32)
    swd, ssd = _make_weights(rng, (n_out, n_inter), None, mx.float32)

    idx_np = rng.integers(0, e, size=(t, top_k), dtype=np.uint32)
    # Force hot expert 0 across all tokens so count == t > 16 wraps chunks.
    idx_np[:, 0] = 0
    idx = mx.array(idx_np)
    x = mx.array((rng.standard_normal((t, k_in)) * 0.3).astype(np.float32)).astype(
        mx.bfloat16
    )
    sc_np = rng.uniform(0.1, 0.9, size=(t, top_k + 1)).astype(np.float32)
    sc = mx.array(sc_np)
    mx.eval(x, idx, sc)

    h = kq.planar_int8_moe_glu_gather(
        x,
        wg,
        sg,
        wu,
        su,
        idx,
        activation="silu",
        sw_gate=swg,
        ss_gate=ssg,
        sw_up=swu,
        ss_up=ssu,
    )
    y = kq.planar_int8_gather_qmv_mix(h, wd, sd, idx, sc, sw_down=swd, ss_down=ssd)
    mx.eval(h, y)

    wg_f, wu_f, wd_f = _ref_dequant(wg, sg), _ref_dequant(wu, su), _ref_dequant(wd, sd)
    swg_f, swu_f, swd_f = (
        _ref_dequant(swg, ssg),
        _ref_dequant(swu, ssu),
        _ref_dequant(swd, ssd),
    )
    x_f = np.array(x.astype(mx.float32))
    h_ref = np.zeros((t, top_k + 1, n_inter), dtype=np.float32)
    y_ref = np.zeros((t, n_out), dtype=np.float32)
    for ti in range(t):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            h_ref[ti, si] = _ref_act_glu(
                x_f[ti] @ wg_f[ei].T, x_f[ti] @ wu_f[ei].T, "silu"
            )
            y_ref[ti] += sc_np[ti, si] * (h_ref[ti, si] @ wd_f[ei].T)
        h_ref[ti, top_k] = _ref_act_glu(x_f[ti] @ swg_f.T, x_f[ti] @ swu_f.T, "silu")
        y_ref[ti] += sc_np[ti, top_k] * (h_ref[ti, top_k] @ swd_f.T)
    assert _rel_err(h, h_ref) < 2e-2
    assert _rel_err(y, y_ref) < 2.5e-2


@pytest.mark.parametrize("tile_rows", [16, 32])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size", [None, 128])
@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("use_x_rows", [False, True])
def test_planar_int8_gather_seg_and_seg_glu_tile16_w8a16(
    tile_rows, dtype, group_size, act, use_x_rows
):
    """Covers tile_rows=16 (16x64) and tile_rows=32 (32x64/32x128) fused NAX
    W8A16 segmented GLU (per-channel and grouped), 16B float row gather
    (kq_pi8_gather_t_rows), and tile_rows=16 W8A8/W8A16 seg down."""
    rng = np.random.default_rng(1951 + tile_rows + (group_size or 0))
    e, n_inter, n_out, k_in = 8, 135, 131, 256
    t_tokens, top_k = 32, 3
    rows = t_tokens * top_k
    sdtype = mx.float16 if group_size else mx.float32

    wg, sg = _make_weights(rng, (e, n_inter, k_in), group_size, sdtype)
    wu, su = _make_weights(rng, (e, n_inter, k_in), group_size, sdtype)

    expert_ids = rng.integers(0, e, size=(rows,), dtype=np.uint32)
    order = np.argsort(expert_ids, kind="stable")
    sorted_e = mx.array(expert_ids[order].astype(np.uint32))
    tmap, counts = kq.expert_tile_map(sorted_e, e, tile_rows=tile_rows)

    x_unique = mx.array(
        (rng.standard_normal((t_tokens, k_in)) * 0.35).astype(np.float32)
    ).astype(dtype)
    x_rows_np = (order // top_k).astype(np.uint32)
    x_rows = mx.array(x_rows_np)
    x_sorted = mx.take(x_unique, x_rows, axis=0)
    mx.eval(tmap, counts, x_unique, x_rows, x_sorted)

    wg_f, wu_f = _ref_dequant(wg, sg), _ref_dequant(wu, su)
    xs_f = np.array(x_sorted.astype(mx.float32))
    se_np = expert_ids[order]
    h_ref = np.zeros((rows, n_inter), dtype=np.float32)
    for r in range(rows):
        ei = int(se_np[r])
        h_ref[r] = _ref_act_glu(xs_f[r] @ wg_f[ei].T, xs_f[r] @ wu_f[ei].T, act)

    for mode in ("w8a16", "w8a8"):
        if use_x_rows:
            h_got = kq.planar_int8_gather_seg_glu(
                x_unique,
                wg,
                sg,
                wu,
                su,
                tmap,
                counts,
                tile_rows=tile_rows,
                activation=act,
                x_rows=x_rows,
                mode=mode,
            )
        else:
            h_got = kq.planar_int8_gather_seg_glu(
                x_sorted,
                wg,
                sg,
                wu,
                su,
                tmap,
                counts,
                tile_rows=tile_rows,
                activation=act,
                mode=mode,
            )
        mx.eval(h_got)
        assert h_got.shape == (rows, n_inter) and h_got.dtype == dtype
        tol = 3.5e-2 if mode == "w8a8" else (2.5e-2 if dtype == mx.bfloat16 else 6e-3)
        assert _rel_err(h_got, h_ref) < tol, (tile_rows, dtype, group_size, act, mode)

    # Also test tile_rows=16 on planar_int8_gather_seg (both w8a16 and w8a8).
    if tile_rows == 16 and not use_x_rows:
        # Pad n_inter -> multiple of 32 (160) for down projection K.
        k_d = 160
        wd2, sd2 = _make_weights(rng, (e, n_out, k_d), None, mx.float32)
        hd = mx.array(
            (rng.standard_normal((rows, k_d)) * 0.3).astype(np.float32)
        ).astype(dtype)
        mx.eval(hd)
        wd2_f = _ref_dequant(wd2, sd2)
        hd_f = np.array(hd.astype(mx.float32))
        y_ref = np.stack([hd_f[r] @ wd2_f[se_np[r]].T for r in range(rows)], axis=0)
        for mode in ("w8a16", "w8a8"):
            y_got = kq.planar_int8_gather_seg(
                hd, wd2, sd2, tmap, counts, tile_rows=16, mode=mode
            )
            mx.eval(y_got)
            assert y_got.shape == (rows, n_out) and y_got.dtype == dtype
            tol = (
                3.5e-2 if mode == "w8a8" else (2.5e-2 if dtype == mx.bfloat16 else 6e-3)
            )
            assert _rel_err(y_got, y_ref) < tol, (mode, dtype)


@pytest.mark.parametrize("n_experts", [1, 8, 256, 512, 600])
@pytest.mark.parametrize("tile_rows", [16, 32, 64, 128])
@pytest.mark.parametrize("t,top_k", [(0, 4), (1, 1), (16, 8), (45, 3)])
def test_moe_pack_tiles_invariants(n_experts, tile_rows, t, top_k):
    """Covers single-pass GPU kernel (E <= 512), E > 512 fallback, CPU path,
    empty T=0, out-of-range expert clamp, and full bijection/tile invariants."""
    rng = np.random.default_rng(2001 + n_experts + tile_rows + t)
    p = t * top_k
    idx_np = (
        rng.integers(0, n_experts + 3, size=(t, top_k), dtype=np.uint32)
        if p > 0
        else np.zeros((0, top_k), dtype=np.uint32)
    )
    dt = mx.int32 if (tile_rows == 32 and n_experts == 8) else mx.uint32
    idx = mx.array(idx_np).astype(dt)
    mx.eval(idx)

    tmap, counts, x_rows, inv_order = kq.moe_pack_tiles(
        idx, n_experts, tile_rows=tile_rows
    )
    mx.eval(tmap, counts, x_rows, inv_order)

    assert tmap.dtype == mx.uint32 and tmap.ndim == 2 and tmap.shape[1] == 3
    assert counts.shape == (1,) and counts.dtype == mx.uint32
    assert x_rows.shape == (p,) and x_rows.dtype == mx.uint32
    assert inv_order.shape == (p,) and inv_order.dtype == mx.uint32

    n_tiles = int(counts[0].item())
    assert n_tiles <= tmap.shape[0]
    if p == 0:
        assert n_tiles == 0
        return

    inv_np = np.array(inv_order)
    xr_np = np.array(x_rows)
    map_np = np.array(tmap)[:n_tiles]

    # inv_order is a bijection on [0, p) and maps each slot to its token row.
    assert np.array_equal(np.sort(inv_np), np.arange(p, dtype=np.uint32))
    expected_tok = np.arange(p, dtype=np.uint32) // top_k
    assert np.array_equal(xr_np[inv_np], expected_tok)

    # Tiles partition [0, p) with 0 < len <= tile_rows and matching clamped expert.
    covered = np.full(p, -1, dtype=np.int64)
    for ti in range(n_tiles):
        e_id, r0, ln = int(map_np[ti, 0]), int(map_np[ti, 1]), int(map_np[ti, 2])
        assert 0 <= e_id < n_experts
        assert 0 < ln <= tile_rows
        assert r0 + ln <= p
        assert np.all(covered[r0 : r0 + ln] == -1)
        covered[r0 : r0 + ln] = e_id
    assert np.all(covered >= 0)
    clamped = np.minimum(idx_np.reshape(-1), n_experts - 1)
    assert np.array_equal(covered[inv_np], clamped)


def test_moe_pack_tiles_e2e_direct_replay_cache_zero_and_errors():
    """End-to-end moe_pack_tiles -> seg_glu -> seg -> gather_mix, non-contiguous
    indices, cache_limit=0 eager+compiled, direct fuse_graph replay, and errors."""
    rng = np.random.default_rng(2101)
    e, t, top_k, k_in, n_inter, n_out = 16, 32, 4, 256, 128, 128
    wg, sg = _make_weights(rng, (e, n_inter, k_in), None, mx.float32)
    wu, su = _make_weights(rng, (e, n_inter, k_in), None, mx.float32)
    wd, sd = _make_weights(rng, (e, n_out, n_inter), None, mx.float32)
    x = mx.array((rng.standard_normal((t, k_in)) * 0.3).astype(np.float32)).astype(
        mx.bfloat16
    )
    # Non-contiguous strided view of indices (host layout guard).
    idx_wide = mx.array(rng.integers(0, e, size=(t, top_k * 2), dtype=np.uint32))
    idx = idx_wide[:, ::2]
    sc = mx.array(rng.uniform(0.1, 0.9, size=(t, top_k)).astype(np.float32))
    mx.eval(x, idx_wide, sc)

    def run_moe(x_in, idx_in, sc_in):
        tmap, cnt, xr, inv = kq.moe_pack_tiles(idx_in, e, tile_rows=16)
        h = kq.planar_int8_gather_seg_glu(
            x_in, wg, sg, wu, su, tmap, cnt, tile_rows=16, x_rows=xr, mode="w8a16"
        )
        ys = kq.planar_int8_gather_seg(h, wd, sd, tmap, cnt, tile_rows=16, mode="w8a16")
        if hasattr(kq, "gather_mix") and mx.default_device() == mx.gpu:
            return kq.gather_mix(ys, inv, sc_in)
        yt = ys[inv].reshape(t, top_k, n_out)
        return (yt * sc_in[..., None].astype(yt.dtype)).sum(axis=1)

    got = run_moe(x, idx, sc)
    mx.eval(got)

    wg_f, wu_f, wd_f = _ref_dequant(wg, sg), _ref_dequant(wu, su), _ref_dequant(wd, sd)
    x_f = np.array(x.astype(mx.float32))
    idx_np = np.array(idx)
    sc_np = np.array(sc)
    ref = np.zeros((t, n_out), dtype=np.float32)
    for ti in range(t):
        for si in range(top_k):
            ei = int(idx_np[ti, si])
            hv = _ref_act_glu(x_f[ti] @ wg_f[ei].T, x_f[ti] @ wu_f[ei].T, "silu")
            ref[ti] += sc_np[ti, si] * (hv @ wd_f[ei].T)
    assert _rel_err(got, ref) < 2.5e-2

    # cache_limit=0 eager + compiled.
    prev = mx.set_cache_limit(0)
    try:
        comp = mx.compile(run_moe)
        for _ in range(3):
            e_out = run_moe(x, idx, sc)
            c_out = comp(x, idx, sc)
            mx.eval(e_out, c_out)
            assert _rel_err(e_out, ref) < 2.5e-2
            assert _rel_err(c_out, ref) < 2.5e-2
    finally:
        mx.set_cache_limit(prev)

    # Direct fuse_graph replay on GPU (checks direct_listed allowlist).
    if mx.default_device() == mx.gpu and not os.environ.get("KQUANT_FORCE_CPU"):
        was_ec = kq.env_cache(True)
        handle = None
        try:
            idx_c = mx.contiguous(idx)
            mx.eval(idx_c)
            y_rec = run_moe(x, idx_c, sc)
            handle = kq.fuse_graph([x, idx_c, sc], [y_rec], direct=True)
            for step in range(4):
                x2 = mx.array(
                    (rng.standard_normal((t, k_in)) * 0.3).astype(np.float32)
                ).astype(mx.bfloat16)
                idx2 = mx.array(rng.integers(0, e, size=(t, top_k), dtype=np.uint32))
                mx.eval(x2, idx2)
                out_f = kq.fused_call(handle, [x2, idx2, sc])[0]
                out_r = run_moe(x2, idx2, sc)
                mx.eval(out_f, out_r)
                assert _rel_err(out_f, np.array(out_r.astype(mx.float32))) < 1e-4, step
            info = kq.fused_direct_info(handle)
            assert info["state"] == "replay", info
            assert info["replays"] >= 1, info
        finally:
            if handle is not None:
                kq.fuse_release(handle)
            kq.env_cache(was_ec)

    # Validation errors.
    with pytest.raises(ValueError):
        kq.moe_pack_tiles(mx.zeros((8,), dtype=mx.uint32), 16, tile_rows=16)
    with pytest.raises(ValueError):
        kq.moe_pack_tiles(mx.zeros((4, 2), dtype=mx.float32), 16, tile_rows=16)
    with pytest.raises(ValueError):
        kq.moe_pack_tiles(mx.zeros((4, 2), dtype=mx.uint32), 0, tile_rows=16)
    with pytest.raises(ValueError):
        kq.moe_pack_tiles(mx.zeros((4, 2), dtype=mx.uint32), 16, tile_rows=24)


def test_planar_int8_seg_w8a16_host_guards():
    """Host alignment and contiguity guards on tile_rows=16 W8A16 seg_glu and
    seg (unaligned 2-byte offset x, strided x, strided x_rows, unaligned wg)."""
    rng = np.random.default_rng(2203)
    e, t, top_k, k_in, n_inter = 8, 24, 3, 256, 128
    rows = t * top_k
    # Create unaligned 1-byte/2-byte offset views via leading slice.
    wg_raw = mx.array(
        rng.integers(-64, 64, size=(e * n_inter * k_in + 1,), dtype=np.int8)
    )
    wg_unaligned = wg_raw[1:].reshape(e, n_inter, k_in)
    sg = mx.array(rng.uniform(0.01, 0.05, size=(e, n_inter)).astype(np.float32))
    wu, su = _make_weights(rng, (e, n_inter, k_in), None, mx.float32)

    x_buf = mx.array(
        (rng.standard_normal((t * k_in + 3,)) * 0.3).astype(np.float32)
    ).astype(mx.bfloat16)
    # 3 elements = 6 bytes offset -> fails 16-byte int4 alignment guard.
    x_unaligned = x_buf[3:].reshape(t, k_in)
    # Strided non-contiguous x and x_rows.
    x_strided = mx.array(
        (rng.standard_normal((t, k_in * 2)) * 0.3).astype(np.float32)
    ).astype(mx.bfloat16)[:, ::2]
    idx = mx.array(rng.integers(0, e, size=(t, top_k), dtype=np.uint32))
    tmap, cnt, xr, _ = kq.moe_pack_tiles(idx, e, tile_rows=16)
    xr_strided = mx.stack([xr, xr], axis=1)[:, 0]
    mx.eval(wg_raw, sg, wu, su, x_buf, x_strided, tmap, cnt, xr, xr_strided)

    # Reference via clean contiguous tensors.
    wg_c = mx.contiguous(wg_unaligned)
    x_c = mx.contiguous(x_unaligned)
    xs_c = mx.contiguous(x_strided)
    mx.eval(wg_c, x_c, xs_c)
    ref_u = kq.planar_int8_gather_seg_glu(
        x_c, wg_c, sg, wu, su, tmap, cnt, tile_rows=16, x_rows=xr, mode="w8a16"
    )
    ref_s = kq.planar_int8_gather_seg_glu(
        xs_c, wg_c, sg, wu, su, tmap, cnt, tile_rows=16, x_rows=xr, mode="w8a16"
    )
    got_u = kq.planar_int8_gather_seg_glu(
        x_unaligned,
        wg_unaligned,
        sg,
        wu,
        su,
        tmap,
        cnt,
        tile_rows=16,
        x_rows=xr_strided,
        mode="w8a16",
    )
    got_s = kq.planar_int8_gather_seg_glu(
        x_strided,
        wg_unaligned,
        sg,
        wu,
        su,
        tmap,
        cnt,
        tile_rows=16,
        x_rows=xr_strided,
        mode="w8a16",
    )
    # Also exercise planar_int8_gather_seg W8A16 tile_rows=16 with directly
    # unaligned x_sorted (without x_rows take, hitting eval_gpu's align guard).
    x_sbuf = mx.array(
        (rng.standard_normal((rows * k_in + 3,)) * 0.3).astype(np.float32)
    ).astype(mx.bfloat16)
    x_s_unaligned = x_sbuf[3:].reshape(rows, k_in)
    x_s_c = mx.contiguous(x_s_unaligned)
    mx.eval(x_sbuf, x_s_c)
    ref_seg = kq.planar_int8_gather_seg(
        x_s_c, wg_c, sg, tmap, cnt, tile_rows=16, mode="w8a16"
    )
    got_seg = kq.planar_int8_gather_seg(
        x_s_unaligned, wg_unaligned, sg, tmap, cnt, tile_rows=16, mode="w8a16"
    )
    mx.eval(ref_u, ref_s, got_u, got_s, ref_seg, got_seg)
    assert got_u.shape == (rows, n_inter)
    assert _rel_err(got_u, np.array(ref_u.astype(mx.float32))) < 2e-2
    assert _rel_err(got_s, np.array(ref_s.astype(mx.float32))) < 2e-2
    assert _rel_err(got_seg, np.array(ref_seg.astype(mx.float32))) < 2e-2


def _ref_relu2(y: np.ndarray, limit: float) -> np.ndarray:
    yf = y.astype(np.float32)
    if limit > 0.0:
        yf = np.tanh(yf / limit) * limit
    yf = np.maximum(yf, 0.0)
    return yf * yf


@pytest.mark.parametrize(
    "m,mode",
    [
        (1, "auto"),
        (1, "w8a16"),
        (4, "auto"),
        (8, "auto"),
        (16, "w8a16"),
        (17, "auto"),
        (65, "w8a8"),
        (65, "w8a16"),
        (130, "auto"),
        (4, "qmv"),
    ],
)
@pytest.mark.parametrize("group_size", [None, 32])
@pytest.mark.parametrize("act_dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("limit", [0.0, 16.0])
def test_planar_int8_matmul_relu2_limit(m, mode, group_size, act_dtype, limit):
    rng = np.random.default_rng(707 + m + (group_size or 0))
    n, k = 64, 128
    w8, ws = _make_weights(rng, (n, k), group_size, mx.float32)
    x_np = rng.standard_normal((1, m, k)).astype(np.float32) * 0.4
    x = mx.array(x_np).astype(act_dtype)
    mx.eval(x)

    raw = kq.planar_int8_matmul(x, w8, ws, mode=mode)
    got = kq.planar_int8_matmul(x, w8, ws, mode=mode, relu2_limit=limit)
    mx.eval(raw, got)
    assert got.dtype == act_dtype
    assert got.shape == (1, m, n)
    ref = _ref_relu2(np.array(raw.astype(mx.float32)), limit)
    if act_dtype == mx.bfloat16:
        tol = 3e-2
    elif act_dtype == mx.float16:
        tol = 5e-3
    else:
        tol = 1e-4
    assert _rel_err(got, ref) < tol


def test_planar_int8_matmul_relu2_limit_validation():
    import subprocess
    import sys

    rng = np.random.default_rng(708)
    w8, ws = _make_weights(rng, (32, 32), None, mx.float32)
    x = mx.zeros((1, 32), dtype=mx.bfloat16)
    for bad in (-1.0, -0.01, float("-inf"), float("nan"), float("inf"), 1e-42):
        with pytest.raises(ValueError, match="relu2_limit"):
            kq.planar_int8_matmul(x, w8, ws, relu2_limit=bad)

    # -0.0 canonicalizes to 0.0; check w8a16 m > 128, fp16/bf16 scales, and CPU stream.
    n, k = 64, 128
    w_big, ws_h = _make_weights(rng, (n, k), 32, mx.float16)
    _, ws_b = _make_weights(rng, (n, k), 32, mx.bfloat16)
    x_big = mx.array(rng.standard_normal((1, 130, k)).astype(np.float32) * 0.4).astype(
        mx.bfloat16
    )
    mx.eval(x_big)
    for ws_t in (ws_h, ws_b):
        raw = kq.planar_int8_matmul(x_big, w_big, ws_t, mode="w8a16")
        got = kq.planar_int8_matmul(x_big, w_big, ws_t, mode="w8a16", relu2_limit=16.0)
        mx.eval(raw, got)
        ref = _ref_relu2(np.array(raw.astype(mx.float32)), 16.0)
        assert _rel_err(got, ref) < 3e-2
    y_pos = kq.planar_int8_matmul(x_big[:, :1, :], w_big, ws_h, relu2_limit=0.0)
    y_neg = kq.planar_int8_matmul(x_big[:, :1, :], w_big, ws_h, relu2_limit=-0.0)
    mx.eval(y_pos, y_neg)
    assert mx.array_equal(y_pos, y_neg).item()

    raw_c = kq.planar_int8_matmul(x_big[:, :4, :], w_big, ws_h, stream=mx.cpu)
    got_c = kq.planar_int8_matmul(
        x_big[:, :4, :], w_big, ws_h, relu2_limit=16.0, stream=mx.cpu
    )
    mx.eval(raw_c, got_c)
    assert _rel_err(got_c, _ref_relu2(np.array(raw_c.astype(mx.float32)), 16.0)) < 3e-2

    # mode="w8a8" with per-channel K > kMaxGroupLen (133120) falls back to w8a16.
    w_long, ws_long = _make_weights(rng, (32, 133152), None, mx.float32)
    x_long = mx.array(
        rng.standard_normal((1, 4, 133152)).astype(np.float32) * 0.05
    ).astype(mx.bfloat16)
    mx.eval(x_long)
    raw_l = kq.planar_int8_matmul(x_long, w_long, ws_long, mode="w8a8")
    got_l = kq.planar_int8_matmul(
        x_long, w_long, ws_long, mode="w8a8", relu2_limit=16.0
    )
    mx.eval(raw_l, got_l)
    assert _rel_err(got_l, _ref_relu2(np.array(raw_l.astype(mx.float32)), 16.0)) < 3e-2

    if mx.default_device() == mx.gpu and not os.environ.get("KQUANT_FORCE_CPU"):
        env = dict(os.environ, KQ_DISABLE_NAX="1")
        code = (
            "import mlx.core as mx, mlx_kquant as kq, numpy as np\n"
            "r = np.random.default_rng(709)\n"
            "w = mx.array(r.integers(-64, 64, (64, 128), dtype=np.int8))\n"
            "s = mx.full((64,), 0.01, dtype=mx.float32)\n"
            "x = mx.array(r.standard_normal((1, 8, 128)).astype(np.float32) * 0.3)\n"
            "xh = x.astype(mx.bfloat16)\n"
            "for xi in (xh, x):\n"
            "  a = kq.planar_int8_matmul(xi, w, s)\n"
            "  b = kq.planar_int8_matmul(xi, w, s, relu2_limit=16.0)\n"
            "  mx.eval(a, b)\n"
            "  af = np.array(a.astype(mx.float32))\n"
            "  ref = np.maximum(np.tanh(af / 16.0) * 16.0, 0.0) ** 2\n"
            "  bf = np.array(b.astype(mx.float32))\n"
            "  assert np.max(np.abs(bf - ref)) <= 0.05 * max(1.0, float(np.max(ref)))\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
