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
