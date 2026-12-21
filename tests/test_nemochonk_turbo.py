"""Tests for NemoChonk turbo ops: gdp_chunk_nax, QSA MQA NAX, relu2 epilogue,
H=8 DSA indexer, and convert_int8 --keep-codecs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

FORCE_CPU = bool(os.environ.get("KQUANT_FORCE_CPU"))

requires_nax_or_cpu = pytest.mark.skipif(
    not FORCE_CPU and mx.metal.is_available() and not kq.nax_available(),
    reason="gdp_chunk_nax Metal kernel requires tensor-op (NAX) hardware.",
)


def _np_gdp_ref(
    xq,
    xk,
    xv,
    conv_in,
    conv_w,
    alpha,
    dt_bias,
    ssm_a,
    b_logit,
    gate,
    state_in,
    ssm_norm,
    *,
    decay_min: float,
    q_scale: float,
    l2_eps: float,
    norm_eps: float,
):
    xq_f = np.array(xq.astype(mx.float32))
    xk_f = np.array(xk.astype(mx.float32))
    xv_f = np.array(xv.astype(mx.float32))
    ci_f = np.array(conv_in.astype(mx.float32))
    cw_f = np.array(conv_w.astype(mx.float32))
    al_f = np.array(alpha.astype(mx.float32))
    dt_f = np.array(dt_bias.astype(mx.float32))
    sa_f = np.array(ssm_a.astype(mx.float32))
    bl_f = np.array(b_logit.astype(mx.float32))
    gt_f = np.array(gate.astype(mx.float32))
    st = np.array(state_in.astype(mx.float32)).copy()
    nw_f = np.array(ssm_norm.astype(mx.float32))

    B, T, _ = xq_f.shape
    H = al_f.shape[2]
    DK, DV, R = 128, 64, 3
    qkv = np.concatenate([xq_f, xk_f, xv_f], axis=-1)
    padded = np.concatenate([ci_f, qkv], axis=1)
    conv_out = padded[:, -3:, :]

    mixed = np.zeros_like(qkv)
    for t in range(T):
        acc = np.zeros((B, qkv.shape[-1]), dtype=np.float32)
        for j in range(4):
            acc += padded[:, t + j, :] * cw_f[:, j][None, :]
        mixed[:, t, :] = acc / (1.0 + np.exp(-acc))

    Cq, Ck = H * DK, R * H * DK
    q = mixed[:, :, :Cq].reshape(B, T, H, DK)
    k = mixed[:, :, Cq : Cq + Ck].reshape(B, T, R, H, DK)
    v = mixed[:, :, Cq + Ck :].reshape(B, T, R, H, DV)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + l2_eps) * q_scale
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + l2_eps)

    y = np.zeros((B, T, H, DV), dtype=np.float32)
    for b in range(B):
        for t in range(T):
            for h in range(H):
                av = al_f[b, t, h] + dt_f[h]
                sp = av if av > 20.0 else np.log(1.0 + np.exp(av))
                lg = sp * sa_f[h]
                if decay_min < 0.0:
                    lg = np.clip(lg, decay_min, 0.0)
                st[b, h] *= np.exp(lg)
                for u in range(R):
                    bv = bl_f[b, t, u * H + h]
                    beta = 1.0 / (1.0 + np.exp(-bv))
                    ku = k[b, t, u, h]
                    vu = v[b, t, u, h]
                    kv_mem = st[b, h] @ ku
                    st[b, h] += np.outer((vu - kv_mem) * beta, ku)
                o = st[b, h] @ q[b, t, h]
                g = gt_f[b, t, h * DV : (h + 1) * DV]
                o = o * (g / (1.0 + np.exp(-g)))
                inv = 1.0 / np.sqrt(np.mean(o * o) + norm_eps)
                y[b, t, h] = o * inv * nw_f[h * DV : (h + 1) * DV]
    return y, conv_out, st


@requires_nax_or_cpu
@pytest.mark.parametrize(
    ("B", "T", "H", "dtype"),
    [
        (1, 1, 8, mx.bfloat16),
        (1, 8, 8, mx.float16),
        (1, 21, 8, mx.bfloat16),
        (2, 43, 8, mx.float16),
        (1, 65, 24, mx.bfloat16),
    ],
)
def test_gdp_chunk_nax_parity(B, T, H, dtype):
    DK, DV, R, KW = 128, 64, 3, 4
    c_all = H * DK + R * H * (DK + DV)
    mx.random.seed(13 + T + H)
    xq = mx.random.normal((B, T, H * DK)).astype(dtype) * 0.15
    xk = mx.random.normal((B, T, R * H * DK)).astype(dtype) * 0.15
    xv = mx.random.normal((B, T, R * H * DV)).astype(dtype) * 0.15
    cs = mx.random.normal((B, KW - 1, c_all)).astype(dtype) * 0.15
    cw = mx.random.normal((c_all, KW)).astype(dtype) * 0.15
    al = mx.random.normal((B, T, H)).astype(dtype) * 0.2
    dt = mx.zeros((H,), dtype=mx.float32)
    sa = -mx.ones((H,), dtype=mx.float32) * 0.5
    bl = mx.random.normal((B, T, R * H)).astype(dtype) * 0.2
    gt = mx.random.normal((B, T, H * DV)).astype(dtype) * 0.2
    ss = mx.random.normal((B, H, DV, DK)).astype(mx.float32) * 0.1
    nw = mx.random.normal((H * DV,)).astype(dtype) * 0.5 + 1.0
    mx.eval(xq, xk, xv, cs, cw, al, dt, sa, bl, gt, ss, nw)

    y, co, so = kq.gdp_chunk_nax(
        xq,
        xk,
        xv,
        cs,
        cw,
        al,
        dt,
        sa,
        bl,
        gt,
        ss,
        nw,
        decay_min=-20.0,
        q_scale=DK**-0.5,
        l2_eps=1e-6,
        norm_eps=1e-6,
    )
    mx.eval(y, co, so)
    yr, cr, sr = _np_gdp_ref(
        xq,
        xk,
        xv,
        cs,
        cw,
        al,
        dt,
        sa,
        bl,
        gt,
        ss,
        nw,
        decay_min=-20.0,
        q_scale=DK**-0.5,
        l2_eps=1e-6,
        norm_eps=1e-6,
    )
    assert float(np.max(np.abs(np.array(co.astype(mx.float32)) - cr))) == 0.0
    assert float(np.max(np.abs(np.array(so) - sr))) < 5e-4
    got_y = np.array(y.astype(mx.float32))
    if dtype == mx.bfloat16:
        np.testing.assert_allclose(got_y, yr, atol=2e-2, rtol=1e-2)
        assert float(np.mean(np.abs(got_y - yr))) < 3e-3
    else:
        np.testing.assert_allclose(got_y, yr, atol=2e-2, rtol=5e-3)
        assert float(np.mean(np.abs(got_y - yr))) < 1e-3


def _make_gdp_inputs(B, T, H, dtype, seed=13):
    DK, DV, R, KW = 128, 64, 3, 4
    c_all = H * DK + R * H * (DK + DV)
    mx.random.seed(seed)
    xq = mx.random.normal((B, T, H * DK)).astype(dtype) * 0.15
    xk = mx.random.normal((B, T, R * H * DK)).astype(dtype) * 0.15
    xv = mx.random.normal((B, T, R * H * DV)).astype(dtype) * 0.15
    cs = mx.random.normal((B, KW - 1, c_all)).astype(dtype) * 0.15
    cw = mx.random.normal((c_all, KW)).astype(dtype) * 0.15
    al = mx.random.normal((B, T, H)).astype(dtype) * 0.2
    dt = mx.zeros((H,), dtype=mx.float32)
    sa = -mx.ones((H,), dtype=mx.float32) * 0.5
    bl = mx.random.normal((B, T, R * H)).astype(dtype) * 0.2
    gt = mx.random.normal((B, T, H * DV)).astype(dtype) * 0.2
    ss = mx.random.normal((B, H, DV, DK)).astype(mx.float32) * 0.1
    nw = mx.random.normal((H * DV,)).astype(dtype) * 0.5 + 1.0
    mx.eval(xq, xk, xv, cs, cw, al, dt, sa, bl, gt, ss, nw)
    return (xq, xk, xv, cs, cw, al, dt, sa, bl, gt, ss, nw)


@requires_nax_or_cpu
def test_gdp_chunk_nax_cache_limit_zero_and_compile():
    if FORCE_CPU or not mx.metal.is_available():
        pytest.skip("cache-limit encoder race check targets Metal.")
    args = _make_gdp_inputs(1, 25, 8, mx.bfloat16, seed=77)
    kw = dict(decay_min=-20.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-6)
    yr, cr, sr = _np_gdp_ref(*args, **kw)
    compiled = mx.compile(lambda *xs: kq.gdp_chunk_nax(*xs, **kw))
    prev = mx.set_cache_limit(0)
    try:
        for _ in range(3):
            for fn in (lambda *xs: kq.gdp_chunk_nax(*xs, **kw), compiled):
                y, co, so = fn(*args)
                mx.eval(y, co, so)
                co_f = np.array(co.astype(mx.float32))
                assert float(np.max(np.abs(co_f - cr))) == 0.0
                assert float(np.max(np.abs(np.array(so) - sr))) < 5e-4
                got_y = np.array(y.astype(mx.float32))
                np.testing.assert_allclose(got_y, yr, atol=3e-2, rtol=1e-2)
                assert float(np.mean(np.abs(got_y - yr))) < 3e-3
    finally:
        mx.set_cache_limit(prev)


@requires_nax_or_cpu
def test_gdp_chunk_nax_non_contiguous_and_chunked():
    B, T, H = 2, 50, 8
    args = _make_gdp_inputs(B, T, H, mx.bfloat16, seed=91)
    kw = dict(decay_min=-20.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-6)
    xq, xk, xv, cs, cw, al, dt, sa, bl, gt, ss, nw = args

    # Non-contiguous transposed/sliced inputs match contiguous single call.
    def _nc(a):
        if a.ndim == 3:
            return mx.transpose(mx.transpose(a, (1, 0, 2)), (1, 0, 2))
        if a.ndim == 2:
            return a.T.T
        if a.ndim == 4:
            return mx.transpose(mx.transpose(a, (0, 2, 1, 3)), (0, 2, 1, 3))
        return mx.concatenate([a, a], axis=0)[: a.shape[0]]

    y_full, co_full, so_full = kq.gdp_chunk_nax(*args, **kw)
    y_nc, co_nc, so_nc = kq.gdp_chunk_nax(*(_nc(a) for a in args), **kw)
    mx.eval(y_full, co_full, so_full, y_nc, co_nc, so_nc)
    np.testing.assert_allclose(
        np.array(y_nc.astype(mx.float32)),
        np.array(y_full.astype(mx.float32)),
        atol=1e-6,
        rtol=1e-6,
    )
    assert mx.array_equal(co_nc, co_full).item()
    assert mx.array_equal(so_nc, so_full).item()

    # Chunked carry across [2, 23, 25] (including T < 3) matches single T=50 call.
    cur_c, cur_s = cs, ss
    ys = []
    pos = 0
    for seg in (2, 23, 25):
        ys_i, cur_c, cur_s = kq.gdp_chunk_nax(
            xq[:, pos : pos + seg, :],
            xk[:, pos : pos + seg, :],
            xv[:, pos : pos + seg, :],
            cur_c,
            cw,
            al[:, pos : pos + seg, :],
            dt,
            sa,
            bl[:, pos : pos + seg, :],
            gt[:, pos : pos + seg, :],
            cur_s,
            nw,
            **kw,
        )
        mx.eval(ys_i, cur_c, cur_s)
        ys.append(ys_i)
        pos += seg
    y_cat = mx.concatenate(ys, axis=1)
    assert float(np.max(np.abs(np.array((cur_c - co_full).astype(mx.float32))))) == 0.0
    assert float(np.max(np.abs(np.array(cur_s - so_full)))) < 5e-4
    np.testing.assert_allclose(
        np.array(y_cat.astype(mx.float32)),
        np.array(y_full.astype(mx.float32)),
        atol=3e-2,
        rtol=2e-2,
    )


def test_gdp_chunk_nax_cpu_fp32():
    args = _make_gdp_inputs(1, 23, 4, mx.float32, seed=31)
    kw = dict(decay_min=-20.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-6)
    y, co, so = kq.gdp_chunk_nax(*args, stream=mx.cpu, **kw)
    mx.eval(y, co, so)
    yr, cr, sr = _np_gdp_ref(*args, **kw)
    assert float(np.max(np.abs(np.array(co) - cr))) == 0.0
    assert float(np.max(np.abs(np.array(so) - sr))) < 1e-5
    np.testing.assert_allclose(np.array(y), yr, atol=1e-5, rtol=1e-5)


def test_gdp_chunk_nax_guards():
    B, T, H, DK, DV, R, KW = 1, 4, 2, 128, 64, 3, 4
    c_all = H * DK + R * H * (DK + DV)
    args = dict(
        xq=mx.zeros((B, T, H * DK), dtype=mx.bfloat16),
        xk=mx.zeros((B, T, R * H * DK), dtype=mx.bfloat16),
        xv=mx.zeros((B, T, R * H * DV), dtype=mx.bfloat16),
        conv_in=mx.zeros((B, KW - 1, c_all), dtype=mx.bfloat16),
        conv_w=mx.zeros((c_all, KW), dtype=mx.bfloat16),
        alpha=mx.zeros((B, T, H), dtype=mx.bfloat16),
        dt_bias=mx.zeros((H,), dtype=mx.float32),
        ssm_a=mx.zeros((H,), dtype=mx.float32),
        b_logit=mx.zeros((B, T, R * H), dtype=mx.bfloat16),
        gate=mx.zeros((B, T, H * DV), dtype=mx.bfloat16),
        state_in=mx.zeros((B, H, DV, DK), dtype=mx.float32),
        ssm_norm=mx.ones((H * DV,), dtype=mx.bfloat16),
        decay_min=-20.0,
        q_scale=DK**-0.5,
        l2_eps=1e-6,
        norm_eps=1e-6,
    )
    bad_cases = [
        {"xq": mx.zeros((B, T, H * 64), dtype=mx.bfloat16)},
        {"conv_in": mx.zeros((B, 2, c_all), dtype=mx.bfloat16)},
        {"conv_w": mx.zeros((c_all, 3), dtype=mx.bfloat16)},
        {"ssm_norm": mx.ones((DV,), dtype=mx.bfloat16)},
        {"dt_bias": mx.zeros((H + 1,), dtype=mx.float32)},
        {"state_in": mx.zeros((B, H, DV, 64), dtype=mx.float32)},
        {"xq": mx.zeros((B, T, H * DK), dtype=mx.int32)},
        {"decay_min": float("nan")},
        {"q_scale": float("inf")},
        {"l2_eps": 0.0},
        {"l2_eps": -1e-6},
        {"norm_eps": 0.0},
        {"norm_eps": float("nan")},
    ]
    for patch in bad_cases:
        cur = dict(args)
        cur.update(patch)
        with pytest.raises(ValueError):
            kq.gdp_chunk_nax(**cur)


@pytest.mark.parametrize(
    (
        "H",
        "Hkv",
        "B",
        "L",
        "pr",
        "tail",
        "causal",
        "dtype",
        "idtype",
        "n_pages",
        "bl",
        "tl",
        "sentinels",
        "empty_len",
    ),
    [
        (16, 1, 1, 32, 1, False, True, mx.bfloat16, mx.int32, 8, 64, 0, False, False),
        (32, 1, 1, 16, 1, False, True, mx.float16, mx.uint32, 8, 64, 0, False, False),
        (32, 2, 2, 16, 4, True, False, mx.bfloat16, mx.int32, 8, 64, 8, False, False),
        (8, 1, 1, 16, 1, False, True, mx.bfloat16, mx.int32, 8, 64, 0, False, False),
        # Multi-block online softmax (blk > 0) with negative sentinels.
        (16, 1, 1, 32, 1, False, True, mx.bfloat16, mx.int32, 48, 192, 0, True, False),
        # Multi-block + non-zero tail page (key_end % pr != 0) + sentinels.
        (16, 1, 2, 16, 4, True, False, mx.float16, mx.int32, 12, 192, 7, True, False),
        # Causal tail page crossing boundary.
        (16, 1, 2, 16, 4, True, True, mx.bfloat16, mx.int32, 10, 128, 7, True, False),
        # Multi-chunk batch loop (B > 4).
        (16, 1, 5, 16, 4, True, False, mx.bfloat16, mx.int32, 10, 128, 5, False, False),
        # Host guard boundary: B * (H // 16) * L == 31 (< 32).
        (16, 1, 1, 31, 1, False, True, mx.bfloat16, mx.int32, 8, 64, 0, False, False),
        # total_slots == 0 (len == 0).
        (16, 1, 1, 32, 1, False, True, mx.bfloat16, mx.int32, 8, 64, 0, False, True),
    ],
)
def test_qsa_sparse_mqa_nax_and_fallback(
    H,
    Hkv,
    B,
    L,
    pr,
    tail,
    causal,
    dtype,
    idtype,
    n_pages,
    bl,
    tl,
    sentinels,
    empty_len,
):
    D = 256
    cap = bl + tl
    bls_list = [0 if empty_len else bl] * B
    lens = [0 if empty_len else cap] * B
    mx.random.seed(99 + H + B + n_pages + L)
    q = mx.random.normal((B, H, L, D)).astype(dtype) * 0.2
    kbs = [mx.random.normal((1, Hkv, bl, D)).astype(dtype) * 0.2 for _ in range(B)]
    vbs = [mx.random.normal((1, Hkv, bl, D)).astype(dtype) * 0.2 for _ in range(B)]
    kts = [mx.random.normal((1, Hkv, tl, D)).astype(dtype) * 0.2 for _ in range(B)]
    vts = [mx.random.normal((1, Hkv, tl, D)).astype(dtype) * 0.2 for _ in range(B)]
    full_pages = max(1, cap // pr)
    pg_np = np.zeros((B, L, n_pages), dtype=np.int64)
    for b in range(B):
        for qi in range(L):
            vis_pages = max(1, (cap - L + qi + 1) // pr) if causal else full_pages
            pg_np[b, qi, :] = (np.arange(n_pages) * 3 + qi + b) % vis_pages
            if sentinels:
                pg_np[b, qi, ::5] = -1
    pages = mx.array(pg_np, dtype=idtype)
    mx.eval(q, *kbs, *vbs, *kts, *vts, pages)

    scale = D**-0.5
    out = kq.qsa_batch_sparse_attend(
        q,
        kbs,
        kts,
        vbs,
        vts,
        bls_list,
        lens,
        pages,
        scale,
        page_rows=pr,
        tail_page=tail,
        causal=causal,
    )
    mx.eval(out)
    # Compare against simple float32 numpy reference.
    qf = np.array(q.astype(mx.float32))
    out_np = np.array(out.astype(mx.float32))
    g = H // Hkv
    for b in range(B):
        kf = np.concatenate(
            [np.array(kbs[b].astype(mx.float32)), np.array(kts[b].astype(mx.float32))],
            axis=2,
        )[0]
        vf = np.concatenate(
            [np.array(vbs[b].astype(mx.float32)), np.array(vts[b].astype(mx.float32))],
            axis=2,
        )[0]
        pg = np.array(pages[b])
        for qi in range(L):
            key_end = (lens[b] - L + qi + 1) if causal else lens[b]
            pgs = [int(p) for p in pg[qi] if int(p) >= 0]
            if tail and key_end > 0 and (key_end % pr != 0):
                pgs.append(key_end // pr)
            idxs = []
            for p in pgs:
                p0 = p * pr
                for r in range(pr):
                    if p0 + r < key_end:
                        idxs.append(p0 + r)
            for h in range(H):
                if not idxs:
                    ref = np.zeros((D,), dtype=np.float32)
                else:
                    kh = kf[h // g, idxs, :]
                    vh = vf[h // g, idxs, :]
                    sc = (kh @ qf[b, h, qi]) * scale
                    sc = np.exp(sc - np.max(sc))
                    sc /= np.sum(sc)
                    ref = sc @ vh
                tol = 5e-3 if dtype == mx.bfloat16 else 2e-3
                assert np.max(np.abs(out_np[b, h, qi] - ref)) < tol


def test_qsa_sparse_mqa_f32q_all_sentinels_and_env_toggle():
    B, H, Hkv, L, D, bl, pr = 1, 16, 1, 32, 256, 64, 1
    mx.random.seed(123)
    q_f32 = mx.random.normal((B, H, L, D)).astype(mx.float32) * 0.2
    kb = mx.random.normal((1, Hkv, bl, D)).astype(mx.bfloat16) * 0.2
    vb = mx.random.normal((1, Hkv, bl, D)).astype(mx.bfloat16) * 0.2
    kt = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    vt = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    pages_neg = mx.full((B, L, 8), -1, dtype=mx.int32)
    mx.eval(q_f32, kb, vb, kt, vt, pages_neg)

    out_neg = kq.qsa_batch_sparse_attend(
        q_f32,
        [kb],
        [kt],
        [vb],
        [vt],
        [bl],
        [bl],
        pages_neg,
        D**-0.5,
        page_rows=pr,
        tail_page=False,
        causal=True,
    )
    mx.eval(out_neg)
    assert out_neg.dtype == mx.float32
    assert float(mx.max(mx.abs(out_neg)).item()) == 0.0

    if not FORCE_CPU and mx.metal.is_available() and kq.nax_available():
        env = dict(os.environ, KQ_QSA_MQA_NAX="0")
        code = (
            "import mlx.core as mx, mlx_kquant as kq, numpy as np\n"
            "B, H, Hkv, L, D, bl = 1, 16, 1, 32, 256, 64\n"
            "mx.random.seed(5)\n"
            "q = mx.random.normal((B, H, L, D)).astype(mx.bfloat16) * 0.2\n"
            "kb = mx.random.normal((1, Hkv, bl, D)).astype(mx.bfloat16) * 0.2\n"
            "vb = mx.random.normal((1, Hkv, bl, D)).astype(mx.bfloat16) * 0.2\n"
            "kt = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)\n"
            "vt = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)\n"
            "pg = mx.array(np.tile(np.arange(8, dtype=np.int32), (B, L, 1)))\n"
            "mx.eval(q, kb, vb, kt, vt, pg)\n"
            "out = kq.qsa_batch_sparse_attend(\n"
            "    q, [kb], [kt], [vb], [vt], [bl], [bl], pg, D**-0.5,\n"
            "    page_rows=1, tail_page=False, causal=True)\n"
            "mx.eval(out)\n"
            "qf = np.array(q.astype(mx.float32))\n"
            "kf = np.array(kb.astype(mx.float32))[0, 0, :8]\n"
            "vf = np.array(vb.astype(mx.float32))[0, 0, :8]\n"
            "of = np.array(out.astype(mx.float32))\n"
            "for qi in range(L):\n"
            "    lim = bl - L + qi + 1\n"
            "    idx = [p for p in range(8) if p < lim]\n"
            "    for h in range(H):\n"
            "        sc = (kf[idx] @ qf[0, h, qi]) * (D**-0.5)\n"
            "        sc = np.exp(sc - np.max(sc)); sc /= np.sum(sc)\n"
            "        assert np.max(np.abs(of[0, h, qi] - sc @ vf[idx])) < 5e-3\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


@pytest.mark.skipif(
    FORCE_CPU or not mx.metal.is_available(),
    reason="gather_qmm_seg relu2 epilogue requires Metal.",
)
@pytest.mark.parametrize("limit", [16.0, 0.0, None])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("use_x_rows", [True, False])
def test_gather_qmm_seg_relu2_limit(limit, dtype, use_x_rows):
    from kqref import synth_wire

    E, N, K, R = 4, 128, 128, 64
    rng = np.random.default_rng(42)
    wire = synth_wire(rng, "mxfp4", 17, E * N * (K // 32))
    wire[:, 0] = rng.integers(121, 128, size=wire.shape[0], dtype=np.uint8)
    w = mx.array(wire.reshape(E, N, (K // 32) * 17))
    sc = mx.zeros((1,), dtype=mx.uint8)
    x = mx.random.normal((R, K)).astype(dtype) * 0.25
    idx = (mx.arange(R, dtype=mx.uint32) % E).astype(mx.uint32)
    order = mx.argsort(idx)
    idx_s = idx[order]
    maps = kq.expert_tile_map(idx_s, E, tile_rows=64)
    x_in = x if use_x_rows else x[order]
    xr = order if use_x_rows else None
    mx.eval(w, sc, x_in, order, idx_s, *maps)

    y_ref = kq.gather_qmm_seg(
        x_in, w, sc, "mxfp4", *maps, tile_rows=64, x_rows=xr, relu2_limit=None
    )
    y_got = kq.gather_qmm_seg(
        x_in, w, sc, "mxfp4", *maps, tile_rows=64, x_rows=xr, relu2_limit=limit
    )
    mx.eval(y_ref, y_got)
    rf = np.array(y_ref.astype(mx.float32))
    if limit is not None:
        if limit > 0.0:
            rf = np.tanh(rf / limit) * limit
        rf = np.maximum(rf, 0.0) ** 2
    gf = np.array(y_got.astype(mx.float32))
    assert float(np.max(np.abs(gf - rf))) < max(0.15, 0.03 * float(np.max(np.abs(rf))))


def test_gather_qmm_seg_relu2_validation_fallback_and_nvfp4():
    from kqref import synth_wire

    from mlx_kquant.codec_geometry import CODEC_GEOMETRY

    E, N, K, R = 4, 128, 128, 64
    rng = np.random.default_rng(43)
    wire = synth_wire(rng, "mxfp4", 17, E * N * (K // 32))
    wire[:, 0] = rng.integers(121, 128, size=wire.shape[0], dtype=np.uint8)
    w = mx.array(wire.reshape(E, N, (K // 32) * 17))
    sc = mx.zeros((1,), dtype=mx.uint8)
    x = mx.random.normal((R, K)).astype(mx.bfloat16) * 0.25
    idx = (mx.arange(R, dtype=mx.uint32) % E).astype(mx.uint32)
    order = mx.argsort(idx)
    maps = kq.expert_tile_map(idx[order], E, tile_rows=64)
    mx.eval(w, sc, x, order, *maps)

    for bad in (-1.0, -0.01, float("-inf"), float("nan"), float("inf"), 1e-42):
        with pytest.raises(ValueError, match="relu2_limit"):
            kq.gather_qmm_seg(x, w, sc, "mxfp4", *maps, relu2_limit=bad)

    if FORCE_CPU or not mx.metal.is_available():
        return

    # -0.0 canonicalizes to 0.0.
    y_pos = kq.gather_qmm_seg(
        x, w, sc, "mxfp4", *maps, tile_rows=64, x_rows=order, relu2_limit=0.0
    )
    y_neg = kq.gather_qmm_seg(
        x, w, sc, "mxfp4", *maps, tile_rows=64, x_rows=order, relu2_limit=-0.0
    )
    mx.eval(y_pos, y_neg)
    assert mx.array_equal(y_pos, y_neg).item()

    # NaN input propagates as NaN instead of clamping to limit^2.
    x_nan = mx.array(np.full((R, K), np.nan, dtype=np.float32)).astype(mx.bfloat16)
    mx.eval(x_nan)
    y_nan = kq.gather_qmm_seg(
        x_nan, w, sc, "mxfp4", *maps, tile_rows=64, x_rows=order, relu2_limit=16.0
    )
    mx.eval(y_nan)
    assert bool(np.all(np.isnan(np.array(y_nan.astype(mx.float32)))))

    # nvfp4 + out_scale combined with relu2_limit.
    bpb, wpb = CODEC_GEOMETRY["nvfp4"][2:]
    w_nv = mx.array(
        synth_wire(rng, "nvfp4", bpb, E * N * (K // wpb)).reshape(
            E, N, (K // wpb) * bpb
        )
    )
    gs_nv = mx.array(rng.uniform(0.5, 1.5, size=(E, 1)).astype(np.float32))
    mx.eval(w_nv, gs_nv)
    r_nv = kq.gather_qmm_seg(
        x,
        w_nv,
        sc,
        "nvfp4",
        *maps,
        tile_rows=64,
        x_rows=order,
        out_scale=gs_nv,
        relu2_limit=None,
    )
    g_nv = kq.gather_qmm_seg(
        x,
        w_nv,
        sc,
        "nvfp4",
        *maps,
        tile_rows=64,
        x_rows=order,
        out_scale=gs_nv,
        relu2_limit=16.0,
    )
    mx.eval(r_nv, g_nv)
    rf = np.array(r_nv.astype(mx.float32))
    ref = np.maximum(np.tanh(rf / 16.0) * 16.0, 0.0) ** 2
    gf = np.array(g_nv.astype(mx.float32))
    assert float(np.max(np.abs(gf - ref))) < max(0.2, 0.03 * float(np.max(np.abs(ref))))

    # ALU / MLX fallback path via KQ_DISABLE_GATHER_SEG_NAX=1 in child process.
    env = dict(os.environ, KQ_DISABLE_GATHER_SEG_NAX="1")
    code = (
        "import mlx.core as mx, mlx_kquant as kq, numpy as np\n"
        "E, N, K, R = 4, 128, 128, 64\n"
        "rng = np.random.default_rng(44)\n"
        "wire = np.zeros((E * N * (K // 32), 17), dtype=np.uint8)\n"
        "wire[:, 0] = 124\n"
        "wire[:, 1:] = rng.integers(0, 256, (wire.shape[0], 16), dtype=np.uint8)\n"
        "w = mx.array(wire.reshape(E, N, (K // 32) * 17))\n"
        "sc = mx.zeros((1,), dtype=mx.uint8)\n"
        "x = mx.random.normal((R, K)).astype(mx.bfloat16) * 0.25\n"
        "idx = (mx.arange(R, dtype=mx.uint32) % E).astype(mx.uint32)\n"
        "order = mx.argsort(idx)\n"
        "maps = kq.expert_tile_map(idx[order], E, tile_rows=64)\n"
        "mx.eval(w, sc, x, order, *maps)\n"
        "raw = kq.gather_qmm_seg(x, w, sc, 'mxfp4', *maps, x_rows=order)\n"
        "got = kq.gather_qmm_seg(\n"
        "    x, w, sc, 'mxfp4', *maps, x_rows=order, relu2_limit=16.0)\n"
        "mx.eval(raw, got)\n"
        "rf = np.array(raw.astype(mx.float32))\n"
        "ref = np.maximum(np.tanh(rf / 16.0) * 16.0, 0.0) ** 2\n"
        "gf = np.array(got.astype(mx.float32))\n"
        "tol = max(0.15, 0.03 * float(np.max(np.abs(ref))))\n"
        "assert float(np.max(np.abs(gf - ref))) < tol\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="DSA indexer decode kernel is Metal-only.",
)
def test_dsa_indexer_h8_decode_and_topk():
    rng = np.random.default_rng(7)
    q = mx.array(rng.standard_normal((1, 8, 4, 128)) * 0.3).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 64, 128)) * 0.3).astype(mx.bfloat16)
    w = mx.array(np.abs(rng.standard_normal((1, 4, 8))) * 0.2).astype(mx.bfloat16)
    mx.eval(q, k, w)
    scores = kq.dsa_indexer_score_decode(q, k, w, 60, 1)
    mx.eval(scores)
    qf = np.array(q.astype(mx.float32))[0]
    kf = np.array(k.astype(mx.float32))[0]
    wf = np.array(w.astype(mx.float32))[0]
    dots = np.einsum("hmd,nd->hmn", qf, kf)
    ref = np.einsum("hmn,mh->mn", np.maximum(dots, 0.0), wf)
    got = np.array(scores.astype(mx.float32))[0, 0]
    for m in range(4):
        lim = 60 + m + 1
        assert np.max(np.abs(got[m, :lim] - ref[m, :lim])) < 2e-2
    n_top = 576
    k_top = mx.array(rng.standard_normal((1, n_top, 128)) * 0.3).astype(mx.bfloat16)
    mx.eval(k_top)
    sel = kq.dsa_indexer_topk(
        q,
        k_top[:, None, :, :],
        w,
        topk=512,
        causal=True,
        causal_q_offset=n_top - 4,
        causal_ratio=1,
    )
    mx.eval(sel)
    assert sel.shape == (1, 1, 4, 512)
    k_top_f = np.array(k_top.astype(mx.float32))[0]
    dots_top = np.einsum("hmd,nd->hmn", qf, k_top_f)
    sc_top = np.einsum("hmn,mh->mn", np.maximum(dots_top, 0.0), wf)
    sel_np = np.array(sel)[0, 0]
    for m in range(4):
        lim = n_top - 4 + m + 1
        row_sc = sc_top[m, :lim]
        got_idx = sel_np[m]
        assert int(got_idx.max()) < lim
        assert int(got_idx.min()) >= 0
        assert len(set(got_idx.tolist())) == 512
        # Selected minimum score must match numpy's 512th largest score.
        ref_kth = float(np.partition(row_sc, lim - 512)[lim - 512])
        assert float(row_sc[got_idx].min()) >= ref_kth - 2e-2

    # H=8 in dsa_indexer_scores (M=64, N=64).
    q_p = mx.array(rng.standard_normal((1, 8, 64, 128)) * 0.3).astype(mx.bfloat16)
    k_p = mx.array(rng.standard_normal((1, 1, 64, 128)) * 0.3).astype(mx.bfloat16)
    w_p = mx.array(np.abs(rng.standard_normal((1, 64, 8))) * 0.2).astype(mx.bfloat16)
    mx.eval(q_p, k_p, w_p)
    sc_p = kq.dsa_indexer_scores(q_p, k_p, w_p, causal=True)
    mx.eval(sc_p)
    qp_f = np.array(q_p.astype(mx.float32))[0]
    kp_f = np.array(k_p.astype(mx.float32))[0, 0]
    wp_f = np.array(w_p.astype(mx.float32))[0]
    ref_p = np.einsum(
        "hmn,mh->mn",
        np.maximum(np.einsum("hmd,nd->hmn", qp_f, kp_f), 0.0),
        wp_f,
    )
    got_p = np.array(sc_p.astype(mx.float32))[0, 0]
    for m in range(64):
        assert np.max(np.abs(got_p[m, : m + 1] - ref_p[m, : m + 1])) < 3e-2

    # H=8 in qsa_batch_sparse_select (ratio=1, topk=512).
    bt_s = mx.zeros((1, 0, 128), dtype=mx.bfloat16)
    mx.eval(bt_s)
    sel_b = kq.qsa_batch_sparse_select(
        q_p[:, :, :4, :],
        [k_top],
        [bt_s],
        w_p[:, :4, :],
        [n_top - 4],
        ratio=1,
        topk=512,
    )
    mx.eval(sel_b)
    assert sel_b.shape == (1, 4, 512)
    qp4_f = qp_f[:, :4, :]
    wp4_f = wp_f[:4, :]
    sc_b = np.einsum(
        "hmn,mh->mn",
        np.maximum(np.einsum("hmd,nd->hmn", qp4_f, k_top_f), 0.0),
        wp4_f,
    )
    sel_b_np = np.array(sel_b)[0]
    for m in range(4):
        lim = n_top - 4 + m + 1
        row_sc = sc_b[m, :lim]
        got_idx = sel_b_np[m]
        assert int(got_idx.max()) < lim
        assert int(got_idx.min()) >= 0
        assert len(set(got_idx.tolist())) == 512
        ref_kth = float(np.partition(row_sc, lim - 512)[lim - 512])
        assert float(row_sc[got_idx].min()) >= ref_kth - 2e-2


def test_convert_int8_keep_codecs(tmp_path: Path):
    gguf = pytest.importorskip("gguf")
    from mlx_kquant.convert_int8 import convert_gguf_to_planar_int8

    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    w = gguf.GGUFWriter(str(src), "test_arch")
    w.add_custom_alignment(64)
    bf = np.zeros((32, 64), dtype=np.uint16)
    mx4 = np.zeros((32, 34), dtype=np.uint8)
    w.add_tensor_info(
        "blk.0.attn_q.weight",
        (32, 64),
        np.dtype(np.uint16),
        bf.nbytes,
        raw_dtype=gguf.GGMLQuantizationType.BF16,
    )
    w.add_tensor_info(
        "blk.0.ffn_up_exps.weight",
        (32, 34),
        np.dtype(np.uint8),
        mx4.nbytes,
        raw_dtype=gguf.GGMLQuantizationType.MXFP4,
    )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.write_tensor_data(bf)
    w.write_tensor_data(mx4)
    w.close()

    stats = convert_gguf_to_planar_int8(src, dst, keep_codecs=["mxfp4"], progress=False)
    assert stats["quantized"] == 1
    assert stats["kept"] == 1
    r = gguf.GGUFReader(str(dst))
    types = {t.name: t.tensor_type.name for t in r.tensors}
    assert types["blk.0.attn_q.weight"] == "I8"
    assert types["blk.0.attn_q.qscale"] == "F32"
    assert types["blk.0.ffn_up_exps.weight"] == "MXFP4"

    for bad_codec in ("mxf4", "bf16", "f16", "f32"):
        with pytest.raises(ValueError, match="Unknown codec"):
            convert_gguf_to_planar_int8(
                src, tmp_path / f"bad_{bad_codec}.gguf", keep_codecs=[bad_codec]
            )
