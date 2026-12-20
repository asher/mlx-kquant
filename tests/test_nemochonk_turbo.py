"""Tests for NemoChonk turbo ops: gdp_chunk_nax, QSA MQA NAX, relu2 epilogue,
H=8 DSA indexer, and convert_int8 --keep-codecs."""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq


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
    ]
    for patch in bad_cases:
        cur = dict(args)
        cur.update(patch)
        with pytest.raises(ValueError):
            kq.gdp_chunk_nax(**cur)


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="qsa_batch_sparse_attend NAX path is Metal-only.",
)
@pytest.mark.parametrize(
    ("H", "Hkv", "B", "L", "pr", "tail", "causal", "dtype", "idtype"),
    [
        (16, 1, 1, 32, 1, False, True, mx.bfloat16, mx.int32),
        (32, 1, 1, 16, 1, False, True, mx.float16, mx.uint32),
        (32, 2, 2, 16, 4, True, False, mx.bfloat16, mx.int32),
        (8, 1, 1, 16, 1, False, True, mx.bfloat16, mx.int32),
    ],
)
def test_qsa_sparse_mqa_nax_and_fallback(H, Hkv, B, L, pr, tail, causal, dtype, idtype):
    D = 256
    bl = 64
    tl = 8 if tail else 0
    cap = bl + tl
    mx.random.seed(99 + H + B)
    q = mx.random.normal((B, H, L, D)).astype(dtype) * 0.2
    kbs = [mx.random.normal((1, Hkv, bl, D)).astype(dtype) * 0.2 for _ in range(B)]
    vbs = [mx.random.normal((1, Hkv, bl, D)).astype(dtype) * 0.2 for _ in range(B)]
    kts = [mx.random.normal((1, Hkv, tl, D)).astype(dtype) * 0.2 for _ in range(B)]
    vts = [mx.random.normal((1, Hkv, tl, D)).astype(dtype) * 0.2 for _ in range(B)]
    n_pages = (cap + pr - 1) // pr
    pg_np = np.zeros((B, L, 8), dtype=np.int64)
    for b in range(B):
        for qi in range(L):
            vis_pages = max(1, (cap - L + qi + 1) // pr) if causal else n_pages
            pg_np[b, qi, :7] = (np.arange(7) * 3 + qi + b) % vis_pages
            pg_np[b, qi, 7] = n_pages - 1 if causal else (qi + 5) % n_pages
    pages = mx.array(pg_np, dtype=idtype)
    mx.eval(q, *kbs, *vbs, *kts, *vts, pages)

    scale = D**-0.5
    out = kq.qsa_batch_sparse_attend(
        q,
        kbs,
        kts,
        vbs,
        vts,
        [bl] * B,
        [cap] * B,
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
            key_end = (cap - L + qi + 1) if causal else cap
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
                kh = kf[h // g, idxs, :]
                vh = vf[h // g, idxs, :]
                sc = (kh @ qf[b, h, qi]) * scale
                sc = np.exp(sc - np.max(sc))
                sc /= np.sum(sc)
                ref = sc @ vh
                tol = 5e-3 if dtype == mx.bfloat16 else 2e-3
                assert np.max(np.abs(out_np[b, h, qi] - ref)) < tol


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="gather_qmm_seg relu2 epilogue requires Metal.",
)
@pytest.mark.parametrize("limit", [16.0, 0.0, -1.0])
def test_gather_qmm_seg_relu2_limit(limit):
    from kqref import synth_wire

    E, N, K, R = 4, 128, 128, 64
    rng = np.random.default_rng(42)
    wire = synth_wire(rng, "mxfp4", 17, E * N * (K // 32))
    wire[:, 0] = rng.integers(121, 128, size=wire.shape[0], dtype=np.uint8)
    w = mx.array(wire.reshape(E, N, (K // 32) * 17))
    sc = mx.zeros((1,), dtype=mx.uint8)
    x = mx.random.normal((R, K)).astype(mx.bfloat16) * 0.25
    idx = (mx.arange(R, dtype=mx.uint32) % E).astype(mx.uint32)
    order = mx.argsort(idx)
    idx_s = idx[order]
    maps = kq.expert_tile_map(idx_s, E, tile_rows=64)
    mx.eval(w, sc, x, order, idx_s, *maps)

    y_ref = kq.gather_qmm_seg(
        x, w, sc, "mxfp4", *maps, tile_rows=64, x_rows=order, relu2_limit=-1.0
    )
    y_got = kq.gather_qmm_seg(
        x, w, sc, "mxfp4", *maps, tile_rows=64, x_rows=order, relu2_limit=limit
    )
    mx.eval(y_ref, y_got)
    rf = np.array(y_ref.astype(mx.float32))
    if limit >= 0.0:
        if limit > 0.0:
            rf = np.tanh(rf / limit) * limit
        rf = np.maximum(rf, 0.0) ** 2
    gf = np.array(y_got.astype(mx.float32))
    assert float(np.max(np.abs(gf - rf))) < max(0.15, 0.03 * float(np.max(np.abs(rf))))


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
    assert int(mx.max(sel).item()) < n_top
    assert int(mx.min(sel).item()) >= 0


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
