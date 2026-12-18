#!/usr/bin/env python3
"""kq.sdpa_sparse_decode against an independent f32 reference.

The reference concatenates the window rows and the listed pool rows per
query, drops masked and out-of-range entries, and runs a plain f32 softmax
with the per-head sink in the denominator. Covers both float dtypes, both
index dtypes, head dims 128/256/512, L in {1, 2, 4}, B = 2, masks, padded
index slots, a forced split count and the automatic one.

Metal-only kernel (eval_cpu throws): skipped under KQUANT_FORCE_CPU.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="kq.sdpa_sparse_decode is a Metal-only kernel; no CPU path.",
)


def _ref(q, win, pool, idx, scale, sinks, wmask, smask):
    """f32 numpy reference: q [B,H,L,D], win [B,1,W,D], pool [B,P,D],
    idx [B,L,N]; masks [B|1, L, X] bool or None."""
    B, H, L, D = q.shape
    W, P, N = win.shape[2], pool.shape[1], idx.shape[2]
    out = np.zeros((B, H, L, D), np.float32)
    for b in range(B):
        for l in range(L):
            rows = []
            for j in range(W):
                if wmask is not None and not wmask[b % wmask.shape[0], l, j]:
                    continue
                rows.append(win[b, 0, j])
            for n in range(N):
                if smask is not None and not smask[b % smask.shape[0], l, n]:
                    continue
                r = int(idx[b, l, n])
                if r < 0 or r >= P:
                    continue
                rows.append(pool[b, r])
            keys = np.stack(rows, 0)  # [M, D]
            s = (q[b, :, l] * scale) @ keys.T  # [H, M]
            if sinks is not None:
                s = np.concatenate([sinks[:, None], s], 1)
            s = s - s.max(1, keepdims=True)
            w = np.exp(s)
            w = w / w.sum(1, keepdims=True)
            if sinks is not None:
                w = w[:, 1:]
            out[b, :, l] = w @ keys
    return out


def _case(B, H, L, D, W, P, N, dtype, idtype, sinks, masks, pad, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((B, H, L, D)).astype(np.float32)
    win = rng.standard_normal((B, 1, W, D)).astype(np.float32)
    pool = rng.standard_normal((B, P, D)).astype(np.float32)
    idx = (
        np.stack([rng.permutation(P)[:N] for _ in range(B * L)], 0)
        .reshape(B, L, N)
        .astype(np.int64)
    )
    if pad:
        idx[..., -3:] = np.array([-1, P, P + 7]) if idtype == np.int32 else P
    idx = idx.astype(idtype)
    sk = rng.standard_normal(H).astype(np.float32) if sinks else None
    wm = rng.random((1, L, W)) > 0.2 if masks else None
    sm = rng.random((B, L, N)) > 0.3 if masks else None
    if masks:
        wm[:, :, :4] = True  # keep at least a few rows live
    qm = mx.array(q).astype(dtype)
    winm = mx.array(win).astype(dtype)
    poolm = mx.array(pool).astype(dtype)
    # the kernel reads the rounded inputs; the reference must too
    qf = np.array(qm.astype(mx.float32))
    winf = np.array(winm.astype(mx.float32))
    poolf = np.array(poolm.astype(mx.float32))
    skm = mx.array(sk).astype(dtype) if sinks else None
    skf = np.array(skm.astype(mx.float32)) if sinks else None
    scale = D**-0.5
    ref = _ref(qf, winf, poolf, idx, scale, skf, wm, sm)
    kw = {}
    if sinks:
        kw["sinks"] = skm
    if masks:
        kw["win_mask"] = mx.array(wm[0])  # [L, W] form
        kw["sel_mask"] = mx.array(sm)  # [B, L, N] form
    return (qm, winm, poolm, mx.array(idx), scale, kw), ref


def _check(args, ref, tol, **extra):
    q, win, pool, idx, scale, kw = args
    got = kq.sdpa_sparse_decode(q, win, pool, idx, scale, **kw, **extra)
    mx.eval(got)
    g = np.array(got.astype(mx.float32))
    assert g.shape == ref.shape
    err = float(np.abs(g - ref).max())
    assert err < tol, err


@pytest.mark.parametrize("dtype,tol", [(mx.float16, 3e-3), (mx.bfloat16, 2e-2)])
@pytest.mark.parametrize("idtype", [np.int32, np.uint32])
@pytest.mark.parametrize("D", [128, 256, 512])
def test_decode_matches_reference(dtype, tol, idtype, D):
    args, ref = _case(
        1, 64, 1, D, 128, 700, 512, dtype, idtype, sinks=True, masks=False, pad=False
    )
    _check(args, ref, tol)


@pytest.mark.parametrize("L", [1, 2, 4])
@pytest.mark.parametrize("splits", [0, 1, 7, 32])
def test_masks_padding_batch_and_splits(L, splits):
    args, ref = _case(
        2,
        12,
        L,
        128,
        40,
        96,
        24,
        mx.float16,
        np.int32,
        sinks=True,
        masks=True,
        pad=True,
        seed=L + splits,
    )
    _check(args, ref, 3e-3, splits=splits)


def test_no_sinks_and_window_only():
    args, ref = _case(
        1,
        8,
        1,
        256,
        64,
        16,
        0,
        mx.float16,
        np.int32,
        sinks=False,
        masks=False,
        pad=False,
    )
    q, win, pool, idx, scale, kw = args
    for splits in (0, 1):
        got = kq.sdpa_sparse_decode(q, win, pool, idx, scale, splits=splits)
        mx.eval(got)
        assert float(np.abs(np.array(got.astype(mx.float32)) - ref).max()) < 3e-3


@pytest.mark.parametrize("L", [64, 200])
@pytest.mark.parametrize("D,H", [(128, 16), (512, 64), (256, 12)])
def test_prefill_block_widths(L, D, H):
    args, ref = _case(
        1,
        H,
        L,
        D,
        L + 7,
        96,
        24,
        mx.float16,
        np.int32,
        sinks=True,
        masks=True,
        pad=True,
        seed=L,
    )
    _check(args, ref, 3e-3)
    _check(args, ref, 3e-3, splits=3)


def test_validation():
    q = mx.zeros((1, 4, 1, 128), mx.float16)
    win = mx.zeros((1, 1, 8, 128), mx.float16)
    pool = mx.zeros((1, 8, 128), mx.float16)
    with pytest.raises(ValueError, match="4096"):
        kq.sdpa_sparse_decode(
            mx.zeros((1, 4, 4097, 128), mx.float16),
            win,
            pool,
            mx.zeros((1, 4097, 4), mx.int32),
            0.1,
        )
    idx = mx.zeros((1, 1, 4), mx.int32)
    with pytest.raises(ValueError, match="head_dim"):
        kq.sdpa_sparse_decode(
            mx.zeros((1, 4, 1, 64), mx.float16),
            mx.zeros((1, 1, 8, 64), mx.float16),
            mx.zeros((1, 8, 64), mx.float16),
            idx,
            0.1,
        )
    with pytest.raises(ValueError, match="int32 or uint32"):
        kq.sdpa_sparse_decode(q, win, pool, idx.astype(mx.int64), 0.1)
    with pytest.raises(ValueError, match="sinks"):
        kq.sdpa_sparse_decode(q, win, pool, idx, 0.1, sinks=mx.zeros((3,)))
    with pytest.raises(ValueError, match="win_mask"):
        kq.sdpa_sparse_decode(
            q, win, pool, idx, 0.1, win_mask=mx.zeros((1, 7), mx.bool_)
        )
    with pytest.raises(ValueError, match="splits"):
        kq.sdpa_sparse_decode(q, win, pool, idx, 0.1, splits=40)


def _strided_variants(win, pool):
    """The layouts a caller may hand over: prefix slices of larger buffers
    (with and without a leading offset), which the eval addresses by
    stride, and a transposed view with a non-unit feature stride, which
    it copies at eval."""
    B, _, W, D = win.shape
    P = pool.shape[1]

    def z(*s):
        return mx.zeros(s, dtype=pool.dtype)

    wbuf = mx.concatenate([win, z(B, 1, 64, D)], axis=2)
    pbuf = mx.concatenate([pool, z(B, 300, D)], axis=1)
    pbuf2 = mx.concatenate([z(B, 5, D), pool, z(B, 11, D)], axis=1)
    pt = mx.array(np.ascontiguousarray(np.swapaxes(np.array(pool), 1, 2)))
    return [
        (wbuf[:, :, :W], pbuf[:, :P]),
        (win, pbuf2[:, 5 : 5 + P]),
        (win, mx.swapaxes(pt, 1, 2)),
    ]


def _on_grid_pool(pool):
    """The pool snapped to the latent FP4 grid (fp16), so the packed form
    reproduces it bit-for-bit."""
    v = np.array(pool.astype(mx.float32))
    g = v.reshape(*v.shape[:-1], -1, 16)
    amax = np.maximum(np.abs(g).max(-1, keepdims=True), 6.0 * 2.0**-9)
    e = np.clip(np.floor(np.log2(amax / 6.0)), -6.0, 8.0)
    q = 2.0 ** (e - 3.0)
    scale = np.round(amax / 6.0 / q) * q
    c = np.clip(g / scale, -6.0, 6.0)
    a = np.abs(c)
    m = np.where(
        a <= 0.25,
        0.0,
        np.where(
            a < 0.75,
            0.5,
            np.where(
                a <= 1.25,
                1.0,
                np.where(
                    a < 1.75,
                    1.5,
                    np.where(
                        a <= 2.5,
                        2.0,
                        np.where(a < 3.5, 3.0, np.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return mx.array((np.sign(c) * m * scale).reshape(v.shape)).astype(mx.float16)


@pytest.mark.parametrize("D", [128, 512])
@pytest.mark.parametrize("B,L,splits", [(1, 1, 0), (2, 3, 4), (1, 40, 1)])
@pytest.mark.parametrize("nax", ["0", "1"])
def test_packed_pool_matches_fp16_pool(D, B, L, splits, nax, monkeypatch):
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", nax)
    args, _ = _case(
        B,
        16,
        L,
        D,
        24,
        300,
        40,
        mx.float16,
        np.int32,
        sinks=True,
        masks=True,
        pad=True,
        seed=D + L,
    )
    q, win, pool, idx, scale, kw = args
    pool = _on_grid_pool(pool)
    codes, scales = kq.latent_fp4_pack(pool)
    assert mx.array_equal(kq.latent_fp4_unpack(codes, scales), pool).item()
    want = kq.sdpa_sparse_decode(q, win, pool, idx, scale, splits=splits, **kw)
    got = kq.sdpa_sparse_decode(
        q, win, codes, idx, scale, splits=splits, pool_scales=scales, **kw
    )
    assert mx.array_equal(got, want).item()
    # A prefix slice of a larger packed buffer passes by stride as well.
    P = pool.shape[1]
    cbuf = mx.concatenate([codes, mx.zeros((B, 100, D // 2), mx.uint8)], axis=1)
    sbuf = mx.concatenate([scales, mx.zeros((B, 100, D // 16), mx.uint8)], axis=1)
    got = kq.sdpa_sparse_decode(
        q,
        win,
        cbuf[:, :P],
        idx,
        scale,
        splits=splits,
        pool_scales=sbuf[:, :P],
        **kw,
    )
    assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("idtype", [np.int32, np.uint32])
def test_packed_pool_nax_prefill_matches_unpacked(dtype, idtype, monkeypatch):
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", "1")
    args, _ = _case(
        1,
        64,
        64,
        512,
        96,
        300,
        128,
        dtype,
        idtype,
        sinks=True,
        masks=False,
        pad=True,
        seed=31,
    )
    q, win, pool, idx, scale, kw = args
    pool = _on_grid_pool(pool).astype(dtype)
    codes, scales = kq.latent_fp4_pack(pool)
    unpacked = kq.latent_fp4_unpack(codes, scales, dtype)
    want = kq.sdpa_sparse_prefill(
        q, win, unpacked, idx, scale, band=32, sinks=kw["sinks"]
    )
    got = kq.sdpa_sparse_prefill(
        q, win, codes, idx, scale, band=32, sinks=kw["sinks"], pool_scales=scales
    )
    assert mx.array_equal(got, want).item()
    if kq.nax_available():
        ts = "float16_t" if dtype == mx.float16 else "bfloat16_t"
        is_ = "i32" if idtype == np.int32 else "u32"
        want_key = f"kq_sdpa_sparse_decode_nax_{ts}_{is_}_t0_pk"
        assert want_key in kq.kernel_keys(), kq.kernel_keys()


def test_packed_pool_without_window_rows():
    args, _ = _case(
        1,
        8,
        2,
        256,
        0,
        64,
        16,
        mx.float16,
        np.int32,
        sinks=False,
        masks=False,
        pad=True,
        seed=11,
    )
    q, win, pool, idx, scale, kw = args
    pool = _on_grid_pool(pool)
    codes, scales = kq.latent_fp4_pack(pool)
    want = kq.sdpa_sparse_decode(q, win, pool, idx, scale)
    got = kq.sdpa_sparse_decode(q, win, codes, idx, scale, pool_scales=scales)
    assert mx.array_equal(got, want).item()
    with pytest.raises(ValueError, match="packed pool"):
        kq.sdpa_sparse_decode(q, win, codes, idx, scale, pool_scales=scales[:, :, :1])
    with pytest.raises(ValueError, match="packed pool"):
        kq.sdpa_sparse_decode(q, win, pool, idx, scale, pool_scales=scales)


@pytest.mark.parametrize("B", [1, 2])
def test_strided_window_and_pool_match_contiguous(B):
    args, _ = _case(
        B,
        64,
        2,
        128,
        128,
        700,
        512,
        mx.float16,
        np.int32,
        sinks=True,
        masks=True,
        pad=True,
    )
    q, win, pool, idx, scale, kw = args
    want = kq.sdpa_sparse_decode(q, win, pool, idx, scale, **kw)
    for w, p in _strided_variants(win, pool):
        got = kq.sdpa_sparse_decode(q, w, p, idx, scale, **kw)
        assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("dtype,tol", [(mx.float16, 3e-3), (mx.bfloat16, 2e-2)])
@pytest.mark.parametrize("H,L,splits", [(64, 1, 0), (32, 1, 1), (32, 3, 7)])
def test_score_tail_counts_in_the_score_and_has_no_output(dtype, tol, H, L, splits):
    # Rows 576 wide: all of a row scores, the first 512 values come out.
    args, ref = _case(
        2,
        H,
        L,
        576,
        96,
        700,
        300,
        dtype,
        np.int32,
        sinks=True,
        masks=True,
        pad=True,
    )
    _check(args, ref[..., :512], tol, splits=splits, score_tail=64)


def test_score_tail_is_refused_at_other_widths():
    args, _ = _case(
        1,
        16,
        1,
        512,
        16,
        32,
        8,
        mx.float16,
        np.int32,
        sinks=False,
        masks=False,
        pad=False,
    )
    q, win, pool, idx, scale, kw = args
    with pytest.raises(ValueError):
        kq.sdpa_sparse_decode(q, win, pool, idx, scale, score_tail=64)
    with pytest.raises(ValueError):
        kq.sdpa_sparse_decode(q, win, pool, idx, scale, score_tail=32)


def _prefill_lp_ref(q, win, pool, idx, scale, band, sinks, smask, left_padding):
    B, H, L, D = q.shape
    S, P, N = win.shape[2], pool.shape[1], idx.shape[2]
    koff = S - L
    out = np.zeros((B, H, L, D), np.float32)
    for b in range(B):
        lp = int(left_padding[b])
        for l in range(L):
            pos = koff + l
            w0 = max(lp, pos - band + 1)
            rows = []
            for j in range(w0, pos + 1):
                if 0 <= j < S:
                    rows.append(win[b, 0, j])
            for n in range(N):
                if smask is not None and not smask[b % smask.shape[0], l, n]:
                    continue
                r = int(idx[b, l, n])
                if r < 0 or r >= P:
                    continue
                rows.append(pool[b, r])
            if not rows:
                continue
            keys = np.stack(rows, 0)
            s = (q[b, :, l] * scale) @ keys.T
            if sinks is not None:
                s = np.concatenate([sinks[:, None], s], 1)
            s = s - s.max(1, keepdims=True)
            w = np.exp(s)
            w = w / w.sum(1, keepdims=True)
            if sinks is not None:
                w = w[:, 1:]
            out[b, :, l] = w @ keys
    return out


@pytest.mark.parametrize("nax", ["1", "0"])
@pytest.mark.parametrize("D", [128, 512])
@pytest.mark.parametrize("N,sinks", [(24, True), (24, False), (0, True), (0, False)])
def test_prefill_left_padding_matches_reference(nax, D, N, sinks, monkeypatch):
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", nax)
    rng = np.random.default_rng(101 + D + N + int(sinks))
    B, H, L, S, P, band = 3, 16, 40, 72, 64, 24
    # Row 0 has no left padding, row 1 has mid-window padding, and row 2 has
    # queries before lp=60 with zero valid window keys (and zero keys at N=0).
    lp = np.array([0, 20, 60], dtype=np.int32)
    dtype = mx.bfloat16
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(dtype)
    win_np = rng.standard_normal((B, 1, S, D)).astype(np.float32)
    # Place NaN/Inf in masked-out left-padded window positions to verify dead
    # slots never leak poisoned values into live or all-masked outputs.
    win_np[1, :, :20, :] = np.nan
    win_np[2, :, :60, :] = np.inf
    win = mx.array(win_np).astype(dtype)
    pool = mx.array(rng.standard_normal((B, P, D)).astype(np.float32)).astype(dtype)
    if N > 0:
        idx = (
            np.stack([rng.permutation(P)[:N] for _ in range(B * L)], 0)
            .reshape(B, L, N)
            .astype(np.int32)
        )
        sm = rng.random((B, L, N)) > 0.3
        # Keep row 2's pre-padding queries with empty pool mask too so the
        # all-masked normalization guard runs for N > 0 as well.
        sm[2, :10, :] = False
        idx_m = mx.array(idx)
        sm_m = mx.array(sm)
    else:
        idx = np.zeros((B, L, 0), dtype=np.int32)
        sm = None
        idx_m = mx.zeros((B, L, 0), dtype=mx.int32)
        sm_m = None
    sk_m = (
        mx.array(rng.standard_normal(H).astype(np.float32)).astype(dtype)
        if sinks
        else None
    )
    scale = D**-0.5
    got = kq.sdpa_sparse_prefill(
        q,
        win,
        pool,
        idx_m,
        scale,
        band=band,
        sinks=sk_m,
        sel_mask=sm_m,
        left_padding=mx.array(lp),
    )
    mx.eval(got)
    g = np.array(got.astype(mx.float32))
    assert np.isfinite(g).all()
    win_clean = np.array(win.astype(mx.float32))
    win_clean[1, :, :20, :] = 0.0
    win_clean[2, :, :60, :] = 0.0
    ref = _prefill_lp_ref(
        np.array(q.astype(mx.float32)),
        win_clean,
        np.array(pool.astype(mx.float32)),
        idx,
        scale,
        band,
        np.array(sk_m.astype(mx.float32)) if sk_m is not None else None,
        sm,
        lp,
    )
    err = float(np.abs(g - ref).max())
    assert err < 2.5e-2, f"nax={nax} D={D} N={N} sinks={sinks}: err={err}"


def test_prefill_left_padding_nax_split_merge_all_masked(monkeypatch):
    """Exercise the NAX split+merge path (n_splits > 1) with left_padding,
    N > 0, sinks=False, and all-masked queries."""
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", "1")
    rng = np.random.default_rng(209)
    # Small B*L with large band+N forces n_splits > 1 on the NAX split+merge path.
    B, H, L, S, P, band, N, D = 2, 16, 4, 256, 320, 256, 256, 512
    lp = np.array([0, 254], dtype=np.int32)
    dtype = mx.bfloat16
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(dtype)
    win = mx.array(rng.standard_normal((B, 1, S, D)).astype(np.float32)).astype(dtype)
    pool = mx.array(rng.standard_normal((B, P, D)).astype(np.float32)).astype(dtype)
    idx = (
        np.stack([rng.permutation(P)[:N] for _ in range(B * L)], 0)
        .reshape(B, L, N)
        .astype(np.int32)
    )
    sm = rng.random((B, L, N)) > 0.25
    sm[1, :2, :] = False  # pos 252, 253 < lp=254 and empty pool -> l_all == 0
    scale = D**-0.5
    got = kq.sdpa_sparse_prefill(
        q,
        win,
        pool,
        mx.array(idx),
        scale,
        band=band,
        sinks=None,
        sel_mask=mx.array(sm),
        left_padding=mx.array(lp),
    )
    mx.eval(got)
    g = np.array(got.astype(mx.float32))
    assert np.isfinite(g).all()
    ref = _prefill_lp_ref(
        np.array(q.astype(mx.float32)),
        np.array(win.astype(mx.float32)),
        np.array(pool.astype(mx.float32)),
        idx,
        scale,
        band,
        None,
        sm,
        lp,
    )
    assert float(np.abs(g - ref).max()) < 2.5e-2


def test_prefill_left_padding_guards():
    B, H, L, S, D = 2, 8, 8, 16, 128
    q = mx.zeros((B, H, L, D), dtype=mx.float16)
    win = mx.zeros((B, 1, S, D), dtype=mx.float16)
    pool = mx.zeros((B, 4, D), dtype=mx.float16)
    idx = mx.zeros((B, L, 0), dtype=mx.int32)
    scale = D**-0.5
    for bad in (
        mx.zeros((B,), dtype=mx.float32),
        mx.zeros((B,), dtype=mx.int64),
        mx.zeros((B, 1), dtype=mx.int32),
        mx.zeros((B + 1,), dtype=mx.int32),
    ):
        with pytest.raises(ValueError, match="left_padding"):
            kq.sdpa_sparse_prefill(q, win, pool, idx, scale, band=8, left_padding=bad)


def _apply_tail_rope_np(x, freqs, offsets, inverse=False):
    """Apply (or invert) interleaved (adjacent-pair) tail-RoPE on the last
    2*len(freqs) channels of [B, H, L, D] in float64."""
    out = x.astype(np.float64).copy()
    B, _, L, D = out.shape
    n_pairs = len(freqs)
    d0 = D - 2 * n_pairs
    f = freqs.astype(np.float64)
    for b in range(B):
        for l in range(L):
            pos = float(offsets[b] + l)
            theta = pos / f
            cs = np.cos(theta)
            sn = np.sin(theta)
            tail = out[b, :, l, d0:]
            x0 = tail[:, 0::2].copy()
            x1 = tail[:, 1::2].copy()
            if inverse:
                out[b, :, l, d0::2] = x0 * cs + x1 * sn
                out[b, :, l, d0 + 1 :: 2] = -x0 * sn + x1 * cs
            else:
                out[b, :, l, d0::2] = x0 * cs - x1 * sn
                out[b, :, l, d0 + 1 :: 2] = x0 * sn + x1 * cs
    return out.astype(np.float32)


def _group_out_np(o, o_groups, o_group_first):
    B, H, L, Do = o.shape
    hpg = H // o_groups
    # [B, H, L, Do] -> [B, G, hpg, L, Do] -> [B, G, L, hpg * Do]
    g = o.reshape(B, o_groups, hpg, L, Do).transpose(0, 1, 3, 2, 4)
    g = g.reshape(B, o_groups, L, hpg * Do)
    if o_group_first:
        return g.transpose(1, 0, 2, 3).reshape(o_groups, B * L, hpg * Do)
    return g


@pytest.mark.parametrize("nax", [0, 1])
@pytest.mark.parametrize("dtype,tol", [(mx.bfloat16, 2.5e-2), (mx.float16, 5e-3)])
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("o_groups,o_group_first", [(0, False), (4, False), (4, True)])
def test_decode_fused_rope_and_grouped_store(
    monkeypatch, nax, dtype, tol, splits, o_groups, o_group_first
):
    """Fused Q tail-RoPE, O inv-tail-RoPE, grouped output layout, and
    transposed zero-copy q match an independent float64-trig reference on
    both NAX and ALU paths, direct (splits=1) and split-merge (splits=4).
    Note: nax=1 exercises the NAX path on M5+ GPUs (kq.nax_available()) and
    runs the ALU path on earlier GPUs."""
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", str(nax))
    rng = np.random.default_rng(301 + nax * 17 + splits * 3 + o_groups)
    B, H, L, D = 2, 16, 4, 512
    W, P, N = 32, 96, 32
    n_pairs = 32
    q_blhd = mx.array(rng.standard_normal((B, L, H, D)).astype(np.float32)).astype(
        dtype
    )
    q_tr = q_blhd.transpose(0, 2, 1, 3)  # zero-copy aligned strided view
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32)).astype(dtype)
    pool = mx.array(rng.standard_normal((B, P, D)).astype(np.float32)).astype(dtype)
    idx = (
        np.stack([rng.permutation(P)[:N] for _ in range(B * L)], 0)
        .reshape(B, L, N)
        .astype(np.int32)
    )
    sinks = mx.array(rng.standard_normal(H).astype(np.float32)).astype(dtype)
    freqs = 10000.0 ** (np.arange(n_pairs, dtype=np.float32) * 2.0 / (2 * n_pairs))
    offsets = np.array([17, 131072], dtype=np.int32)
    scale = D**-0.5

    got = kq.sdpa_sparse_decode(
        q_tr,
        win,
        pool,
        mx.array(idx),
        scale,
        sinks=sinks,
        splits=splits,
        rope_freqs=mx.array(freqs),
        rope_offsets=mx.array(offsets),
        rope_o_inv=True,
        o_groups=o_groups,
        o_group_first=o_group_first,
    )
    mx.eval(got)
    g = np.array(got.astype(mx.float32))

    qf = _apply_tail_rope_np(
        np.array(q_tr.astype(mx.float32)), freqs, offsets, inverse=False
    )
    ref = _ref(
        qf,
        np.array(win.astype(mx.float32)),
        np.array(pool.astype(mx.float32)),
        idx,
        scale,
        np.array(sinks.astype(mx.float32)),
        None,
        None,
    )
    ref = _apply_tail_rope_np(ref, freqs, offsets, inverse=True)
    if o_groups > 0:
        ref = _group_out_np(ref, o_groups, o_group_first)
    assert g.shape == ref.shape
    err = float(np.abs(g - ref).max())
    assert err < tol, (
        f"nax={nax} dtype={dtype} splits={splits} "
        f"og={o_groups} gf={o_group_first}: {err}"
    )


@pytest.mark.parametrize("D", [128, 256])
def test_decode_fused_rope_alu_smaller_head_dims(D):
    """ALU path covers head dims 128 and 256 with fused Q/O tail-RoPE and
    grouped store across direct and merged splits."""
    rng = np.random.default_rng(409 + D)
    B, H, L, W, P, N = 1, 8, 2, 16, 40, 16
    n_pairs = 16
    dtype = mx.float16
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(dtype)
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32)).astype(dtype)
    pool = mx.array(rng.standard_normal((B, P, D)).astype(np.float32)).astype(dtype)
    idx = (
        np.stack([rng.permutation(P)[:N] for _ in range(B * L)], 0)
        .reshape(B, L, N)
        .astype(np.uint32)
    )
    freqs = 10000.0 ** (np.arange(n_pairs, dtype=np.float32) * 2.0 / (2 * n_pairs))
    offsets = np.array([4096], dtype=np.int32)
    scale = D**-0.5

    qf = _apply_tail_rope_np(
        np.array(q.astype(mx.float32)), freqs, offsets, inverse=False
    )
    ref = _ref(
        qf,
        np.array(win.astype(mx.float32)),
        np.array(pool.astype(mx.float32)),
        idx,
        scale,
        None,
        None,
        None,
    )
    ref_g = _group_out_np(
        _apply_tail_rope_np(ref, freqs, offsets, inverse=True), 2, False
    )
    for splits in (1, 3):
        got = kq.sdpa_sparse_decode(
            q,
            win,
            pool,
            mx.array(idx),
            scale,
            splits=splits,
            rope_freqs=mx.array(freqs),
            rope_offsets=mx.array(offsets),
            rope_o_inv=True,
            o_groups=2,
        )
        mx.eval(got)
        assert float(np.abs(np.array(got.astype(mx.float32)) - ref_g).max()) < 5e-3


def test_decode_misaligned_strided_q_and_score_tail_grouped(monkeypatch):
    """Every q alignment and stride guard path (bad offset alone, bad row
    stride alone, non-unit last-dim stride, and negative strides on NAX and
    ALU) matches the contiguous reference, and o_groups works with score_tail."""
    rng = np.random.default_rng(517)
    B, H, L, D = 2, 16, 2, 512
    W, P, N = 16, 32, 12
    dtype = mx.float16
    q_base = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(
        dtype
    )
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32)).astype(dtype)
    pool = mx.array(rng.standard_normal((B, P, D)).astype(np.float32)).astype(dtype)
    idx = mx.array(rng.integers(0, P, (B, L, N), dtype=np.int32))
    scale = D**-0.5

    # 1. Bad start offset alone (contiguous row stride, unaligned 2-byte offset)
    q_off_buf = mx.concatenate(
        [mx.zeros((1,), dtype=dtype), q_base.reshape(-1)], axis=0
    )
    q_bad_off = q_off_buf[1:].reshape(B, H, L, D)

    # 2. Bad row stride alone (aligned offset 0, row stride D + 2 = 514)
    q_stride_pad = mx.concatenate(
        [q_base, mx.zeros((B, H, L, 2), dtype=dtype)], axis=-1
    )
    q_bad_stride = q_stride_pad[:, :, :, :D]

    # 3. Non-unit last-dim stride (transpose of [B, H, D, L])
    q_nonunit = mx.contiguous(q_base.transpose(0, 1, 3, 2)).transpose(0, 1, 3, 2)

    # 4. Negative head stride and negative batch/query strides
    q_neg_h = q_base[:, ::-1, :, :]
    q_neg_bl = q_base[::-1, :, ::-1, :]

    for nax in (0, 1):
        monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", str(nax))
        for tag, q_view in (
            ("bad_off", q_bad_off),
            ("bad_stride", q_bad_stride),
            ("nonunit_last", q_nonunit),
            ("neg_h", q_neg_h),
            ("neg_bl", q_neg_bl),
        ):
            q_cont = mx.contiguous(q_view)
            mx.eval(q_view, q_cont)
            got = kq.sdpa_sparse_decode(
                q_view, win, pool, idx, scale, splits=1, o_groups=4
            )
            ref = kq.sdpa_sparse_decode(
                q_cont, win, pool, idx, scale, splits=1, o_groups=4
            )
            mx.eval(got, ref)
            assert mx.array_equal(got, ref).item(), (nax, tag)

    # score_tail=64 with o_groups > 0 (no rope).
    D_t = 576
    q_t = mx.array(rng.standard_normal((1, 16, 2, D_t)).astype(np.float32)).astype(
        mx.bfloat16
    )
    win_t = mx.array(rng.standard_normal((1, 1, 16, D_t)).astype(np.float32)).astype(
        mx.bfloat16
    )
    pool_t = mx.array(rng.standard_normal((1, 32, D_t)).astype(np.float32)).astype(
        mx.bfloat16
    )
    idx_t = mx.array(rng.integers(0, 32, (1, 2, 12), dtype=np.int32))
    plain_t = kq.sdpa_sparse_decode(q_t, win_t, pool_t, idx_t, 512**-0.5, score_tail=64)
    grp_t = kq.sdpa_sparse_decode(
        q_t,
        win_t,
        pool_t,
        idx_t,
        512**-0.5,
        score_tail=64,
        o_groups=4,
        o_group_first=True,
    )
    mx.eval(plain_t, grp_t)
    want_t = _group_out_np(np.array(plain_t.astype(mx.float32)), 4, True)
    assert grp_t.shape == want_t.shape
    assert float(np.abs(np.array(grp_t.astype(mx.float32)) - want_t).max()) < 2e-2

    # score_tail=64 with negative head stride exercises signed int64 tail load.
    q_t_neg_h = q_t[:, ::-1, :, :]
    q_t_neg_h_cont = mx.contiguous(q_t_neg_h)
    mx.eval(q_t_neg_h, q_t_neg_h_cont)
    got_t_neg = kq.sdpa_sparse_decode(
        q_t_neg_h, win_t, pool_t, idx_t, 512**-0.5, score_tail=64
    )
    ref_t_neg = kq.sdpa_sparse_decode(
        q_t_neg_h_cont, win_t, pool_t, idx_t, 512**-0.5, score_tail=64
    )
    mx.eval(got_t_neg, ref_t_neg)
    assert mx.array_equal(got_t_neg, ref_t_neg).item()


def test_decode_fused_rope_direct_replay():
    """Fused Q/O tail-RoPE + grouped store replays cleanly through fuse_graph
    direct replay across varying offsets with cache limit 0."""
    if not hasattr(kq, "fuse_graph"):
        pytest.skip("fuse_graph not available")
    rng = np.random.default_rng(613)
    B, H, L, D = 1, 16, 4, 512
    W, P, N = 32, 64, 16
    dtype = mx.bfloat16
    q0 = mx.array(rng.standard_normal((B, L, H, D)).astype(np.float32)).astype(dtype)
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32)).astype(dtype)
    pool = mx.array(rng.standard_normal((B, P, D)).astype(np.float32)).astype(dtype)
    idx = mx.array(rng.integers(0, P, (B, L, N), dtype=np.int32))
    sinks = mx.array(rng.standard_normal(H).astype(np.float32)).astype(dtype)
    freqs = mx.array(10000.0 ** (np.arange(32, dtype=np.float32) * 2.0 / 64.0))
    off0 = mx.array([25], dtype=mx.int32)
    scale = D**-0.5
    mx.eval(q0, win, pool, idx, sinks, freqs, off0)

    def _run(q_in, off_in):
        return kq.sdpa_sparse_decode(
            q_in.transpose(0, 2, 1, 3),
            win,
            pool,
            idx,
            scale,
            sinks=sinks,
            rope_freqs=freqs,
            rope_offsets=off_in,
            rope_o_inv=True,
            o_groups=4,
        )

    out0 = _run(q0, off0)
    h = kq.fuse_graph([q0, off0], [out0], direct=True, level=2)
    old_lim = mx.set_cache_limit(0)
    prev_env = kq.env_cache(True)
    try:
        for pos in (25, 100, 4096, 65536):
            q_i = mx.array(rng.standard_normal((B, L, H, D)).astype(np.float32)).astype(
                dtype
            )
            off_i = mx.array([pos], dtype=mx.int32)
            mx.eval(q_i, off_i)
            got = kq.fused_call(h, [q_i, off_i])[0]
            mx.eval(got)
            ref = _run(q_i, off_i)
            mx.eval(ref)
            assert mx.array_equal(got, ref).item(), pos
        assert kq.fused_direct_info(h)["state"] == "replay"
    finally:
        kq.env_cache(prev_env)
        mx.set_cache_limit(old_lim)
        kq.fuse_release(h)


def test_decode_fused_rope_and_o_groups_guards():
    """Every host validation guard for rope_freqs, rope_offsets, rope_o_inv,
    o_groups, and o_group_first raises ValueError."""
    B, H, L, D = 2, 8, 2, 128
    q = mx.zeros((B, H, L, D), dtype=mx.float16)
    win = mx.zeros((B, 1, 8, D), dtype=mx.float16)
    pool = mx.zeros((B, 8, D), dtype=mx.float16)
    idx = mx.zeros((B, L, 4), dtype=mx.int32)
    freqs = mx.ones((16,), dtype=mx.float32)
    offs = mx.zeros((B,), dtype=mx.int32)
    scale = D**-0.5

    with pytest.raises(ValueError, match="together"):
        kq.sdpa_sparse_decode(q, win, pool, idx, scale, rope_freqs=freqs)
    with pytest.raises(ValueError, match="together"):
        kq.sdpa_sparse_decode(q, win, pool, idx, scale, rope_offsets=offs)
    with pytest.raises(ValueError, match="rope_o_inv"):
        kq.sdpa_sparse_decode(q, win, pool, idx, scale, rope_o_inv=True)
    with pytest.raises(ValueError, match="score_tail"):
        q_t = mx.zeros((B, H, L, 576), dtype=mx.float16)
        w_t = mx.zeros((B, 1, 8, 576), dtype=mx.float16)
        p_t = mx.zeros((B, 8, 576), dtype=mx.float16)
        kq.sdpa_sparse_decode(
            q_t,
            w_t,
            p_t,
            idx,
            scale,
            score_tail=64,
            rope_freqs=freqs,
            rope_offsets=offs,
        )
    for bad_f in (
        mx.ones((1, 16), dtype=mx.float32),
        mx.ones((16,), dtype=mx.float16),
        mx.ones((0,), dtype=mx.float32),
        mx.ones((D // 2 + 1,), dtype=mx.float32),
        mx.ones((3,), dtype=mx.float32),  # D - 6 not a multiple of 8
    ):
        with pytest.raises(ValueError, match="rope_freqs"):
            kq.sdpa_sparse_decode(
                q, win, pool, idx, scale, rope_freqs=bad_f, rope_offsets=offs
            )
    for bad_o in (
        mx.zeros((B, 1), dtype=mx.int32),
        mx.zeros((B + 1,), dtype=mx.int32),
        mx.zeros((B,), dtype=mx.float32),
        mx.zeros((B,), dtype=mx.int64),
    ):
        with pytest.raises(ValueError, match="rope_offsets"):
            kq.sdpa_sparse_decode(
                q, win, pool, idx, scale, rope_freqs=freqs, rope_offsets=bad_o
            )
    for bad_g in (-1, 3, H + 1):
        with pytest.raises(ValueError, match="o_groups"):
            kq.sdpa_sparse_decode(q, win, pool, idx, scale, o_groups=bad_g)
    with pytest.raises(ValueError, match="o_group_first"):
        kq.sdpa_sparse_decode(q, win, pool, idx, scale, o_group_first=True)


@pytest.mark.parametrize("nax", [0, 1])
def test_decode_fused_rope_multistrip_q_only_fp4_and_edges(monkeypatch, nax):
    """Covers H=64 multi-strip NAX (tid.y > 0, Qtile.load), Q-only RoPE
    (rope_o_inv=False), FP4 packed pool with fused RoPE, full RoPE
    (rope_nope_d=0), pos=0 / negative offsets, non-contiguous rope inputs,
    and score_tail=64 + o_groups on both NAX and ALU."""
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", str(nax))
    rng = np.random.default_rng(701 + nax * 13)
    B, H, L, D, W, P, N = 2, 64, 2, 512, 16, 48, 16
    dtype = mx.bfloat16
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(dtype)
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32)).astype(dtype)
    pool = mx.array(rng.standard_normal((B, P, D)).astype(np.float32)).astype(dtype)
    idx = (
        np.stack([rng.permutation(P)[:N] for _ in range(B * L)], 0)
        .reshape(B, L, N)
        .astype(np.int32)
    )
    sinks = mx.array(rng.standard_normal(H).astype(np.float32)).astype(dtype)
    # Non-contiguous slices for rope_freqs (full RoPE: D // 2 pairs) and offsets
    freqs_full = 10000.0 ** (np.arange(D // 2, dtype=np.float32) * 2.0 / D)
    freqs_pad = np.repeat(freqs_full, 2)
    freqs_nc = mx.array(freqs_pad)[::2]
    offs_pad = np.array([0, 99, -5, 99], dtype=np.int32)
    offs_nc = mx.array(offs_pad)[::2]  # [0, -5]
    offs_np = np.array([0, -5], dtype=np.int32)
    scale = D**-0.5

    # 1. Multi-strip H=64, full RoPE, Q-only (rope_o_inv=False), o_groups=0 & 4
    qf = _apply_tail_rope_np(
        np.array(q.astype(mx.float32)), freqs_full, offs_np, inverse=False
    )
    ref = _ref(
        qf,
        np.array(win.astype(mx.float32)),
        np.array(pool.astype(mx.float32)),
        idx,
        scale,
        np.array(sinks.astype(mx.float32)),
        None,
        None,
    )
    for og, splits in ((0, 1), (4, 1), (4, 3)):
        got = kq.sdpa_sparse_decode(
            q,
            win,
            pool,
            mx.array(idx),
            scale,
            sinks=sinks,
            splits=splits,
            rope_freqs=freqs_nc,
            rope_offsets=offs_nc,
            rope_o_inv=False,
            o_groups=og,
        )
        mx.eval(got)
        want = _group_out_np(ref, og, False) if og else ref
        assert got.shape == want.shape
        err = float(np.abs(np.array(got.astype(mx.float32)) - want).max())
        assert err < 2.5e-2, (nax, og, splits, err)

    # 2. FP4 packed pool (pool_scales) + fused RoPE + o_groups=4
    codes, pscales = kq.latent_fp4_pack(pool)
    unpacked = kq.latent_fp4_unpack(codes, pscales, dtype)
    mx.eval(codes, pscales, unpacked)
    freqs32 = mx.array(10000.0 ** (np.arange(32, dtype=np.float32) * 2.0 / 64.0))
    got_pk = kq.sdpa_sparse_decode(
        q,
        win,
        codes,
        mx.array(idx),
        scale,
        sinks=sinks,
        pool_scales=pscales,
        rope_freqs=freqs32,
        rope_offsets=offs_nc,
        rope_o_inv=True,
        o_groups=4,
    )
    ref_pk = kq.sdpa_sparse_decode(
        q,
        win,
        unpacked,
        mx.array(idx),
        scale,
        sinks=sinks,
        rope_freqs=freqs32,
        rope_offsets=offs_nc,
        rope_o_inv=True,
        o_groups=4,
    )
    mx.eval(got_pk, ref_pk)
    assert (
        float(
            np.abs(
                np.array(got_pk.astype(mx.float32))
                - np.array(ref_pk.astype(mx.float32))
            ).max()
        )
        < 2e-2
    )

    # 3. score_tail=64 + o_groups=4 on both NAX and ALU (direct and merge)
    D_t = 576
    q_t = mx.array(rng.standard_normal((1, 16, 2, D_t)).astype(np.float32)).astype(
        dtype
    )
    w_t = mx.array(rng.standard_normal((1, 1, 16, D_t)).astype(np.float32)).astype(
        dtype
    )
    p_t = mx.array(rng.standard_normal((1, 32, D_t)).astype(np.float32)).astype(dtype)
    i_t = mx.array(rng.integers(0, 32, (1, 2, 12), dtype=np.int32))
    plain_t = kq.sdpa_sparse_decode(q_t, w_t, p_t, i_t, 512**-0.5, score_tail=64)
    want_t = _group_out_np(np.array(plain_t.astype(mx.float32)), 4, True)
    for sp in (1, 3):
        grp_t = kq.sdpa_sparse_decode(
            q_t,
            w_t,
            p_t,
            i_t,
            512**-0.5,
            splits=sp,
            score_tail=64,
            o_groups=4,
            o_group_first=True,
        )
        mx.eval(grp_t)
        assert float(np.abs(np.array(grp_t.astype(mx.float32)) - want_t).max()) < 2e-2
