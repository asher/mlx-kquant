"""Tests for kv_append_batch, qsa_batch_dense_attend, >40-core MoE defaults,
and direct KQuantGatherQMVKQ."""

from __future__ import annotations

import math
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq


def _dense_ref(
    q, k_bases, k_tails, v_bases, v_tails, base_lens, total_lens, scale, causal
):
    """Float32 reference attention over segmented [1, Hkv, S, D] caches."""
    B, H, L, D = q.shape
    Hkv = k_bases[0].shape[1]
    rep = H // Hkv
    qf = np.array(q.astype(mx.float32))
    outs = []
    for b in range(B):
        bl = base_lens[b]
        tl = total_lens[b]
        if tl == 0:
            outs.append(np.zeros((H, L, D), dtype=np.float32))
            continue
        segs_k, segs_v = [], []
        if bl > 0:
            segs_k.append(np.array(k_bases[b][0, :, :bl, :].astype(mx.float32)))
            segs_v.append(np.array(v_bases[b][0, :, :bl, :].astype(mx.float32)))
        if tl > bl:
            segs_k.append(np.array(k_tails[b][0, :, : tl - bl, :].astype(mx.float32)))
            segs_v.append(np.array(v_tails[b][0, :, : tl - bl, :].astype(mx.float32)))
        k = np.concatenate(segs_k, axis=1) if len(segs_k) > 1 else segs_k[0]
        v = np.concatenate(segs_v, axis=1) if len(segs_v) > 1 else segs_v[0]
        k_exp = np.repeat(k, rep, axis=0)
        v_exp = np.repeat(v, rep, axis=0)
        scores = np.einsum("hld,hsd->hls", qf[b], k_exp) * scale
        if causal and L > 1:
            q_pos = (tl - L) + np.arange(L)[:, None]
            k_pos = np.arange(tl)[None, :]
            scores = np.where(k_pos <= q_pos, scores, -np.inf)
        m = np.max(scores, axis=-1, keepdims=True)
        valid = np.isfinite(m)
        safe_m = np.where(valid, m, 0.0)
        w = np.where(valid, np.exp(scores - safe_m), 0.0)
        denom = np.sum(w, axis=-1, keepdims=True)
        w = np.where(denom > 0.0, w / np.where(denom > 0.0, denom, 1.0), 0.0)
        outs.append(np.einsum("hls,hsd->hld", w, v_exp))
    return np.stack(outs, axis=0)


@pytest.mark.parametrize("dtype", [mx.uint8, mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("B,L", [(4, 1), (4, 4), (18, 2)])
def test_kv_append_batch_parity(dtype, B, L):
    rng = np.random.default_rng(11 + B + L)
    Hkv, D, cap = 2, 32, 32
    dsts = [mx.zeros((1, Hkv, cap, D), dtype=dtype) for _ in range(B)]
    if dtype == mx.uint8:
        x_np = rng.integers(0, 256, size=(B, Hkv, L, D), dtype=np.uint8)
        x_new = mx.array(x_np)
    else:
        x_new = mx.array(rng.standard_normal((B, Hkv, L, D)).astype(np.float32)).astype(
            dtype
        )
    offsets = [i % (cap - L + 1) for i in range(B)]
    mx.eval(dsts, x_new)

    outs = kq.kv_append_batch(dsts, x_new, offsets)
    mx.eval(outs)

    x_ref = np.array(x_new.astype(mx.float32))
    for b, off in enumerate(offsets):
        got = np.array(outs[b][0, :, off : off + L, :].astype(mx.float32))
        np.testing.assert_array_equal(got, x_ref[b])


def test_kv_append_batch_noncontiguous_and_empty():
    rng = np.random.default_rng(19)
    B, Hkv, L, D, cap = 3, 2, 2, 16, 12
    # Transposed non-contiguous buf and strided x.
    raw_bufs = [
        mx.array(rng.standard_normal((1, cap, Hkv, D)).astype(np.float32))
        .astype(mx.bfloat16)
        .transpose(0, 2, 1, 3)
        for _ in range(B)
    ]
    x_big = mx.array(rng.standard_normal((B, Hkv, L * 2, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    x_strided = x_big[:, :, ::2, :]
    mx.eval(raw_bufs, x_strided)

    offsets = [1, 4, 8]
    outs = kq.kv_append_batch(raw_bufs, x_strided, offsets)
    mx.eval(outs)
    x_ref = np.array(x_strided.astype(mx.float32))
    for b, off in enumerate(offsets):
        got = np.array(outs[b][0, :, off : off + L, :].astype(mx.float32))
        np.testing.assert_array_equal(got, x_ref[b])

    # Empty append (n == 0) is a no-op returning matching shapes.
    x_empty = mx.zeros((B, Hkv, 0, D), dtype=mx.bfloat16)
    outs_empty = kq.kv_append_batch(outs, x_empty, [0, 0, 0])
    mx.eval(outs_empty)
    for a, b_arr in zip(outs, outs_empty, strict=True):
        assert a.shape == b_arr.shape


def test_kv_append_batch_guards():
    dst = [mx.zeros((1, 2, 8, 16), dtype=mx.bfloat16)]
    x_new = mx.zeros((1, 2, 4, 16), dtype=mx.bfloat16)
    with pytest.raises(ValueError):
        kq.kv_append_batch(dst, x_new, [6])  # overflow capacity
    with pytest.raises(ValueError):
        kq.kv_append_batch(dst, x_new, [-1])  # negative offset
    with pytest.raises(ValueError):
        kq.kv_append_batch(dst, x_new, [0, 1])  # length mismatch
    with pytest.raises(ValueError):
        kq.kv_append_batch([], x_new, [])  # empty batch
    with pytest.raises(ValueError):
        kq.kv_append_batch(
            [mx.zeros((1, 2, 8, 16), dtype=mx.float16)], x_new, [0]
        )  # dtype mismatch
    with pytest.raises(ValueError):
        kq.kv_append_batch(
            [mx.zeros((1, 2, 8, 16), dtype=mx.int64)],
            mx.zeros((1, 2, 4, 16), dtype=mx.int64),
            [0],
        )  # 8-byte dtype unsupported
    with pytest.raises(ValueError):
        kq.kv_append_batch(
            [mx.zeros((1, 3, 8, 16), dtype=mx.bfloat16)], x_new, [0]
        )  # head mismatch


@pytest.mark.parametrize("kv_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("q_dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize(
    "B,D,L,causal",
    [(3, 256, 1, False), (6, 256, 4, True), (5, 128, 4, False), (2, 64, 3, True)],
)
def test_qsa_batch_dense_attend_parity(kv_dtype, q_dtype, B, D, L, causal):
    if q_dtype == mx.bfloat16 and kv_dtype == mx.float16:
        q_dtype = mx.float16
    rng = np.random.default_rng(23 + B + D + L)
    H, Hkv = 8, 2
    base_lens = [12, 0, 20, 7, 15, 0][:B]
    tail_lens = [5, 8, 0, 6, 4, 9][:B]
    total_lens = [b + t for b, t in zip(base_lens, tail_lens, strict=True)]

    k_bases, k_tails, v_bases, v_tails = [], [], [], []
    for bl, tl in zip(base_lens, tail_lens, strict=True):
        kb = mx.array(
            rng.standard_normal((1, Hkv, max(bl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        vb = mx.array(
            rng.standard_normal((1, Hkv, max(bl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        kt = mx.array(
            rng.standard_normal((1, Hkv, max(tl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        vt = mx.array(
            rng.standard_normal((1, Hkv, max(tl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        k_bases.append(kb)
        v_bases.append(vb)
        k_tails.append(kt)
        v_tails.append(vt)

    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(q_dtype)
    mx.eval(q, k_bases, k_tails, v_bases, v_tails)
    scale = 1.0 / math.sqrt(D)

    out = kq.qsa_batch_dense_attend(
        q,
        k_bases,
        k_tails,
        v_bases,
        v_tails,
        base_lens,
        total_lens,
        scale,
        causal=causal,
    )
    mx.eval(out)
    ref = _dense_ref(
        q, k_bases, k_tails, v_bases, v_tails, base_lens, total_lens, scale, causal
    )
    np.testing.assert_allclose(
        np.array(out.astype(mx.float32)), ref, rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("kv_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "H,Hkv,B,D,L,causal",
    [
        (16, 2, 4, 256, 1, False),
        (16, 2, 5, 256, 3, True),
        (12, 1, 2, 128, 1, False),
        (4, 2, 2, 96, 2, True),
        (2, 2, 2, 128, 1, False),
    ],
)
def test_qsa_batch_dense_attend_gqa_deep_parity(kv_dtype, H, Hkv, B, D, L, causal):
    rng = np.random.default_rng(101 + H + B + D + L)
    base_lens = [384, 512, 400, 0, 448][:B]
    tail_lens = [32, 0, 64, 420, 17][:B]
    total_lens = [b + t for b, t in zip(base_lens, tail_lens, strict=True)]

    k_bases, k_tails, v_bases, v_tails = [], [], [], []
    for bl, tl in zip(base_lens, tail_lens, strict=True):
        kb = mx.array(
            rng.standard_normal((1, Hkv, max(bl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        vb = mx.array(
            rng.standard_normal((1, Hkv, max(bl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        kt = mx.array(
            rng.standard_normal((1, Hkv, max(tl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        vt = mx.array(
            rng.standard_normal((1, Hkv, max(tl, 1), D)).astype(np.float32)
        ).astype(kv_dtype)
        k_bases.append(kb)
        v_bases.append(vb)
        k_tails.append(kt)
        v_tails.append(vt)

    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(kv_dtype)
    mx.eval(q, k_bases, k_tails, v_bases, v_tails)
    scale = 1.0 / math.sqrt(D)

    out = kq.qsa_batch_dense_attend(
        q,
        k_bases,
        k_tails,
        v_bases,
        v_tails,
        base_lens,
        total_lens,
        scale,
        causal=causal,
    )
    mx.eval(out)
    ref = _dense_ref(
        q, k_bases, k_tails, v_bases, v_tails, base_lens, total_lens, scale, causal
    )
    np.testing.assert_allclose(
        np.array(out.astype(mx.float32)), ref, rtol=2e-2, atol=2e-2
    )


def test_qsa_batch_dense_gqa_f32_mixed_and_env_guards(monkeypatch):
    """Covers float32 q on the GQA-shared dense path, mixed long + short/empty
    rows (including causal len < L), misaligned/non-contiguous KV at
    max_len >= 384, and KQ_QSA_DENSE_GQA / KQ_QSA_DENSE_GQA_MIN_LEN."""
    rng = np.random.default_rng(211)
    B, H, Hkv, L, D = 4, 12, 2, 4, 128
    # Row 0: deep (410), misaligned offset; Row 1: empty (0);
    # Row 2: short causal (2 < L); Row 3: deep (400), non-contiguous tail.
    flat_k = mx.array(
        rng.standard_normal((1 + Hkv * 410 * D,)).astype(np.float32)
    ).astype(mx.bfloat16)
    flat_v = mx.array(
        rng.standard_normal((1 + Hkv * 410 * D,)).astype(np.float32)
    ).astype(mx.bfloat16)
    kb0 = flat_k[1:].reshape(1, Hkv, 410, D)
    vb0 = flat_v[1:].reshape(1, Hkv, 410, D)
    kt0 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    vt0 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)

    z0 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    kb2 = mx.array(rng.standard_normal((1, Hkv, 2, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    vb2 = mx.array(rng.standard_normal((1, Hkv, 2, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    kt3 = (
        mx.array(rng.standard_normal((1, 400, Hkv, D)).astype(np.float32))
        .astype(mx.bfloat16)
        .transpose(0, 2, 1, 3)
    )
    vt3 = (
        mx.array(rng.standard_normal((1, 400, Hkv, D)).astype(np.float32))
        .astype(mx.bfloat16)
        .transpose(0, 2, 1, 3)
    )

    k_bases = [kb0, z0, kb2, z0]
    k_tails = [kt0, z0, z0, kt3]
    v_bases = [vb0, z0, vb2, z0]
    v_tails = [vt0, z0, z0, vt3]
    bls = [410, 0, 2, 0]
    lens = [410, 0, 2, 400]
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32))
    mx.eval(q, k_bases, k_tails, v_bases, v_tails)
    scale = 1.0 / math.sqrt(D)
    ref = _dense_ref(
        q, k_bases, k_tails, v_bases, v_tails, bls, lens, scale, causal=True
    )

    for gqa_flag, min_len in (("1", "384"), ("0", "384"), ("1", "512")):
        monkeypatch.setenv("KQ_QSA_DENSE_GQA", gqa_flag)
        monkeypatch.setenv("KQ_QSA_DENSE_GQA_MIN_LEN", min_len)
        out = kq.qsa_batch_dense_attend(
            q, k_bases, k_tails, v_bases, v_tails, bls, lens, scale, causal=True
        )
        mx.eval(out)
        np.testing.assert_allclose(
            np.array(out.astype(mx.float32)), ref, rtol=2e-2, atol=2e-2
        )


def test_qsa_batch_dense_attend_misaligned_noncontig_and_zero_cap():
    rng = np.random.default_rng(71)
    B, H, Hkv, L, D = 3, 4, 2, 2, 128
    # Row 0: byte-offset-misaligned row-contiguous slice (offset 2 bytes).
    flat_k = mx.array(
        rng.standard_normal((1 + Hkv * 10 * D,)).astype(np.float32)
    ).astype(mx.bfloat16)
    flat_v = mx.array(
        rng.standard_normal((1 + Hkv * 10 * D,)).astype(np.float32)
    ).astype(mx.bfloat16)
    kb0 = flat_k[1:].reshape(1, Hkv, 10, D)
    vb0 = flat_v[1:].reshape(1, Hkv, 10, D)
    kt0 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    vt0 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)

    # Row 1: zero-capacity base, non-contiguous tail.
    kb1 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    vb1 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    kt1 = (
        mx.array(rng.standard_normal((1, 6, Hkv, D)).astype(np.float32))
        .astype(mx.bfloat16)
        .transpose(0, 2, 1, 3)
    )
    vt1 = (
        mx.array(rng.standard_normal((1, 6, Hkv, D)).astype(np.float32))
        .astype(mx.bfloat16)
        .transpose(0, 2, 1, 3)
    )

    # Row 2: len == 0 (all-zero output).
    kb2 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    vb2 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    kt2 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)
    vt2 = mx.zeros((1, Hkv, 0, D), dtype=mx.bfloat16)

    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k_bases, k_tails = [kb0, kb1, kb2], [kt0, kt1, kt2]
    v_bases, v_tails = [vb0, vb1, vb2], [vt0, vt1, vt2]
    bls, lens = [10, 0, 0], [10, 6, 0]
    mx.eval(q, k_bases, k_tails, v_bases, v_tails)
    scale = 1.0 / math.sqrt(D)

    out = kq.qsa_batch_dense_attend(
        q, k_bases, k_tails, v_bases, v_tails, bls, lens, scale, causal=True
    )
    mx.eval(out)
    ref = _dense_ref(
        q, k_bases, k_tails, v_bases, v_tails, bls, lens, scale, causal=True
    )
    np.testing.assert_allclose(
        np.array(out.astype(mx.float32)), ref, rtol=2e-2, atol=2e-2
    )


def test_qsa_batch_dense_attend_guards():
    q = mx.zeros((1, 4, 1, 256), dtype=mx.bfloat16)
    kb = [mx.zeros((1, 2, 8, 256), dtype=mx.bfloat16)]
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(q, kb, kb, kb, kb, [9], [8], 1.0)
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(q, kb, kb, kb, kb, [-1], [4], 1.0)
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(q, kb, kb, kb, kb, [4], [3], 1.0)
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(
            mx.zeros((1, 0, 1, 256), dtype=mx.bfloat16), kb, kb, kb, kb, [4], [4], 1.0
        )  # H == 0
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(
            mx.zeros((1, 4, 1, 48), dtype=mx.bfloat16),
            [mx.zeros((1, 2, 8, 48), dtype=mx.bfloat16)],
            [mx.zeros((1, 2, 8, 48), dtype=mx.bfloat16)],
            [mx.zeros((1, 2, 8, 48), dtype=mx.bfloat16)],
            [mx.zeros((1, 2, 8, 48), dtype=mx.bfloat16)],
            [4],
            [4],
            1.0,
        )  # D not multiple of 32
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(
            mx.zeros((1, 4, 1, 288), dtype=mx.bfloat16),
            [mx.zeros((1, 2, 8, 288), dtype=mx.bfloat16)],
            [mx.zeros((1, 2, 8, 288), dtype=mx.bfloat16)],
            [mx.zeros((1, 2, 8, 288), dtype=mx.bfloat16)],
            [mx.zeros((1, 2, 8, 288), dtype=mx.bfloat16)],
            [4],
            [4],
            1.0,
        )  # D > 256
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(
            mx.zeros((1, 4, 1, 256), dtype=mx.float16), kb, kb, kb, kb, [4], [4], 1.0
        )  # q dtype mismatch
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(
            q,
            kb,
            kb,
            [mx.zeros((1, 2, 4, 256), dtype=mx.bfloat16)],
            kb,
            [4],
            [4],
            1.0,
        )  # kb/vb cap mismatch
    with pytest.raises(ValueError):
        kq.qsa_batch_dense_attend(
            mx.zeros((1, 5, 1, 256), dtype=mx.bfloat16),
            kb,
            kb,
            kb,
            kb,
            [4],
            [4],
            1.0,
        )  # H not divisible by Hkv


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="fuse_graph direct replay requires Metal.",
)
def test_gather_qmv_kq_direct_replay():
    """KQuantGatherQMVKQ is eligible for direct Metal fused-graph replay."""
    was = kq.env_cache(True)
    rng = np.random.default_rng(99)
    E, N, K, T, R = 8, 256, 256, 4, 2
    w_raw = mx.array((rng.standard_normal((E, N, K)) * 0.02).astype(np.float32))
    wq, _ = kq.quantize(w_raw, "q8_0")
    x = mx.array((rng.standard_normal((T, R, K)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    idx = mx.array(
        np.stack([rng.choice(E, R, False) for _ in range(T)]).astype(np.uint32)
    )
    mx.eval(wq, x, idx)

    x_in = mx.zeros_like(x)
    idx_in = mx.zeros_like(idx)
    y_rec = kq.gather_qmv_kq(x_in, wq, "q8_0", idx_in)
    rid = kq.fuse_graph([x_in, idx_in], [y_rec], direct=True)
    try:
        info = kq.fused_direct_info(rid)
        assert info.get("state") != "refused", info
        got = kq.fused_call(rid, [x, idx])[0]
        mx.eval(got)
        got2 = kq.fused_call(rid, [x, idx])[0]
        ref = kq.gather_qmv_kq(x, wq, "q8_0", idx)
        mx.eval(got2, ref)
        info2 = kq.fused_direct_info(rid)
        assert info2.get("state") == "replay", info2
        assert info2.get("replays", 0) >= 1, info2
        np.testing.assert_array_equal(
            np.array(got2.view(mx.uint16)), np.array(ref.view(mx.uint16))
        )
    finally:
        kq.fuse_release(rid)
        kq.env_cache(was)


_CORE_MOE_SNIPPET = r"""
import sys
import numpy as np
import mlx.core as mx
import mlx_kquant as kq

T = int(sys.argv[1])
rng = np.random.default_rng(43)
E, N, K, R = 12, 512, 256, 5
def wire(shape, c):
    w = mx.array((rng.standard_normal(shape) * 0.1).astype(np.float32))
    wq, _ = kq.quantize(w, c)
    mx.eval(wq)
    return wq
dw = wire((E, N, K), "q6_k")
sdw = wire((N, K), "q6_k")
inds = mx.array(np.stack([rng.permutation(E)[:R] for _ in range(T)]).astype(np.uint32))
h = mx.array((rng.standard_normal((T, R + 1, K)) * 0.02).astype(np.float16))
sc = mx.array(rng.uniform(0.05, 0.9, size=(T, R)).astype(np.float32))
mx.eval(kq.gather_qmv_mix_kq(h, dw, sdw, "q6_k", inds, sc, shexp_kquant_type="q6_k"))
print("\n".join(kq.kernel_keys()))
"""


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not kq.nax_available(),
    reason="NAX GPU core-count MoE defaults",
)
def test_over_40_core_moe_tile_and_shexp_dense_defaults():
    """Above 40 cores, KQ_MOE_TILE defaults off (grouped at T=8) and
    kq_moe_shexp_dense stands down for mix below 7 rows (no _os32 at T=6)."""
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}

    def keys_for(T, cores):
        r = subprocess.run(
            [sys.executable, "-c", _CORE_MOE_SNIPPET, str(T)],
            capture_output=True,
            text=True,
            env={**base_env, "KQ_GPU_CORES": str(cores)},
        )
        assert r.returncode == 0, r.stderr
        return [k for k in r.stdout.split() if "_gather_qmv_mix_" in k]

    k8_40 = keys_for(8, 40)
    k8_80 = keys_for(8, 80)
    assert any("_gather_qmv_mix_tl_" in k for k in k8_40), k8_40
    assert not any("_gather_qmv_mix_tl_" in k for k in k8_80), k8_80
    assert any("_gather_qmv_mix_grp_" in k for k in k8_80), k8_80

    k6_40 = keys_for(6, 40)
    k6_80 = keys_for(6, 80)
    assert any(k.endswith("_os32") for k in k6_40), k6_40
    assert not any(k.endswith("_os32") for k in k6_80), k6_80
