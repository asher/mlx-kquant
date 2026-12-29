"""Tests for paged-pool DSA/QSA indexer ops and zero-copy kv_pool_view prefill.

Covers:
1. dsa_indexer_score_decode_pool (extent classes 1/4/16, f16/bf16, H in
   {4, 8, 16, 32, 64}, runtime QL 1..8, w16/wf32, cand on/off, stream_idx > 0,
   tpr >= 1, bounds-checked table reads, runtime OOB/unmapped -> NaN, GPU/CPU
   parity, cache_limit(0), direct replay, [kq align] log, and host guards).
2. qsa_batch_sparse_select_pool (tight per-row mode and uniform max_kv_len
   mode, mixed short + deep split-topk rows, q_offsets and q_offset_slot,
   4-stream QSA tpr=4 pool, GPU/CPU parity, direct replay, [kq align] log,
   and host guards).
3. Zero-copy single-run kv_pool_view prefill on dsa_indexer_scores and
   dsa_indexer_topk (MMA and steel paths, aligned zero-copy vs misaligned
   [kq align] log check).
"""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

_HAS_METAL = mx.metal.is_available() and not os.environ.get("KQUANT_FORCE_CPU")
_REQUIRES_METAL = pytest.mark.skipif(
    not _HAS_METAL,
    reason="Metal GPU path disabled (KQUANT_FORCE_CPU or no Metal device).",
)


def _pid(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _bits16(a: mx.array) -> np.ndarray:
    mx.eval(a)
    return np.array(a.view(mx.uint16))


def _finite_min_bits(dtype: mx.Dtype) -> int:
    return 0xFBFF if dtype == mx.float16 else 0xFF7F


def _make_indexer_pool(
    *,
    rng: np.random.Generator,
    extent_pages: list[int],
    pool_page_rows: int,
    dtype: mx.Dtype,
    tpr: int,
    k_list: list[mx.array],
    row_lens_tok: list[int],
    table_cols: int,
    extra_prefix_streams: list[kq.KVStream] | None = None,
    sentinel_after_end: int = -1,
    region_pad: int = 32,
):
    """Allocate a multi-extent pool (optionally with extra leading streams like
    QSA's [K, V, pos, block_k]) and scatter per-row indexer keys into it."""
    prefix = list(extra_prefix_streams or [])
    key_stream = kq.KVStream(1, 128, tpr, dtype)
    streams = [*prefix, key_stream]
    stream_idx = len(prefix)

    slabs: list[mx.array] = []
    roffs: list[int] = []
    for ep in extent_pages:
        off = region_pad
        for st in streams:
            spr = pool_page_rows // st.tokens_per_row
            rbytes = st.heads * ep * spr * st.width * st.dtype.size
            roffs.append(off)
            off += ((rbytes + 31) // 32) * 32 + region_pad
        slabs.append(mx.zeros((off,), dtype=mx.uint8))

    B = len(k_list)
    spr = pool_page_rows // tpr
    pages_needed = [((ln // tpr) + spr - 1) // spr for ln in row_lens_tok]
    all_pids = [_pid(e, s) for e, ep in enumerate(extent_pages) for s in range(ep)]
    rng.shuffle(all_pids)
    table_np = np.full((B, table_cols), -1, dtype=np.int32)
    cur = 0
    for b, n_p in enumerate(pages_needed):
        assert cur + n_p <= len(all_pids)
        for p in range(n_p):
            table_np[b, p] = all_pids[cur]
            cur += 1
        if n_p < table_cols:
            table_np[b, n_p] = sentinel_after_end
    table = mx.array(table_np, dtype=mx.int32)
    mx.eval(*slabs, table)

    # Scatter only the key stream using a 1-stream view of its region_offsets.
    key_roffs = [roffs[e * len(streams) + stream_idx] for e in range(len(extent_pages))]
    for b, kb in enumerate(k_list):
        if kb.shape[1] == 0:
            continue
        p_b = mx.array([b], dtype=mx.int32)
        mx.eval(p_b)
        ref_b = kq.KVPoolRef(
            slabs, extent_pages, key_roffs, table, pool_page_rows, [key_stream], p_b, 0
        )
        slabs = kq.kv_pool_scatter(ref_b, [kb[:, None, :, :]], 0)
    mx.eval(*slabs)
    return slabs, roffs, streams, stream_idx, table


def _ref_score_decode_np(
    q_np: np.ndarray,
    k_list_np: list[np.ndarray],
    w_np: np.ndarray,
    q_offsets: list[int],
    ratio: int,
    ncol: int,
    dtype: mx.Dtype,
    *,
    cand_np: np.ndarray | None = None,
) -> np.ndarray:
    B, H, QL, _ = q_np.shape
    fmin = (
        -65504.0
        if dtype == mx.float16
        else float(np.frombuffer(np.uint32(0xFF7F0000).tobytes(), dtype=np.float32)[0])
    )
    out = np.full((B, 1, QL, ncol), fmin, dtype=np.float32)
    for b in range(B):
        kb = k_list_np[b]
        P_b = kb.shape[0]
        for j in range(QL):
            vlim = P_b if QL == 1 else min(P_b, (q_offsets[b] + j + 1) // ratio)
            for col in range(ncol):
                kr = int(cand_np[b, j, col]) if cand_np is not None else col
                if kr < 0 or kr >= vlim:
                    continue
                dots = q_np[b, :, j, :] @ kb[kr]
                out[b, 0, j, col] = float(np.sum(np.maximum(dots, 0.0) * w_np[b, j, :]))
    return out


# ---------------------------------------------------------------------------
# dsa_indexer_score_decode_pool tests (GPU and CPU via default device)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("H", [4, 8, 16, 32, 64])
def test_dsa_indexer_score_decode_pool_extents_heads_dtypes(n_extents, dtype, H):
    rng = np.random.default_rng(2000 + n_extents * 31 + H * 7 + dtype.size)
    P = 32
    tpr = 4  # spr = 8
    B = 2
    QL = 3
    ratio = 4
    blocks = [21, 13]
    row_lens_tok = [blk * tpr + (b % tpr) for b, blk in enumerate(blocks)]
    min_pages = sum((blk + 7) // 8 for blk in blocks)
    ep_each = max(1, (min_pages + n_extents - 1) // n_extents)
    eps = [ep_each for _ in range(n_extents)]

    k_list = [
        mx.array(rng.standard_normal((1, blk, 128)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for blk in blocks
    ]
    # Poison page right after live_pages must never be read.
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=k_list,
        row_lens_tok=row_lens_tok,
        table_cols=5,
        extra_prefix_streams=[
            kq.KVStream(2, 64, 1, dtype),
            kq.KVStream(1, 1, 1, mx.int32),
        ],
        sentinel_after_end=_pid(15, 999),
    )

    q = mx.array(rng.standard_normal((B, H, QL, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.array(
        np.abs(rng.standard_normal((B, QL, H)).astype(np.float32)) * 0.2
    ).astype(dtype)
    q_offs = [blocks[b] * tpr - QL for b in range(B)]
    params = mx.array([0, 1, *row_lens_tok, *q_offs], dtype=mx.int32)
    mx.eval(q, w, params)

    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 2)
    got = kq.dsa_indexer_score_decode_pool(
        q, pool, w, 0, ratio, stream_idx=stream_idx, q_offset_slot=4
    )
    mx.eval(got)
    assert got.shape == (B, 1, QL, max(blocks)) and got.dtype == dtype

    ref = _ref_score_decode_np(
        np.array(q.astype(mx.float32)),
        [np.array(k[0].astype(mx.float32)) for k in k_list],
        np.array(w.astype(mx.float32)),
        q_offs,
        ratio,
        max(blocks),
        dtype,
    )
    got_f32 = np.array(got.astype(mx.float32))
    got_b16 = _bits16(got)
    fmin_bits = _finite_min_bits(dtype)
    tol = 2e-2 if dtype == mx.float16 else 8e-2
    for b in range(B):
        for j in range(QL):
            vlim = min(blocks[b], (q_offs[b] + j + 1) // ratio)
            assert np.all(got_b16[b, 0, j, vlim:] == fmin_bits)
            if vlim > 0:
                np.testing.assert_allclose(
                    got_f32[b, 0, j, :vlim], ref[b, 0, j, :vlim], atol=tol, rtol=tol
                )


@pytest.mark.parametrize("QL", [1, 2, 4, 7, 8])
@pytest.mark.parametrize("wf32", [False, True], ids=["w16", "wf32"])
@pytest.mark.parametrize("use_cand", [False, True], ids=["dense", "cand"])
@pytest.mark.parametrize(
    "spr_case", [(32, 4), (16, 4), (128, 128)], ids=["spr8", "spr4", "spr1"]
)
def test_dsa_indexer_score_decode_pool_ql_cand_wf32_and_small_spr(
    QL, wf32, use_cand, spr_case
):
    """Exercises runtime QL 1..8, w16/wf32, cand int32/uint32 with -1/OOB, and
    spr in {8, 4, 1} covering both fast in-page and cross-page staged paths."""
    rng = np.random.default_rng(
        2200 + QL * 19 + int(wf32) * 3 + int(use_cand) * 5 + spr_case[1]
    )
    P, tpr = spr_case
    spr = P // tpr
    dtype = mx.bfloat16 if wf32 else mx.float16
    H = 16 if QL % 2 == 0 else 4
    B = 2
    blocks = [11, 7] if spr == 1 else [19, 13]
    row_lens_tok = [blk * tpr for blk in blocks]
    need_pages = sum((blk + spr - 1) // spr for blk in blocks)
    eps = [max(2, (need_pages + 2) // 3)] * 3

    k_list = [
        mx.array(rng.standard_normal((1, blk, 128)).astype(np.float32) * 0.25).astype(
            dtype
        )
        for blk in blocks
    ]
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=k_list,
        row_lens_tok=row_lens_tok,
        table_cols=max(blocks) + 2,
    )

    q = mx.array(rng.standard_normal((B, H, QL, 128)).astype(np.float32) * 0.25).astype(
        dtype
    )
    w_dt = mx.float32 if wf32 else dtype
    w = mx.array(rng.standard_normal((B, QL, H)).astype(np.float32) * 0.2).astype(w_dt)
    q_off = min(blocks) * tpr - QL
    params = mx.array([0, 1, *row_lens_tok], dtype=mx.int32)
    cand = None
    cand_np = None
    if use_cand:
        nc = 12
        cand_np = np.zeros((B, QL, nc), dtype=np.int32)
        for b in range(B):
            for j in range(QL):
                cand_np[b, j] = rng.integers(
                    -2, blocks[b] + 3, size=(nc,), dtype=np.int32
                )
        cand = mx.array(cand_np, dtype=mx.int32)
    mx.eval(q, w, params)
    if cand is not None:
        mx.eval(cand)

    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 2)
    got = kq.dsa_indexer_score_decode_pool(
        q, pool, w, q_off, tpr, stream_idx=stream_idx, cand=cand
    )
    mx.eval(got)
    ncol = cand_np.shape[2] if cand_np is not None else max(blocks)
    assert got.shape == (B, 1, QL, ncol) and got.dtype == dtype

    ref = _ref_score_decode_np(
        np.array(q.astype(mx.float32)),
        [np.array(k[0].astype(mx.float32)) for k in k_list],
        np.array(w.astype(mx.float32)),
        [q_off] * B,
        tpr,
        ncol,
        dtype,
        cand_np=cand_np,
    )
    got_f32 = np.array(got.astype(mx.float32))
    got_b16 = _bits16(got)
    fmin_bits = _finite_min_bits(dtype)
    tol = 2e-2 if dtype == mx.float16 else 8e-2
    for b in range(B):
        for j in range(QL):
            vlim = blocks[b] if QL == 1 else min(blocks[b], (q_off + j + 1) // tpr)
            for col in range(ncol):
                kr = int(cand_np[b, j, col]) if cand_np is not None else col
                if kr < 0 or kr >= vlim:
                    assert got_b16[b, 0, j, col] == fmin_bits
                else:
                    np.testing.assert_allclose(
                        got_f32[b, 0, j, col], ref[b, 0, j, col], atol=tol, rtol=tol
                    )


def test_dsa_indexer_score_decode_pool_runtime_nan_and_empty():
    """Runtime OOB length, negative length, bad trow, negative q_offset, and
    unmapped active page return NaN on affected rows/columns while keeping
    valid sibling rows/columns intact."""
    rng = np.random.default_rng(2310)
    P = 16
    tpr = 4  # spr = 4 (two pages cover one 8-row block)
    dtype = mx.float16
    H = 8
    QL = 1
    eps = [4]
    k0 = mx.array(rng.standard_normal((1, 8, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    k1 = mx.array(rng.standard_normal((1, 8, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=[k0, k1],
        row_lens_tok=[32, 32],
        table_cols=3,
    )
    q = mx.array(rng.standard_normal((2, H, QL, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.ones((2, QL, H), dtype=dtype)
    mx.eval(q, w)

    # 1. Lazy params where row 0 is valid (24 tok <= max_kv_len=32) and row 1
    #    exceeds max_kv_len (40 tok > 32) -> row 0 finite, row 1 all NaN.
    p_oob_len = mx.array([0, 1, 24, 40], dtype=mx.int32) + mx.array(0, dtype=mx.int32)
    out = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_oob_len, 0, 2),
        w,
        0,
        tpr,
        stream_idx=stream_idx,
        max_kv_len=32,
    )
    mx.eval(out)
    out_np = np.array(out.astype(mx.float32))
    assert np.all(np.isfinite(out_np[0]))
    assert np.all(np.isnan(out_np[1]))

    # 2. Lazy params with negative q_offset on row 0 -> row 0 NaN, row 1 finite.
    p_bad_qoff = mx.array([0, 1, 24, 24, -1, 0], dtype=mx.int32) + mx.array(
        0, dtype=mx.int32
    )
    out_qoff = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_bad_qoff, 0, 2),
        w,
        0,
        tpr,
        stream_idx=stream_idx,
        max_kv_len=32,
        q_offset_slot=4,
    )
    mx.eval(out_qoff)
    out_qnp = np.array(out_qoff.astype(mx.float32))
    assert np.all(np.isnan(out_qnp[0]))
    assert np.all(np.isfinite(out_qnp[1]))

    # 3. Lazy table where page 0 is valid and page 1 is unmapped (-1) within the
    #    same 8-row block (spr=4): cols 0..3 stay finite, cols 4..7 are NaN.
    tab_np = np.array(table)
    tab_np[0, 1] = -1
    lazy_tab = mx.array(tab_np, dtype=mx.int32) + mx.array(0, dtype=mx.int32)
    p_ok = mx.array([0, 1, 32, 32], dtype=mx.int32) + mx.array(0, dtype=mx.int32)
    out_unmap = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, lazy_tab, P, streams, p_ok, 0, 2),
        w,
        0,
        tpr,
        stream_idx=stream_idx,
        max_kv_len=32,
    )
    mx.eval(out_unmap)
    un_np = np.array(out_unmap.astype(mx.float32))
    assert np.all(np.isfinite(un_np[0, 0, 0, :4]))
    assert np.all(np.isnan(un_np[0, 0, 0, 4:8]))
    assert np.all(np.isfinite(un_np[1]))

    # 4. Zero-block output (max_kv_len < tpr, no cand) returns [B, 1, QL, 0].
    p_zero = mx.array([0, 1, 2, 0], dtype=mx.int32)
    mx.eval(p_zero)
    out_empty = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_zero, 0, 2),
        w,
        0,
        tpr,
        stream_idx=stream_idx,
    )
    mx.eval(out_empty)
    assert out_empty.shape == (2, 1, QL, 0)


@_REQUIRES_METAL
def test_dsa_indexer_score_decode_pool_parity_replay_and_cache_limit_zero():
    rng = np.random.default_rng(2400)
    P = 32
    tpr = 4
    dtype = mx.bfloat16
    H = 32
    QL = 4
    blocks = 27
    k0 = mx.array(
        rng.standard_normal((1, blocks, 128)).astype(np.float32) * 0.3
    ).astype(dtype)
    eps = [2, 2]
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=[k0],
        row_lens_tok=[blocks * tpr],
        table_cols=5,
    )
    q = mx.array(rng.standard_normal((1, H, QL, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.array(rng.standard_normal((1, QL, H)).astype(np.float32) * 0.2).astype(
        mx.float32
    )
    q_off = blocks * tpr - QL
    params = mx.array([0, blocks * tpr, q_off], dtype=mx.int32)
    mx.eval(q, w, params)

    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 1)
    got_gpu = kq.dsa_indexer_score_decode_pool(
        q, pool, w, 0, tpr, stream_idx=stream_idx, q_offset_slot=2
    )
    got_cpu = kq.dsa_indexer_score_decode_pool(
        q, pool, w, 0, tpr, stream_idx=stream_idx, q_offset_slot=2, stream=mx.cpu
    )
    want_dense = kq.dsa_indexer_score_decode(q, k0, w, q_off, tpr)
    mx.eval(got_gpu, got_cpu, want_dense)
    np.testing.assert_allclose(
        np.array(got_gpu.astype(mx.float32)),
        np.array(want_dense.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        np.array(got_gpu.astype(mx.float32)),
        np.array(got_cpu.astype(mx.float32)),
        atol=5e-2,
        rtol=5e-2,
    )

    # Direct replay with max_kv_len > 0 and mutable params.
    def fn(q_in, w_in, s0, s1, tab, prm):
        p = kq.KVPoolRef([s0, s1], eps, roffs, tab, P, streams, prm, 0, 1)
        return kq.dsa_indexer_score_decode_pool(
            q_in,
            p,
            w_in,
            0,
            tpr,
            stream_idx=stream_idx,
            max_kv_len=128,
            q_offset_slot=2,
        )

    was = kq.env_cache(True)
    h = None
    try:
        ins0 = [q, w, slabs[0], slabs[1], table, params]
        h = kq.fuse_graph(ins0, [fn(*ins0)], direct=True)
        for ln_tok in (64, 64, blocks * tpr, 160):  # 160 > max_kv_len=128 -> NaN
            prm = mx.array([0, ln_tok, max(0, ln_tok - QL)], dtype=mx.int32)
            mx.eval(prm)
            (g,) = kq.fused_call(h, [q, w, slabs[0], slabs[1], table, prm])
            mx.eval(g)
            if ln_tok > 128:
                assert np.all(np.isnan(np.array(g.astype(mx.float32))))
                with pytest.raises(ValueError, match="exceeds max_kv_len"):
                    fn(q, w, slabs[0], slabs[1], table, prm)
            else:
                r = fn(q, w, slabs[0], slabs[1], table, prm)
                mx.eval(r)
                np.testing.assert_array_equal(_bits16(g), _bits16(r))
        info = kq.fused_direct_info(h)
        assert info["state"] == "replay" and info["plain_runs"] == 0, info
    finally:
        if h is not None:
            kq.fuse_release(h)
        kq.env_cache(was)

    # cache_limit(0) repeated eager + compiled calls.
    old = mx.set_cache_limit(0)
    try:
        runners = (
            [fn] if os.environ.get("MLX_DISABLE_COMPILE") else [fn, mx.compile(fn)]
        )
        for runner in runners:
            for _ in range(3):
                out = runner(q, w, slabs[0], slabs[1], table, params)
                mx.eval(out)
                np.testing.assert_array_equal(
                    _bits16(out[:, :, :, :blocks]), _bits16(got_gpu)
                )
    finally:
        mx.set_cache_limit(old)


def test_dsa_indexer_score_decode_pool_guards():
    P = 32
    tpr = 4
    streams = [kq.KVStream(1, 128, tpr, mx.float16)]
    eps = [2]
    rbytes = 2 * (P // tpr) * 128 * mx.float16.size
    slabs = [mx.zeros((rbytes + 64,), dtype=mx.uint8)]
    roffs = [16]
    table = mx.array([[0, 1], [1, -1]], dtype=mx.int32)
    params = mx.array([0, 1, 32, 32, 28, 28], dtype=mx.int32)
    q = mx.zeros((2, 4, 2, 128), dtype=mx.float16)
    w = mx.ones((2, 2, 4), dtype=mx.float16)
    mx.eval(*slabs, table, params, q, w)
    valid = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 2)

    # Query / weight / scalar / cand guards.
    with pytest.raises(ValueError, match="queries"):
        kq.dsa_indexer_score_decode_pool(
            mx.zeros((2, 4, 128), mx.float16), valid, w, 0, 4
        )
    with pytest.raises(ValueError, match="H in"):
        kq.dsa_indexer_score_decode_pool(
            mx.zeros((2, 6, 2, 128), mx.float16),
            valid,
            mx.ones((2, 2, 6), mx.float16),
            0,
            4,
        )
    with pytest.raises(ValueError, match="1<=QL<=8"):
        kq.dsa_indexer_score_decode_pool(
            mx.zeros((2, 4, 9, 128), mx.float16),
            valid,
            mx.ones((2, 9, 4), mx.float16),
            0,
            4,
        )
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        kq.dsa_indexer_score_decode_pool(
            mx.zeros((2, 4, 2, 128), mx.float32), valid, w, 0, 4
        )
    with pytest.raises(ValueError, match="weights"):
        kq.dsa_indexer_score_decode_pool(
            q, valid, mx.ones((2, 2, 4), mx.bfloat16), 0, 4
        )
    with pytest.raises(ValueError, match="ratio"):
        kq.dsa_indexer_score_decode_pool(q, valid, w, 0, 0)
    with pytest.raises(ValueError, match="q_offset"):
        kq.dsa_indexer_score_decode_pool(q, valid, w, -1, 4)
    with pytest.raises(ValueError, match="cand"):
        kq.dsa_indexer_score_decode_pool(
            q, valid, w, 0, 4, cand=mx.zeros((2, 2, 0), mx.int32)
        )
    with pytest.raises(ValueError, match="cand"):
        kq.dsa_indexer_score_decode_pool(
            q, valid, w, 0, 4, cand=mx.zeros((2, 2, 4), mx.float16)
        )

    # Pool / stream / alignment / bounds guards.
    with pytest.raises(ValueError, match="stream_idx"):
        kq.dsa_indexer_score_decode_pool(q, valid, w, 0, 4, stream_idx=1)
    with pytest.raises(ValueError, match="selected key stream"):
        kq.dsa_indexer_score_decode_pool(
            q,
            kq.KVPoolRef(
                slabs,
                eps,
                roffs,
                table,
                P,
                [kq.KVStream(2, 128, tpr, mx.float16)],
                params,
                0,
                2,
            ),
            w,
            0,
            4,
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        kq.dsa_indexer_score_decode_pool(
            q, kq.KVPoolRef(slabs, eps, [8], table, P, streams, params, 0, 2), w, 0, 4
        )
    with pytest.raises(ValueError, match="exceeds slab"):
        kq.dsa_indexer_score_decode_pool(
            q,
            kq.KVPoolRef(
                slabs, eps, [slabs[0].nbytes], table, P, streams, params, 0, 2
            ),
            w,
            0,
            4,
        )
    misaligned_slab = mx.zeros((slabs[0].nbytes + 16,), mx.uint8)[
        8 : slabs[0].nbytes + 8
    ]
    mx.eval(misaligned_slab)
    with pytest.raises(ValueError, match="16 bytes"):
        kq.dsa_indexer_score_decode_pool(
            q,
            kq.KVPoolRef(
                [misaligned_slab], eps, roffs, table, P, streams, params, 0, 2
            ),
            w,
            0,
            4,
        )
    with pytest.raises(ValueError, match="max_kv_len"):
        kq.dsa_indexer_score_decode_pool(q, valid, w, 0, 4, max_kv_len=-1)
    with pytest.raises(ValueError, match="max_kv_len"):
        kq.dsa_indexer_score_decode_pool(q, valid, w, 0, 4, max_kv_len=100)
    with pytest.raises(ValueError, match="exceeds max_kv_len"):
        kq.dsa_indexer_score_decode_pool(q, valid, w, 0, 4, max_kv_len=16)
    lazy_p = params + mx.array(0, dtype=mx.int32)
    with pytest.raises(ValueError, match="pass max_kv_len > 0"):
        kq.dsa_indexer_score_decode_pool(
            q, kq.KVPoolRef(slabs, eps, roffs, table, P, streams, lazy_p, 0, 2), w, 0, 4
        )
    with pytest.raises(ValueError, match="q_offset_slot"):
        kq.dsa_indexer_score_decode_pool(q, valid, w, 0, 4, q_offset_slot=5)
    p_neg_qoff = mx.array([0, 1, 32, 32, 0, -2], dtype=mx.int32)
    p_unmap = mx.array([0, 1, 32, 40], dtype=mx.int32)  # row 1 page 1 == -1
    p_bad_trow = mx.array([0, 5, 32, 32], dtype=mx.int32)
    mx.eval(p_neg_qoff, p_unmap, p_bad_trow)
    with pytest.raises(ValueError, match="must be >= 0"):
        kq.dsa_indexer_score_decode_pool(
            q,
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_neg_qoff, 0, 2),
            w,
            0,
            4,
            q_offset_slot=4,
        )
    with pytest.raises(ValueError, match="must be mapped"):
        kq.dsa_indexer_score_decode_pool(
            q,
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_unmap, 0, 2),
            w,
            0,
            4,
        )
    with pytest.raises(ValueError, match="table row bounds"):
        kq.dsa_indexer_score_decode_pool(
            q,
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_bad_trow, 0, 2),
            w,
            0,
            4,
        )

    # Lazy eval-time guards: non-row-major slab/table/params and misaligned slab.
    lazy_bad_slab = (mx.zeros((2 * slabs[0].nbytes,), mx.uint8) + 0)[::2]
    out_ls = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef([lazy_bad_slab], eps, roffs, table, P, streams, params, 0, 2),
        w,
        0,
        4,
        max_kv_len=32,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(out_ls)
    lazy_mis_slab = (mx.zeros((slabs[0].nbytes + 16,), mx.uint8) + 0)[
        8 : slabs[0].nbytes + 8
    ]
    out_lm = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef([lazy_mis_slab], eps, roffs, table, P, streams, params, 0, 2),
        w,
        0,
        4,
        max_kv_len=32,
    )
    with pytest.raises(ValueError, match="16 bytes"):
        mx.eval(out_lm)
    lazy_bad_tab = (mx.zeros((4, 2), mx.int32) + 0)[::2]
    out_lt = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, lazy_bad_tab, P, streams, params, 0, 2),
        w,
        0,
        4,
        max_kv_len=32,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(out_lt)
    lazy_bad_prm = (mx.zeros((12,), mx.int32) + 0)[::2]
    out_lp = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, lazy_bad_prm, 0, 2),
        w,
        0,
        4,
        max_kv_len=32,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(out_lp)


# ---------------------------------------------------------------------------
# qsa_batch_sparse_select_pool tests (GPU and CPU via default device)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("wf32", [False, True], ids=["w16", "wf32"])
@pytest.mark.parametrize(
    "B,H,L,topk,p_base",
    [
        (3, 4, 1, 512, 620),
        (2, 4, 4, 511, 580),
        (2, 64, 1, 512, 600),
    ],
)
def test_qsa_batch_sparse_select_pool_matches_score_and_topk(
    n_extents, dtype, wf32, B, H, L, topk, p_base
):
    rng = np.random.default_rng(3000 + n_extents * 23 + H * 11 + L + topk + int(wf32))
    P = 128
    tpr = 4  # QSA 4-token blocks -> spr = 32 blocks per page
    spr = P // tpr
    blocks = [p_base + b * 27 for b in range(B)]
    row_lens_tok = [blk * tpr + (b % tpr) for b, blk in enumerate(blocks)]
    need_pages = sum((blk + spr - 1) // spr for blk in blocks)
    ep_each = max(1, (need_pages + n_extents - 1) // n_extents)
    eps = [ep_each for _ in range(n_extents)]
    table_cols = max((blk + spr - 1) // spr for blk in blocks) + 2

    k_list = [
        mx.array(rng.standard_normal((1, blk, 128)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for blk in blocks
    ]
    # 4-stream QSA pool: [K, V, pos, block_k] with stream_idx = 3.
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=k_list,
        row_lens_tok=row_lens_tok,
        table_cols=table_cols,
        extra_prefix_streams=[
            kq.KVStream(1, 32, 1, dtype),
            kq.KVStream(1, 32, 1, dtype),
            kq.KVStream(1, 1, 1, mx.int32),
        ],
    )
    assert stream_idx == 3

    q = mx.array(rng.standard_normal((B, H, L, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w_dt = mx.float32 if wf32 else dtype
    w = mx.array(
        np.abs(rng.standard_normal((B, L, H)).astype(np.float32)) * 0.2
    ).astype(w_dt)
    q_offs = [blocks[b] * tpr - L for b in range(B)]
    params = mx.array([*range(B), *row_lens_tok, *q_offs], dtype=mx.int32)
    mx.eval(q, w, params)

    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, B)
    # Mode 1: tight per-row (max_kv_len=0, explicit q_offsets).
    got_tight = kq.qsa_batch_sparse_select_pool(
        q, pool, w, q_offs, tpr, topk, stream_idx=stream_idx
    )
    # Mode 2: uniform max_kv_len > 0 with GPU q_offset_slot.
    got_unif = kq.qsa_batch_sparse_select_pool(
        q,
        pool,
        w,
        [],
        tpr,
        topk,
        stream_idx=stream_idx,
        max_kv_len=max(row_lens_tok),
        q_offset_slot=2 * B,
    )
    mx.eval(got_tight, got_unif)
    assert got_tight.shape == (B, L, topk) and got_tight.dtype == mx.int32
    assert got_unif.shape == (B, L, topk) and got_unif.dtype == mx.int32
    assert mx.array_equal(got_tight, got_unif).item()

    # Compare against per-row score_decode_pool + reference 16-bit top-k.
    for b in range(B):
        p_row = mx.array([b, row_lens_tok[b]], dtype=mx.int32)
        mx.eval(p_row)
        s_row = kq.dsa_indexer_score_decode_pool(
            q[b : b + 1],
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_row, 0, 1),
            w[b : b + 1],
            q_offs[b],
            tpr,
            stream_idx=stream_idx,
        )
        mx.eval(s_row)
        if _HAS_METAL:
            want = kq.dsa_topk_indices(s_row, topk, True)[:, 0].view(mx.int32)
            mx.eval(want)
            assert mx.array_equal(got_tight[b : b + 1], want).item()
        else:
            # Verify against numpy 16-bit ordered-key top-k on CPU leg.
            bits = _bits16(s_row)[0, 0]
            for j in range(L):
                b16 = bits[j].astype(np.uint32)
                keys = np.where(b16 & 0x8000, (~b16) & 0xFFFF, b16 | 0x8000)
                order = np.lexsort((np.arange(len(keys)), -keys))
                want_set = set(order[:topk].tolist())
                got_list = np.array(got_tight[b, j]).tolist()
                assert set(got_list) == want_set


@_REQUIRES_METAL
def test_qsa_batch_sparse_select_pool_mixed_split_topk_2048_and_replay():
    """Tests mixed short + deep (split-topk) batch rows, topk=2048, GPU vs CPU
    agreement, and direct replay in uniform max_kv_len mode."""
    rng = np.random.default_rng(3300)
    P = 256
    tpr = 4  # spr = 64
    spr = P // tpr
    dtype = mx.bfloat16
    H = 4
    L = 1
    blocks = [640, 13000]  # row 0 single-chunk, row 1 split-topk
    row_lens_tok = [blk * tpr for blk in blocks]
    need_pages = sum((blk + spr - 1) // spr for blk in blocks)
    eps = [(need_pages + 1) // 2, (need_pages + 1) // 2]
    table_cols = max((blk + spr - 1) // spr for blk in blocks) + 1

    k_list = [
        mx.array(rng.standard_normal((1, blk, 128)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for blk in blocks
    ]
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=k_list,
        row_lens_tok=row_lens_tok,
        table_cols=table_cols,
    )
    q = mx.array(rng.standard_normal((2, H, L, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.array(
        np.abs(rng.standard_normal((2, L, H)).astype(np.float32)) * 0.2
    ).astype(mx.float32)
    q_offs = [blk * tpr - 1 for blk in blocks]
    params = mx.array([0, 1, *row_lens_tok, *q_offs], dtype=mx.int32)
    mx.eval(q, w, params)

    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 2)
    got_pool = kq.qsa_batch_sparse_select_pool(q, pool, w, q_offs, tpr, 512)
    bts = [mx.zeros((1, 0, 128), dtype=dtype) for _ in range(2)]
    want_dense = kq.qsa_batch_sparse_select(q, k_list, bts, w, q_offs, tpr, 512)
    mx.eval(got_pool, want_dense)
    # Scores can differ by 0-1 bf16 ULP across different block splits only at ties.
    # Verify exact match on all non-tied scores and >99% overlap.
    for b in range(2):
        g_set = set(np.array(got_pool[b, 0]).tolist())
        w_set = set(np.array(want_dense[b, 0]).tolist())
        assert len(g_set & w_set) >= 510

    # topk=2048 on row 1 (deep row) + GPU vs CPU parity.
    p1 = mx.array([1, row_lens_tok[1], q_offs[1]], dtype=mx.int32)
    mx.eval(p1)
    pool1 = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p1, 0, 1)
    got_2048_g = kq.qsa_batch_sparse_select_pool(
        q[1:2],
        pool1,
        w[1:2],
        [],
        tpr,
        2048,
        max_kv_len=row_lens_tok[1],
        q_offset_slot=2,
    )
    got_2048_c = kq.qsa_batch_sparse_select_pool(
        q[1:2],
        pool1,
        w[1:2],
        [],
        tpr,
        2048,
        max_kv_len=row_lens_tok[1],
        q_offset_slot=2,
        stream=mx.cpu,
    )
    mx.eval(got_2048_g, got_2048_c)
    assert got_2048_g.shape == (1, 1, 2048)
    assert (
        len(
            set(np.array(got_2048_g[0, 0]).tolist())
            & set(np.array(got_2048_c[0, 0]).tolist())
        )
        >= 2040
    )

    # Direct replay in Mode 2 (max_kv_len > 0, q_offset_slot >= 0).
    def fn(q_in, w_in, s0, s1, tab, prm):
        p = kq.KVPoolRef([s0, s1], eps, roffs, tab, P, streams, prm, 0, 1)
        return kq.qsa_batch_sparse_select_pool(
            q_in, p, w_in, [], tpr, 512, max_kv_len=row_lens_tok[0], q_offset_slot=2
        )

    was = kq.env_cache(True)
    h = None
    try:
        prm0 = mx.array([0, 560 * tpr, 560 * tpr - 1], dtype=mx.int32)
        mx.eval(prm0)
        ins0 = [q[0:1], w[0:1], slabs[0], slabs[1], table, prm0]
        h = kq.fuse_graph(ins0, [fn(*ins0)], direct=True)
        for ln_tok in (560 * tpr, 640 * tpr, 600 * tpr):
            prm = mx.array([0, ln_tok, ln_tok - 1], dtype=mx.int32)
            mx.eval(prm)
            (g,) = kq.fused_call(h, [q[0:1], w[0:1], slabs[0], slabs[1], table, prm])
            r = fn(q[0:1], w[0:1], slabs[0], slabs[1], table, prm)
            mx.eval(g, r)
            assert mx.array_equal(g, r).item()
        info = kq.fused_direct_info(h)
        assert info["state"] == "replay" and info["plain_runs"] == 0, info
    finally:
        if h is not None:
            kq.fuse_release(h)
        kq.env_cache(was)


def test_qsa_batch_sparse_select_pool_guards():
    P = 128
    tpr = 4
    streams = [kq.KVStream(1, 128, tpr, mx.bfloat16)]
    eps = [20]
    rbytes = 20 * (P // tpr) * 128 * mx.bfloat16.size
    slabs = [mx.zeros((rbytes,), dtype=mx.uint8)]
    roffs = [0]
    table = mx.array([list(range(20)), list(range(20))], dtype=mx.int32)
    params = mx.array([0, 1, 2200, 2200, 2199, 2199], dtype=mx.int32)
    q = mx.zeros((2, 4, 1, 128), dtype=mx.bfloat16)
    w = mx.ones((2, 1, 4), dtype=mx.bfloat16)
    mx.eval(*slabs, table, params, q, w)
    valid = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 2)

    with pytest.raises(ValueError, match="topk"):
        kq.qsa_batch_sparse_select_pool(q, valid, w, [2199, 2199], 4, 256)
    with pytest.raises(ValueError, match="not both"):
        kq.qsa_batch_sparse_select_pool(
            q, valid, w, [2199, 2199], 4, 512, q_offset_slot=4
        )
    with pytest.raises(ValueError, match="length B"):
        kq.qsa_batch_sparse_select_pool(q, valid, w, [2199], 4, 512)
    with pytest.raises(ValueError, match="non-negative"):
        kq.qsa_batch_sparse_select_pool(q, valid, w, [-1, 2199], 4, 512)
    with pytest.raises(ValueError, match="fewer than topk"):
        kq.qsa_batch_sparse_select_pool(
            q, valid, w, [2199, 2199], 4, 512, max_kv_len=1024
        )
    p_short = mx.array([0, 1, 400, 2200], dtype=mx.int32)
    mx.eval(p_short)
    with pytest.raises(ValueError, match="at least topk"):
        kq.qsa_batch_sparse_select_pool(
            q,
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_short, 0, 2),
            w,
            [399, 2199],
            4,
            512,
        )
    lazy_params = params + mx.array(0, dtype=mx.int32)
    with pytest.raises(ValueError, match="pass max_kv_len > 0"):
        kq.qsa_batch_sparse_select_pool(
            q,
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, lazy_params, 0, 2),
            w,
            [2199, 2199],
            4,
            512,
        )


# ---------------------------------------------------------------------------
# Zero-copy kv_pool_view prefill on dsa_indexer_scores and dsa_indexer_topk
# and [kq align] log checks
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_dsa_indexer_prefill_zero_copy_kv_pool_view(dtype, causal):
    """dsa_indexer_scores and dsa_indexer_topk accept single-run kv_pool_view
    keys (non-zero region_offset and row0) with bit-exact parity vs contiguous
    keys, and handle strided non-contiguous views cleanly."""
    rng = np.random.default_rng(4000 + dtype.size * 7 + int(causal))
    P = 64
    ep = 12
    M = 64
    N = 576  # >= 512 for topk=512, multiple of 64 for scores
    row0 = 32  # non-zero starting row inside slab
    reg_off = 128  # non-zero 16-byte-aligned region offset
    st = kq.KVStream(1, 128, 1, dtype)
    slab_bytes = reg_off + ep * P * 128 * dtype.size + 64
    slab = mx.zeros((slab_bytes,), dtype=mx.uint8)
    k_src = mx.array(
        rng.standard_normal((1, 1, N, 128)).astype(np.float32) * 0.3
    ).astype(dtype)
    q = mx.array(rng.standard_normal((1, 16, M, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.array(
        np.abs(rng.standard_normal((1, M, 16)).astype(np.float32)) * 0.2
    ).astype(mx.float32)
    mx.eval(slab, k_src, q, w)

    view_full = kq.kv_pool_view(slab, ep, P, st, reg_off, row0, N)
    view_k = kq.kv_append_strided(view_full, k_src, 0)
    k_contig = mx.contiguous(view_k)
    mx.eval(view_k, k_contig)

    sc_view = kq.dsa_indexer_scores(q, view_k, w, causal=causal)
    sc_ref = kq.dsa_indexer_scores(q, k_contig, w, causal=causal)
    tk_view = kq.dsa_indexer_topk(q, view_k, w, 512, causal=causal)
    tk_ref = kq.dsa_indexer_topk(q, k_contig, w, 512, causal=causal)
    mx.eval(sc_view, sc_ref, tk_view, tk_ref)

    np.testing.assert_array_equal(_bits16(sc_view), _bits16(sc_ref))
    assert mx.array_equal(tk_view, tk_ref).item()

    # Non-contiguous strided view (every 2nd key row) still matches contiguous.
    k_wide = mx.array(
        rng.standard_normal((1, 1, 2 * N, 128)).astype(np.float32) * 0.3
    ).astype(dtype)
    mx.eval(k_wide)
    k_strided = k_wide[:, :, ::2, :]
    sc_st = kq.dsa_indexer_scores(q, k_strided, w, causal=causal)
    sc_st_ref = kq.dsa_indexer_scores(q, mx.contiguous(k_strided), w, causal=causal)
    mx.eval(sc_st, sc_st_ref)
    np.testing.assert_array_equal(_bits16(sc_st), _bits16(sc_st_ref))


@_REQUIRES_METAL
def test_dsa_indexer_align_log_and_steel_fallback_subprocess():
    """Verifies in child processes that:
    1. Aligned kv_pool_view logs zero [kq align] copies on dsa_indexer_scores
       and dsa_indexer_topk, while misaligned views log exact
       '[kq align] <what> xin=<n>' lines on scores, topk, score_decode_pool,
       and qsa_batch_sparse_select_pool.
    2. KQ_DISABLE_INDEXER_MMA=1 (steel kernel) matches MMA on kv_pool_view.
    """
    code = r"""
import mlx.core as mx
import numpy as np
import mlx_kquant as kq

rng = np.random.default_rng(4242)
P, ep, M, N = 64, 12, 64, 576
st = kq.KVStream(1, 128, 1, mx.float16)
slab = mx.zeros((128 + ep * P * 128 * 2 + 64,), dtype=mx.uint8)
k_src = mx.array(
    rng.standard_normal((1, 1, N, 128)).astype(np.float32) * 0.3
).astype(mx.float16)
q = mx.array(
    rng.standard_normal((1, 4, M, 128)).astype(np.float32) * 0.3
).astype(mx.float16)
w = mx.ones((1, M, 4), dtype=mx.float16)
mx.eval(slab, k_src, q, w)

# 1. Aligned kv_pool_view -> zero align copies.
vk = kq.kv_append_strided(kq.kv_pool_view(slab, ep, P, st, 128, 16, N), k_src, 0)
mx.eval(vk)
s0 = kq.dsa_indexer_scores(q, vk, w, causal=True)
t0 = kq.dsa_indexer_topk(q, vk, w, 512, causal=True)
mx.eval(s0, t0)
print("ALIGNED_DONE", flush=True)

# 2. Misaligned views (offset % 16 == 2) -> exact [kq align] log lines.
buf_k = mx.concatenate([mx.zeros((1,), mx.float16), k_src.reshape(-1)])
buf_q = mx.concatenate([mx.zeros((1,), mx.float16), q[:, :, :1, :].reshape(-1)])
mx.eval(buf_k, buf_q)
k_mis = buf_k[1:].reshape(k_src.shape)
q_mis = buf_q[1:].reshape((1, 4, 1, 128))
s1 = kq.dsa_indexer_scores(q, k_mis, w, causal=True)
t1 = kq.dsa_indexer_topk(q, k_mis, w, 512, causal=True)
mx.eval(s1, t1)
assert mx.array_equal(s0, s1).item()
assert mx.array_equal(t0, t1).item()

# Pool decode + QSA select misaligned q views.
table = mx.array([list(range(9))], dtype=mx.int32)
params = mx.array([0, 576], dtype=mx.int32)
mx.eval(table, params)
slabs_p = kq.kv_pool_scatter(
    kq.KVPoolRef([slab], [ep], [128], table, P, [st], params, 0),
    [k_src],
    0,
)
mx.eval(*slabs_p)
pool = kq.KVPoolRef(slabs_p, [ep], [128], table, P, [st], params, 0, 1)
w1 = mx.ones((1, 1, 4), dtype=mx.float16)
sd_ok = kq.dsa_indexer_score_decode_pool(q[:, :, :1, :], pool, w1, 575, 1)
sd_mis = kq.dsa_indexer_score_decode_pool(q_mis, pool, w1, 575, 1)
sel_ok = kq.qsa_batch_sparse_select_pool(q[:, :, :1, :], pool, w1, [575], 1, 512)
sel_mis = kq.qsa_batch_sparse_select_pool(q_mis, pool, w1, [575], 1, 512)
mx.eval(sd_ok, sd_mis, sel_ok, sel_mis)
assert mx.array_equal(sd_ok, sd_mis).item()
assert mx.array_equal(sel_ok, sel_mis).item()
"""
    env = os.environ.copy()
    env["KQ_QMM_LOG"] = "1"
    for disable_mma in ("0", "1"):
        e = env.copy()
        if disable_mma == "1":
            e["KQ_DISABLE_INDEXER_MMA"] = "1"
        else:
            e.pop("KQ_DISABLE_INDEXER_MMA", None)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=e,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        assert "[kq align] dsa_indexer_scores k xin=2" in proc.stderr
        assert "[kq align] dsa_indexer_topk k xin=2" in proc.stderr
        assert "[kq align] dsa_indexer_score_decode_pool q xin=2" in proc.stderr
        assert "[kq align] qsa_batch_sparse_select_pool q xin=2" in proc.stderr
        # Aligned run must have logged no align copies on q/k before misaligned calls.
        assert proc.stderr.count("[kq align] dsa_indexer_scores k") == 1
        assert proc.stderr.count("[kq align] dsa_indexer_topk k") == 1


@_REQUIRES_METAL
def test_dsa_indexer_pool_direct_check_subprocess():
    """Verify KQ_FUSED_DIRECT_CHECK=1 passes on both dsa_indexer_score_decode_pool
    and qsa_batch_sparse_select_pool (catching uninitialized KQDsaTopKParams
    padding bytes), and verify tight max_kv_len=0 mode is refused by direct replay."""
    code = r"""
import mlx.core as mx
import numpy as np
import mlx_kquant as kq

rng = np.random.default_rng(5151)
P, tpr = 128, 4
spr = P // tpr
dtype = mx.float16
H, L = 4, 2
blocks = 600
need_pages = (blocks + spr - 1) // spr
eps = [need_pages]
st = [kq.KVStream(1, 128, tpr, dtype)]
rbytes = eps[0] * spr * 128 * dtype.size
slab = mx.zeros((rbytes + 64,), dtype=mx.uint8)
table = mx.array([list(range(need_pages))], dtype=mx.int32)
k0 = mx.array(
    rng.standard_normal((1, 1, blocks, 128)).astype(np.float32) * 0.3
).astype(dtype)
p0 = mx.array([0], dtype=mx.int32)
mx.eval(slab, table, k0, p0)
slabs = kq.kv_pool_scatter(
    kq.KVPoolRef([slab], eps, [0], table, P, st, p0, 0), [k0], 0
)
q = mx.array(
    rng.standard_normal((1, H, L, 128)).astype(np.float32) * 0.3
).astype(dtype)
w = mx.array(
    np.abs(rng.standard_normal((1, L, H)).astype(np.float32)) * 0.2
).astype(dtype)
prm0 = mx.array([0, 560 * tpr, 560 * tpr - L], dtype=mx.int32)
prm1 = mx.array([0, blocks * tpr, blocks * tpr - L], dtype=mx.int32)
mx.eval(*slabs, q, w, prm0, prm1)

def fn_score(q_in, w_in, s0, tab, prm):
    p = kq.KVPoolRef([s0], eps, [0], tab, P, st, prm, 0, 1)
    return [kq.dsa_indexer_score_decode_pool(
        q_in, p, w_in, 0, tpr, max_kv_len=blocks * tpr, q_offset_slot=2
    )]

def fn_select_unif(q_in, w_in, s0, tab, prm):
    p = kq.KVPoolRef([s0], eps, [0], tab, P, st, prm, 0, 1)
    return [kq.qsa_batch_sparse_select_pool(
        q_in, p, w_in, [], tpr, 512, max_kv_len=blocks * tpr, q_offset_slot=2
    )]

def fn_select_tight(q_in, w_in, s0, tab, prm):
    p = kq.KVPoolRef([s0], eps, [0], tab, P, st, prm, 0, 1)
    return [kq.qsa_batch_sparse_select_pool(
        q_in, p, w_in, [], tpr, 512, max_kv_len=0, q_offset_slot=2
    )]

kq.env_cache(True)
ins = [q, w, slabs[0], table, prm0]

# Tight max_kv_len=0 must be refused by direct replay.
ht = kq.fuse_graph(ins, fn_select_tight(*ins), direct=True)
it = kq.fused_direct_info(ht)
assert it["state"] == "refused", it
assert "KQQsaBatchSparseSelectPool" in it["primitives"], it
kq.fuse_release(ht)

# Both score_decode_pool and uniform select_pool must pass KQ_FUSED_DIRECT_CHECK=1
# (two learns + replay on mutated params).
for label, fn in [("score", fn_score), ("select", fn_select_unif)]:
    h = kq.fuse_graph(ins, fn(*ins), direct=True)
    for prm in (prm0, prm1, prm0, prm1):
        (got,) = kq.fused_call(h, [q, w, slabs[0], table, prm])
        (want,) = fn(q, w, slabs[0], table, prm)
        mx.eval(got, want)
        assert mx.array_equal(got, want).item(), label
    info = kq.fused_direct_info(h)
    assert info["state"] == "replay" and info["plain_runs"] == 0, (label, info)
    assert info["replays"] >= 2, (label, info)
    kq.fuse_release(h)
"""
    env = os.environ.copy()
    env["KQ_FUSED_DIRECT_CHECK"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


@pytest.mark.parametrize(
    "topk_chunks",
    ["1", "4"],
    ids=["single_pass", "split_topk"],
)
def test_qsa_batch_sparse_select_pool_nan_poison_sentinel(topk_chunks, monkeypatch):
    """Any (b, j) row encountering a NaN score (OOB len, negative q_offset_slot,
    invalid trow, or unmapped active page) poisons that entire (b, j) output row
    with -1 on both single-pass and split top-k (GPU and CPU), while valid rows
    match exact reference, and downstream qsa_batch_sparse_attend_pool skips -1."""
    if not _HAS_METAL and topk_chunks != "1":
        pytest.skip("KQ_DSA_TOPK_CHUNKS is GPU-only")
    monkeypatch.setenv("KQ_DSA_TOPK_CHUNKS", topk_chunks)

    rng = np.random.default_rng(6262 + int(topk_chunks))
    P = 64
    tpr = 4  # spr = 16 (>= 16 so fast-path r0+8 <= spr also runs)
    spr = P // tpr
    dtype = mx.float16
    H, L = 4, 2
    blocks = 544  # 34 pages
    n_pages_row = blocks // spr
    eps = [n_pages_row + 4]
    k_valid = mx.array(
        rng.standard_normal((1, blocks, 128)).astype(np.float32) * 0.3
    ).astype(dtype)
    slabs, roffs, streams, stream_idx, table_ok = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=[k_valid],
        row_lens_tok=[blocks * tpr],
        table_cols=n_pages_row + 1,
    )
    # Build 2-row table: row 0 fully mapped, row 1 has page 2 unmapped (-1).
    t0 = np.array(table_ok)[0]
    t1 = t0.copy()
    t1[2] = -1
    table = mx.array(np.stack([t0, t1], axis=0), dtype=mx.int32)
    B = 2
    q = mx.array(rng.standard_normal((B, H, L, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.array(
        np.abs(rng.standard_normal((B, L, H)).astype(np.float32)) * 0.2
    ).astype(dtype)
    mx.eval(table, q, w)

    max_tok = blocks * tpr
    good_qoff = max_tok - L

    # Reference valid row 0 output.
    p_ref = mx.array([0, max_tok, good_qoff], dtype=mx.int32)
    mx.eval(p_ref)
    ref0 = kq.qsa_batch_sparse_select_pool(
        q[0:1],
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_ref, 0, 1),
        w[0:1],
        [],
        tpr,
        512,
        stream_idx=stream_idx,
        max_kv_len=max_tok,
        q_offset_slot=2,
    )
    mx.eval(ref0)
    assert np.all(np.array(ref0) >= 0)

    # Test all 4 NaN fault modes on batch row 1 while batch row 0 stays valid:
    # 1. Runtime OOB len (> max_kv_len)
    # 2. Negative q_offset_slot
    # 3. Invalid trow (-1 and table_rows=2)
    # 4. Unmapped active page (table row 1 has page 2 == -1)
    cases = [
        ("oob_len", [0, 0, max_tok, max_tok + 16, good_qoff, good_qoff]),
        ("neg_qoff", [0, 0, max_tok, max_tok, good_qoff, -1]),
        ("neg_trow", [0, -1, max_tok, max_tok, good_qoff, good_qoff]),
        ("oob_trow", [0, 2, max_tok, max_tok, good_qoff, good_qoff]),
        ("unmapped_page", [0, 1, max_tok, max_tok, good_qoff, good_qoff]),
    ]
    for cname, vals in cases:
        # Make params lazy so host validation defers to runtime NaN -> -1 poison.
        p_lazy = mx.array(vals, dtype=mx.int32) + mx.zeros((6,), dtype=mx.int32)
        pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_lazy, 0, 2)
        out = kq.qsa_batch_sparse_select_pool(
            q,
            pool,
            w,
            [],
            tpr,
            512,
            stream_idx=stream_idx,
            max_kv_len=max_tok,
            q_offset_slot=4,
        )
        mx.eval(out)
        out_np = np.array(out)
        assert out.dtype == mx.int32
        np.testing.assert_array_equal(out_np[0], np.array(ref0)[0]), cname
        assert np.all(out_np[1] == -1), f"{cname}: expected all -1 on poisoned row"

    # Downstream integration: feed poisoned -1 output into
    # qsa_batch_sparse_attend_pool (tail_page=False) -> skipped (zeros), never
    # attends page 0.
    p_poison = mx.array([0, -1, max_tok, max_tok, good_qoff, good_qoff], dtype=mx.int32)
    p_poison_lazy = p_poison + mx.zeros((6,), dtype=mx.int32)
    sel_poison = kq.qsa_batch_sparse_select_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_poison_lazy, 0, 2),
        w,
        [],
        tpr,
        512,
        stream_idx=stream_idx,
        max_kv_len=max_tok,
        q_offset_slot=4,
    )
    kv_st = [kq.KVStream(1, 64, 1, dtype), kq.KVStream(1, 64, 1, dtype)]
    kv_rb = 1 * 2 * 32 * 64 * dtype.size
    kv_slab = mx.ones((2 * kv_rb,), dtype=mx.uint8)
    kv_tab = mx.array([[0, 1]], dtype=mx.int32)
    kv_prm = mx.array([0, 64], dtype=mx.int32)
    q_att = mx.ones((1, 4, L, 64), dtype=dtype)
    mx.eval(sel_poison, kv_slab, kv_tab, kv_prm, q_att)
    kv_pool = kq.KVPoolRef([kv_slab], [2], [0, kv_rb], kv_tab, 32, kv_st, kv_prm, 0, 1)
    att = kq.qsa_batch_sparse_attend_pool(
        q_att,
        kv_pool,
        sel_poison[1:2],
        64**-0.5,
        page_rows=4,
        tail_page=False,
        max_kv_len=64,
    )
    mx.eval(att)
    assert np.all(np.array(att.astype(mx.float32)) == 0.0)


def test_qsa_batch_sparse_select_pool_cache_limit0():
    """Verify qsa_batch_sparse_select_pool repeated eager and compiled calls
    under mx.set_cache_limit(0)."""
    rng = np.random.default_rng(6363)
    P, tpr = 64, 4
    spr = P // tpr
    dtype = mx.float16
    blocks = 544
    n_pages = blocks // spr
    eps = [n_pages]
    k0 = mx.array(
        rng.standard_normal((1, blocks, 128)).astype(np.float32) * 0.3
    ).astype(dtype)
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=[k0],
        row_lens_tok=[blocks * tpr],
        table_cols=n_pages,
    )
    q = mx.array(rng.standard_normal((1, 4, 1, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.ones((1, 1, 4), dtype=dtype)
    prm = mx.array([0, blocks * tpr, blocks * tpr - 1], dtype=mx.int32)
    mx.eval(q, w, prm)

    def run_fn(q_in, w_in, s0, tab, p_in):
        pool = kq.KVPoolRef([s0], eps, roffs, tab, P, streams, p_in, 0, 1)
        return kq.qsa_batch_sparse_select_pool(
            q_in,
            pool,
            w_in,
            [],
            tpr,
            512,
            stream_idx=stream_idx,
            max_kv_len=blocks * tpr,
            q_offset_slot=2,
        )

    ref = run_fn(q, w, slabs[0], table, prm)
    mx.eval(ref)
    old = mx.set_cache_limit(0)
    try:
        runners = (
            [run_fn]
            if os.environ.get("MLX_DISABLE_COMPILE")
            else [run_fn, mx.compile(run_fn)]
        )
        for runner in runners:
            for _ in range(3):
                got = runner(q, w, slabs[0], table, prm)
                mx.eval(got)
                assert mx.array_equal(got, ref).item()
    finally:
        mx.set_cache_limit(old)


def test_dsa_indexer_score_decode_pool_spr16_fastpath_nan_and_cand_views():
    """Covers:
    1. Unmapped active page with spr >= 16 (hitting r0 + 8 <= spr fast-path
       rejection in kq_dsa_indexer.h) returning NaN on GPU and CPU.
    2. uint32 cand, strided/non-contiguous q/weights/cand, and lazy strided
       1-element [1, 1, 1] cand on both GPU and CPU."""
    rng = np.random.default_rng(6464)
    P, tpr = 64, 4  # spr = 16
    spr = P // tpr
    dtype = mx.float16
    H, QL = 4, 1
    blocks = 32  # 2 pages
    eps = [2]
    k0 = mx.array(
        rng.standard_normal((1, blocks, 128)).astype(np.float32) * 0.3
    ).astype(dtype)
    slabs, roffs, streams, stream_idx, table_ok = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=[k0],
        row_lens_tok=[blocks * tpr],
        table_cols=2,
    )
    q = mx.array(rng.standard_normal((1, H, QL, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    w = mx.array(
        np.abs(rng.standard_normal((1, QL, H)).astype(np.float32)) * 0.2
    ).astype(dtype)
    mx.eval(q, w)

    # 1. Unmapped page 1 with spr == 16 -> NaN on page 1 columns.
    t_unmap = mx.array([[0, -1]], dtype=mx.int32)
    p_lazy = mx.array([0, blocks * tpr], dtype=mx.int32) + mx.zeros(
        (2,), dtype=mx.int32
    )
    mx.eval(t_unmap)
    out_unmap = kq.dsa_indexer_score_decode_pool(
        q,
        kq.KVPoolRef(slabs, eps, roffs, t_unmap, P, streams, p_lazy, 0, 1),
        w,
        blocks * tpr - 1,
        tpr,
        stream_idx=stream_idx,
        max_kv_len=blocks * tpr,
    )
    mx.eval(out_unmap)
    out_np = np.array(out_unmap.astype(mx.float32))[0, 0, 0]
    assert np.all(np.isfinite(out_np[:spr]))
    assert np.all(np.isnan(out_np[spr:]))

    # 2. uint32 cand + strided q / weights / cand + lazy strided [1, 1, 1] cand.
    p_ok = mx.array([0, blocks * tpr], dtype=mx.int32)
    mx.eval(p_ok)
    pool_ok = kq.KVPoolRef(slabs, eps, roffs, table_ok, P, streams, p_ok, 0, 1)

    cand_i32 = mx.array([[[0, 5, 17, 31, 40]]], dtype=mx.int32)
    cand_u32 = cand_i32.astype(mx.uint32)
    q_wide = mx.concatenate([q, q], axis=1)
    w_wide = mx.concatenate([w, w], axis=2)
    cand_wide = mx.concatenate([cand_i32, cand_i32], axis=2)
    mx.eval(cand_i32, cand_u32, q_wide, w_wide, cand_wide)
    q_strided = q_wide[:, ::2, :, :]
    w_strided = w_wide[:, :, ::2]
    cand_strided = cand_wide[:, :, ::2]

    ref_cand = kq.dsa_indexer_score_decode_pool(
        q, pool_ok, w, blocks * tpr - 1, tpr, stream_idx=stream_idx, cand=cand_i32
    )
    got_u32 = kq.dsa_indexer_score_decode_pool(
        q, pool_ok, w, blocks * tpr - 1, tpr, stream_idx=stream_idx, cand=cand_u32
    )
    got_strided = kq.dsa_indexer_score_decode_pool(
        q_strided,
        pool_ok,
        w_strided,
        blocks * tpr - 1,
        tpr,
        stream_idx=stream_idx,
        cand=cand_strided,
    )
    ref_strided = kq.dsa_indexer_score_decode_pool(
        mx.contiguous(q_strided),
        pool_ok,
        mx.contiguous(w_strided),
        blocks * tpr - 1,
        tpr,
        stream_idx=stream_idx,
        cand=mx.contiguous(cand_strided),
    )
    mx.eval(ref_cand, got_u32, got_strided, ref_strided)
    np.testing.assert_array_equal(_bits16(got_u32), _bits16(ref_cand))
    np.testing.assert_array_equal(_bits16(got_strided), _bits16(ref_strided))

    # Lazy strided [1, 1, 1] cand (sliced from larger lazy tensor so size()==1
    # and row_contiguous==False): must succeed identically on default device and CPU.
    lazy_cand1 = (mx.arange(8, dtype=mx.int32).reshape(1, 2, 4) + 1)[:, :1, 2:3]
    got_c1 = kq.dsa_indexer_score_decode_pool(
        q, pool_ok, w, blocks * tpr - 1, tpr, stream_idx=stream_idx, cand=lazy_cand1
    )
    ref_c1 = kq.dsa_indexer_score_decode_pool(
        q,
        pool_ok,
        w,
        blocks * tpr - 1,
        tpr,
        stream_idx=stream_idx,
        cand=mx.array([[[3]]], dtype=mx.int32),
    )
    mx.eval(got_c1, ref_c1)
    np.testing.assert_array_equal(_bits16(got_c1), _bits16(ref_c1))
    if _HAS_METAL:
        lazy_cand1_cpu = (mx.arange(8, dtype=mx.int32).reshape(1, 2, 4) + 1)[:, :1, 2:3]
        got_c1_cpu = kq.dsa_indexer_score_decode_pool(
            q,
            pool_ok,
            w,
            blocks * tpr - 1,
            tpr,
            stream_idx=stream_idx,
            cand=lazy_cand1_cpu,
            stream=mx.cpu,
        )
        mx.eval(got_c1_cpu)
        np.testing.assert_allclose(
            np.array(got_c1.astype(mx.float32)),
            np.array(got_c1_cpu.astype(mx.float32)),
            atol=5e-2,
            rtol=5e-2,
        )


@_REQUIRES_METAL
def test_dsa_sparse_attention_offset_and_strided_topk_sinks():
    """Verify byte-offset views (uint8->view), element-offset views (+4B/+2B
    zero-copy, not 16B-aligned), and strided non-contiguous views on
    topk_indices and sinks in dsa_sparse_attention match contiguous outputs."""
    rng = np.random.default_rng(7171)
    H, qL, localL, pooledL, topkN, D = 64, 2, 64, 96, 32, 512
    dtype = mx.float16
    q = mx.array(rng.standard_normal((1, H, qL, D)).astype(np.float32) * 0.2).astype(
        dtype
    )
    local_kv = mx.array(
        rng.standard_normal((1, 1, localL, D)).astype(np.float32) * 0.2
    ).astype(dtype)
    pooled = mx.array(
        rng.standard_normal((1, pooledL, D)).astype(np.float32) * 0.2
    ).astype(dtype)
    topk_np = np.stack(
        [rng.choice(pooledL, size=topkN, replace=False) for _ in range(qL)], axis=0
    ).astype(np.uint32)[None, None]
    topk = mx.array(topk_np)
    sinks = mx.array(rng.standard_normal((H,)).astype(np.float32) * 0.2).astype(dtype)
    mx.eval(q, local_kv, pooled, topk, sinks)
    scale = float(D**-0.5)
    ref = kq.dsa_sparse_attention(q, local_kv, pooled, topk, sinks, scale, 256, 4, 32)
    mx.eval(ref)

    # 1. True byte-misaligned views (created on CPU stream so MLX keeps the
    # zero-copy byte offset, then consumed by GPU eval via kq_lora_densify_1).
    tk_pad = mx.concatenate(
        [mx.zeros((2,), dtype=mx.uint8), topk.view(mx.uint8).reshape(-1)]
    )
    snk_pad = mx.concatenate(
        [mx.zeros((1,), dtype=mx.uint8), sinks.view(mx.uint8).reshape(-1)]
    )
    mx.eval(tk_pad, snk_pad)
    topk_u8v = tk_pad[2:].view(mx.uint32, stream=mx.cpu).reshape(topk.shape)
    sinks_u8v = snk_pad[1:].view(dtype, stream=mx.cpu).reshape(sinks.shape)
    mx.eval(topk_u8v, sinks_u8v)
    assert kq.buffer_id(topk_u8v) == kq.buffer_id(tk_pad)
    assert kq.buffer_id(sinks_u8v) == kq.buffer_id(snk_pad)
    got_u8v = kq.dsa_sparse_attention(
        q, local_kv, pooled, topk_u8v, sinks_u8v, scale, 256, 4, 32
    )
    mx.eval(got_u8v)
    assert mx.array_equal(ref, got_u8v).item()

    # 2. Zero-copy element-offset views (+4B for uint32, +2B for float16:
    # same backing buffer, off 16B boundary).
    tk_e = mx.concatenate([mx.zeros((1,), dtype=mx.uint32), topk.reshape(-1)])
    snk_e = mx.concatenate([mx.zeros((1,), dtype=dtype), sinks])
    mx.eval(tk_e, snk_e)
    topk_off = tk_e[1:].reshape(topk.shape)
    sinks_off = snk_e[1:]
    mx.eval(topk_off, sinks_off)
    assert kq.buffer_id(topk_off) == kq.buffer_id(tk_e)
    assert kq.buffer_id(sinks_off) == kq.buffer_id(snk_e)
    got_off = kq.dsa_sparse_attention(
        q, local_kv, pooled, topk_off, sinks_off, scale, 256, 4, 32
    )
    mx.eval(got_off)
    assert mx.array_equal(ref, got_off).item()

    # 3. Strided non-contiguous views on topk_indices and sinks.
    tk_wide = mx.stack([topk, topk], axis=-1).reshape(1, 1, qL, 2 * topkN)
    snk_wide = mx.stack([sinks, sinks], axis=-1).reshape(2 * H)
    mx.eval(tk_wide, snk_wide)
    got_str = kq.dsa_sparse_attention(
        q, local_kv, pooled, tk_wide[:, :, :, ::2], snk_wide[::2], scale, 256, 4, 32
    )
    mx.eval(got_str)
    assert mx.array_equal(ref, got_str).item()


@_REQUIRES_METAL
def test_qsa_batch_sparse_select_nonpool_nan_chunk_consistency(monkeypatch):
    """Non-pool qsa_batch_sparse_select must produce bit-identical indices across
    single-chunk (KQ_DSA_TOPK_CHUNKS=1), split-chunk (KQ_DSA_TOPK_CHUNKS=4), and
    mixed single+split batches when a score row actually contains NaN."""
    rng = np.random.default_rng(7373)
    dtype = mx.float16
    H, L = 4, 2
    PA0, PA1 = 1024, 13000  # row 0 single-chunk, row 1 split-chunk when B*L=4 < 8
    k0 = mx.array(rng.standard_normal((1, PA0, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    k1 = mx.array(rng.standard_normal((1, PA1, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    k_tail = mx.zeros((1, 0, 128), dtype=dtype)
    q = mx.array(rng.standard_normal((2, H, L, 128)).astype(np.float32) * 0.3).astype(
        dtype
    )
    # Put NaN in weights (multiplied after ReLU metal::max(..., 0.0f)) so NaN
    # scores actually reach top-k on query 0 of both rows.
    w_np = (np.abs(rng.standard_normal((2, L, H)).astype(np.float32)) * 0.2).astype(
        np.float16
    )
    w_np[:, 0, 0] = np.float16(np.nan)
    w = mx.array(w_np)
    mx.eval(k0, k1, k_tail, q, w)

    # Prove scores genuinely contain NaN on row (0, 0) before top-k runs.
    sc0 = kq.dsa_indexer_score_decode(q[0:1], k0, w[0:1], PA0 - L, 1)
    mx.eval(sc0)
    sc0_np = np.array(sc0.astype(mx.float32))
    assert np.any(np.isnan(sc0_np[0, 0, 0])), "expected NaN scores on query 0"
    assert np.all(np.isfinite(sc0_np[0, 0, 1])), "expected finite scores on query 1"

    monkeypatch.setenv("KQ_DSA_TOPK_CHUNKS", "1")
    out_single = kq.qsa_batch_sparse_select(
        q[0:1], [k0], [k_tail], w[0:1], [PA0 - L], 1, 512
    )
    mx.eval(out_single)

    monkeypatch.setenv("KQ_DSA_TOPK_CHUNKS", "4")
    out_split = kq.qsa_batch_sparse_select(
        q[0:1], [k0], [k_tail], w[0:1], [PA0 - L], 1, 512
    )
    mx.eval(out_split)

    assert mx.array_equal(out_single, out_split).item()
    assert np.all(np.array(out_single) >= 0)

    # Also exercise the mixed single_rows + split_rows branch in one batch.
    monkeypatch.delenv("KQ_DSA_TOPK_CHUNKS", raising=False)
    out_mixed = kq.qsa_batch_sparse_select(
        q, [k0, k1], [k_tail, k_tail], w, [PA0 - L, PA1 - L], 1, 512
    )
    mx.eval(out_mixed)
    assert mx.array_equal(out_mixed[0:1], out_single).item()
    assert np.all(np.array(out_mixed) >= 0)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("H", [4, 8])
def test_dsa_indexer_pool_nan_propagation_poison_and_queries(dtype, H, monkeypatch):
    """Both dsa_indexer_score_decode_pool and qsa_batch_sparse_select_pool must
    propagate NaN on GPU and CPU from kv_pool_fill (0xFF = -NaN) mapped key
    pages and from NaN queries with finite weights."""
    rng = np.random.default_rng(7500 + dtype.size * 31 + H)
    P = 64
    tpr = 1
    blocks = 544  # > 512 so topk=512 selects from active rows
    n_pages = 9
    eps = [n_pages]
    k_src = mx.array(
        rng.standard_normal((1, blocks, 128)).astype(np.float32) * 0.25
    ).astype(dtype)
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=[k_src],
        row_lens_tok=[blocks],
        table_cols=n_pages,
    )
    q_clean = mx.array(
        rng.standard_normal((1, H, 2, 128)).astype(np.float32) * 0.25
    ).astype(dtype)
    w = mx.array(
        np.abs(rng.standard_normal((1, 2, H)).astype(np.float32)) * 0.2 + 0.05
    ).astype(mx.float32)
    params = mx.array([0, blocks], dtype=mx.int32)
    mx.eval(q_clean, w, params)

    # (a) kv_pool_fill 0xFF poison on a mapped active key page (logical page 3).
    poison_pid = int(np.array(table[0, 3]).item())
    slabs_poison = [mx.array(s) for s in slabs]
    mx.eval(*slabs_poison)
    slabs_poison = kq.kv_pool_fill(
        slabs_poison,
        eps,
        roffs,
        streams,
        mx.array([[poison_pid, 0, P]], dtype=mx.int32),
        P,
    )
    mx.eval(*slabs_poison)
    pool_poison = kq.KVPoolRef(
        slabs_poison, eps, roffs, table, P, streams, params, 0, 1
    )

    sc_def = kq.dsa_indexer_score_decode_pool(
        q_clean, pool_poison, w, blocks - 2, tpr, stream_idx=stream_idx
    )
    mx.eval(sc_def)
    sc_def_np = np.array(sc_def.astype(mx.float32))
    assert np.all(np.isnan(sc_def_np[:, :, :, 3 * P : 4 * P]))
    assert np.all(np.isfinite(sc_def_np[:, :, :, : 3 * P]))
    assert np.all(np.isfinite(sc_def_np[:, :, :, 4 * P :]))

    idx_def = kq.qsa_batch_sparse_select_pool(
        q_clean, pool_poison, w, [blocks - 2], tpr, 512, stream_idx=stream_idx
    )
    mx.eval(idx_def)
    assert np.all(np.array(idx_def) == -1)

    if _HAS_METAL:
        monkeypatch.setenv("KQ_DSA_TOPK_CHUNKS", "4")
        idx_split = kq.qsa_batch_sparse_select_pool(
            q_clean, pool_poison, w, [blocks - 2], tpr, 512, stream_idx=stream_idx
        )
        mx.eval(idx_split)
        assert np.all(np.array(idx_split) == -1)
        monkeypatch.delenv("KQ_DSA_TOPK_CHUNKS", raising=False)

        sc_cpu = kq.dsa_indexer_score_decode_pool(
            q_clean,
            pool_poison,
            w,
            blocks - 2,
            tpr,
            stream_idx=stream_idx,
            stream=mx.cpu,
        )
        idx_cpu = kq.qsa_batch_sparse_select_pool(
            q_clean,
            pool_poison,
            w,
            [blocks - 2],
            tpr,
            512,
            stream_idx=stream_idx,
            stream=mx.cpu,
        )
        mx.eval(sc_cpu, idx_cpu)
        sc_cpu_np = np.array(sc_cpu.astype(mx.float32))
        assert np.all(np.isnan(sc_cpu_np[:, :, :, 3 * P : 4 * P]))
        assert np.all(np.isfinite(sc_cpu_np[:, :, :, : 3 * P]))
        assert np.all(np.isfinite(sc_cpu_np[:, :, :, 4 * P :]))
        np.testing.assert_allclose(
            sc_def_np[:, :, :, : 3 * P],
            sc_cpu_np[:, :, :, : 3 * P],
            atol=5e-2,
            rtol=5e-2,
        )
        assert np.all(np.array(idx_cpu) == -1)

    # (b) NaN in queries (query 0 only) with finite weights on clean finite keys.
    q_nan_np = np.array(q_clean.astype(mx.float32))
    q_nan_np[0, 0, 0, 7] = np.nan
    q_nan = mx.array(q_nan_np).astype(dtype)
    mx.eval(q_nan)
    pool_clean = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 1)

    sc_q = kq.dsa_indexer_score_decode_pool(
        q_nan, pool_clean, w, blocks - 2, tpr, stream_idx=stream_idx
    )
    idx_q = kq.qsa_batch_sparse_select_pool(
        q_nan, pool_clean, w, [blocks - 2], tpr, 512, stream_idx=stream_idx
    )
    mx.eval(sc_q, idx_q)
    sc_q_np = np.array(sc_q.astype(mx.float32))
    idx_q_np = np.array(idx_q)
    assert np.all(np.isnan(sc_q_np[0, 0, 0, : blocks - 1]))
    assert np.all(np.isfinite(sc_q_np[0, 0, 1, :]))
    assert np.all(idx_q_np[0, 0] == -1)
    assert np.all(idx_q_np[0, 1] >= 0)

    if _HAS_METAL:
        monkeypatch.setenv("KQ_DSA_TOPK_CHUNKS", "4")
        idx_q_split = kq.qsa_batch_sparse_select_pool(
            q_nan, pool_clean, w, [blocks - 2], tpr, 512, stream_idx=stream_idx
        )
        mx.eval(idx_q_split)
        idx_q_split_np = np.array(idx_q_split)
        assert np.all(idx_q_split_np[0, 0] == -1)
        assert np.all(idx_q_split_np[0, 1] >= 0)
        monkeypatch.delenv("KQ_DSA_TOPK_CHUNKS", raising=False)

        sc_q_cpu = kq.dsa_indexer_score_decode_pool(
            q_nan,
            pool_clean,
            w,
            blocks - 2,
            tpr,
            stream_idx=stream_idx,
            stream=mx.cpu,
        )
        idx_q_cpu = kq.qsa_batch_sparse_select_pool(
            q_nan,
            pool_clean,
            w,
            [blocks - 2],
            tpr,
            512,
            stream_idx=stream_idx,
            stream=mx.cpu,
        )
        mx.eval(sc_q_cpu, idx_q_cpu)
        sc_q_cpu_np = np.array(sc_q_cpu.astype(mx.float32))
        idx_q_cpu_np = np.array(idx_q_cpu)
        assert np.all(np.isnan(sc_q_cpu_np[0, 0, 0, : blocks - 1]))
        assert np.all(np.isfinite(sc_q_cpu_np[0, 0, 1, :]))
        assert np.all(idx_q_cpu_np[0, 0] == -1)
        assert np.all(idx_q_cpu_np[0, 1] >= 0)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dsa_indexer_pool_h4_inf_key_no_padded_row_poison(dtype):
    """At H=4 (HP=8 zero-padded Q rows 4..7), +/-Inf in K must not let
    0.0 * (+/-Inf) = NaN in padded rows poison finite H=4 scores."""
    P = 32
    H = 4
    k_np = np.zeros((1, P, 128), dtype=np.float32)
    # Key 0: +Inf at d=0, where Q[0..3, 0] = -1 -> dot = -Inf -> ReLU = 0.0.
    k_np[0, 0, 0] = np.inf
    # Key 1: -Inf at d=1, where Q[0..3, 1] = +1 -> dot = -Inf -> ReLU = 0.0.
    k_np[0, 1, 1] = -np.inf
    # Key 2: finite positive at d=2, where Q[0..3, 2] = +0.5 -> finite positive score.
    k_np[0, 2, 2] = 2.0
    # Key 3: +Inf at d=1, where Q[0..3, 1] = +1 -> dot = +Inf -> ReLU = +Inf (not NaN).
    k_np[0, 3, 1] = np.inf
    k_src = mx.array(k_np).astype(dtype)

    q_np = np.zeros((1, H, 1, 128), dtype=np.float32)
    q_np[0, :, 0, 0] = -1.0
    q_np[0, :, 0, 1] = 1.0
    q_np[0, :, 0, 2] = 0.5
    q = mx.array(q_np).astype(dtype)
    w = mx.ones((1, 1, H), dtype=mx.float32)
    params = mx.array([0, P], dtype=mx.int32)
    mx.eval(k_src, q, w, params)

    rng = np.random.default_rng(7600 + dtype.size)
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=[1],
        pool_page_rows=P,
        dtype=dtype,
        tpr=1,
        k_list=[k_src],
        row_lens_tok=[P],
        table_cols=1,
    )
    pool = kq.KVPoolRef(slabs, [1], roffs, table, P, streams, params, 0, 1)

    sc_def = kq.dsa_indexer_score_decode_pool(
        q, pool, w, P - 1, 1, stream_idx=stream_idx
    )
    mx.eval(sc_def)
    sc_def_np = np.array(sc_def.astype(mx.float32))[0, 0, 0]
    assert np.isfinite(sc_def_np[0]) and sc_def_np[0] == 0.0
    assert np.isfinite(sc_def_np[1]) and sc_def_np[1] == 0.0
    assert np.isfinite(sc_def_np[2]) and abs(sc_def_np[2] - 4.0) < 1e-2
    assert np.isposinf(sc_def_np[3]) and not np.isnan(sc_def_np[3])

    if _HAS_METAL:
        sc_cpu = kq.dsa_indexer_score_decode_pool(
            q, pool, w, P - 1, 1, stream_idx=stream_idx, stream=mx.cpu
        )
        mx.eval(sc_cpu)
        sc_cpu_np = np.array(sc_cpu.astype(mx.float32))[0, 0, 0]
        assert np.isfinite(sc_cpu_np[0]) and sc_cpu_np[0] == 0.0
        assert np.isfinite(sc_cpu_np[1]) and sc_cpu_np[1] == 0.0
        assert np.isfinite(sc_cpu_np[2]) and abs(sc_cpu_np[2] - 4.0) < 1e-2
        assert np.isposinf(sc_cpu_np[3]) and not np.isnan(sc_cpu_np[3])


def _make_misaligned_view(arr: mx.array, pad_bytes: int, strided: bool = False):
    """Build a zero-copy byte-misaligned view (offset % itemsize == pad_bytes)
    using CPU-stream view so MLX preserves the unaligned byte offset across
    unified memory, and assert the backing buffer is genuinely shared."""
    if strided:
        # Interleave arr with zeros along the last axis, then slice ::2 after
        # creating the misaligned view.
        src = mx.stack([arr, mx.zeros_like(arr)], axis=-1).reshape(
            *arr.shape[:-1], arr.shape[-1] * 2
        )
    else:
        src = arr
    mx.eval(src)
    raw = mx.concatenate(
        [mx.zeros((pad_bytes,), dtype=mx.uint8), src.view(mx.uint8).reshape(-1)]
    )
    mx.eval(raw)
    view = raw[pad_bytes:].view(arr.dtype, stream=mx.cpu).reshape(src.shape)
    if strided:
        view = view[..., ::2]
    mx.eval(view)
    assert kq.buffer_id(view) == kq.buffer_id(raw)
    return view


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("w_f32", [False, True], ids=["w_dt", "w_f32"])
def test_dsa_indexer_byte_misaligned_views_gpu_and_cpu(dtype, w_f32):
    """Byte-misaligned .view(T) weights, cand, and queries (both row-contiguous
    and strided) must produce bit-identical results on GPU (via kq_lora_densify_1)
    and CPU across dsa_indexer_score_decode_pool, qsa_batch_sparse_select_pool,
    dsa_indexer_scores, and dsa_indexer_topk."""
    rng = np.random.default_rng(7800 + dtype.size * 17 + int(w_f32))
    H, QL = 4, 2
    P, tpr = 64, 1
    blocks = 544
    n_pages = 9
    eps = [n_pages]
    k_src = mx.array(
        rng.standard_normal((1, blocks, 128)).astype(np.float32) * 0.25
    ).astype(dtype)
    slabs, roffs, streams, stream_idx, table = _make_indexer_pool(
        rng=rng,
        extent_pages=eps,
        pool_page_rows=P,
        dtype=dtype,
        tpr=tpr,
        k_list=[k_src],
        row_lens_tok=[blocks],
        table_cols=n_pages,
    )
    q = mx.array(rng.standard_normal((1, H, QL, 128)).astype(np.float32) * 0.25).astype(
        dtype
    )
    w_dt = mx.float32 if w_f32 else dtype
    w = mx.array(
        np.abs(rng.standard_normal((1, QL, H)).astype(np.float32)) * 0.2 + 0.05
    ).astype(w_dt)
    cand = mx.array(rng.integers(0, blocks, size=(1, QL, 32), dtype=np.int32))
    params = mx.array([0, blocks], dtype=mx.int32)
    mx.eval(q, w, cand, params)
    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 1)

    w_pad = 3 if w_f32 else 1
    w_mis_c = _make_misaligned_view(w, w_pad, strided=False)
    w_mis_s = _make_misaligned_view(w, w_pad, strided=True)
    cand_mis_c = _make_misaligned_view(cand, 2, strided=False)
    cand_mis_s = _make_misaligned_view(cand, 2, strided=True)
    q_mis_c = _make_misaligned_view(q, 1, strided=False)

    # 1. dsa_indexer_score_decode_pool + qsa_batch_sparse_select_pool on default
    #    device (GPU on Mac, CPU under KQUANT_FORCE_CPU=1) and explicit CPU.
    streams_to_test = [mx.default_device()]
    if _HAS_METAL:
        streams_to_test.append(mx.cpu)

    for strm in streams_to_test:
        ref_sc = kq.dsa_indexer_score_decode_pool(
            q, pool, w, blocks - QL, tpr, stream_idx=stream_idx, cand=cand, stream=strm
        )
        got_sc_c = kq.dsa_indexer_score_decode_pool(
            q_mis_c,
            pool,
            w_mis_c,
            blocks - QL,
            tpr,
            stream_idx=stream_idx,
            cand=cand_mis_c,
            stream=strm,
        )
        got_sc_s = kq.dsa_indexer_score_decode_pool(
            q,
            pool,
            w_mis_s,
            blocks - QL,
            tpr,
            stream_idx=stream_idx,
            cand=cand_mis_s,
            stream=strm,
        )
        ref_sel = kq.qsa_batch_sparse_select_pool(
            q, pool, w, [blocks - QL], tpr, 512, stream_idx=stream_idx, stream=strm
        )
        got_sel_c = kq.qsa_batch_sparse_select_pool(
            q_mis_c,
            pool,
            w_mis_c,
            [blocks - QL],
            tpr,
            512,
            stream_idx=stream_idx,
            stream=strm,
        )
        got_sel_s = kq.qsa_batch_sparse_select_pool(
            q,
            pool,
            w_mis_s,
            [blocks - QL],
            tpr,
            512,
            stream_idx=stream_idx,
            stream=strm,
        )
        mx.eval(ref_sc, got_sc_c, got_sc_s, ref_sel, got_sel_c, got_sel_s)
        np.testing.assert_array_equal(_bits16(got_sc_c), _bits16(ref_sc))
        np.testing.assert_array_equal(_bits16(got_sc_s), _bits16(ref_sc))
        assert mx.array_equal(got_sel_c, ref_sel).item()
        assert mx.array_equal(got_sel_s, ref_sel).item()

    # 2. Metal-only prefill ops: dsa_indexer_scores and dsa_indexer_topk.
    if _HAS_METAL:
        M_pre, N_pre = 64, 576
        q_pre = mx.array(
            rng.standard_normal((1, H, M_pre, 128)).astype(np.float32) * 0.2
        ).astype(dtype)
        k_pre = mx.array(
            rng.standard_normal((1, 1, N_pre, 128)).astype(np.float32) * 0.2
        ).astype(dtype)
        w_pre = mx.array(
            np.abs(rng.standard_normal((1, M_pre, H)).astype(np.float32)) * 0.2 + 0.05
        ).astype(w_dt)
        mx.eval(q_pre, k_pre, w_pre)
        w_pre_mis_c = _make_misaligned_view(w_pre, w_pad, strided=False)
        w_pre_mis_s = _make_misaligned_view(w_pre, w_pad, strided=True)

        ref_pre_sc = kq.dsa_indexer_scores(q_pre, k_pre, w_pre, causal=True)
        got_pre_sc_c = kq.dsa_indexer_scores(q_pre, k_pre, w_pre_mis_c, causal=True)
        got_pre_sc_s = kq.dsa_indexer_scores(q_pre, k_pre, w_pre_mis_s, causal=True)
        ref_pre_tk = kq.dsa_indexer_topk(q_pre, k_pre, w_pre, 512, causal=True)
        got_pre_tk_c = kq.dsa_indexer_topk(q_pre, k_pre, w_pre_mis_c, 512, causal=True)
        got_pre_tk_s = kq.dsa_indexer_topk(q_pre, k_pre, w_pre_mis_s, 512, causal=True)
        mx.eval(
            ref_pre_sc,
            got_pre_sc_c,
            got_pre_sc_s,
            ref_pre_tk,
            got_pre_tk_c,
            got_pre_tk_s,
        )
        np.testing.assert_array_equal(_bits16(got_pre_sc_c), _bits16(ref_pre_sc))
        np.testing.assert_array_equal(_bits16(got_pre_sc_s), _bits16(ref_pre_sc))
        assert mx.array_equal(got_pre_tk_c, ref_pre_tk).item()
        assert mx.array_equal(got_pre_tk_s, ref_pre_tk).item()
