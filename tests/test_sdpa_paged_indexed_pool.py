"""Tests for paged KV pool SDPA ops:
1. Generalized stream indices on sdpa_decode_gqa_pool and sdpa_fa_verify_pool
   (1-stream K==V MLA and N-stream KVPoolRef).
2. sdpa_paged_rows_pool (all 5 Metal dispatch routes + CPU + guards).
3. sdpa_fa_indexed_pool (NAX + ALU + CPU + guards).
4. Zero-copy single-run kv_pool_view inputs to dsa_sparse_attention.

All pool tests run on the default device so KQUANT_FORCE_CPU=1 covers eval_cpu.
"""

from __future__ import annotations

import math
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

_REL_TOL = {mx.float16: 3e-3, mx.bfloat16: 2e-2}
_TILE = {64: 32, 128: 32, 256: 16, 512: 8}


def _page_id(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _eval_or_skip(*arrays):
    try:
        mx.eval(*arrays)
    except RuntimeError as exc:
        if "pipeline limit" in str(exc):
            pytest.skip(str(exc))
        raise


def _make_n_stream_pool(
    *,
    extent_pages: list[int],
    pool_page_rows: int,
    streams: list[kq.KVStream],
    table_rows: int,
    table_cols: int,
    region_pad: int = 0,
    slab_byte_offset: int = 0,
):
    slabs: list[mx.array] = []
    region_offsets: list[int] = []
    for ep in extent_pages:
        cursor = region_pad
        for st in streams:
            spr = pool_page_rows // st.tokens_per_row
            rbytes = st.heads * ep * spr * st.width * st.dtype.size
            region_offsets.append(cursor)
            cursor += rbytes + region_pad
        raw = mx.zeros((slab_byte_offset + cursor,), dtype=mx.uint8)
        slabs.append(raw[slab_byte_offset:] if slab_byte_offset > 0 else raw)
    table = mx.full((table_rows, table_cols), -1, dtype=mx.int32)
    mx.eval(*slabs, table)
    return slabs, region_offsets, table


def _assign_scattered_pages(
    rng: np.random.Generator,
    extent_pages: list[int],
    table_rows: int,
    table_cols: int,
    row_pages_needed: list[int],
):
    all_pids = [_page_id(e, s) for e, ep in enumerate(extent_pages) for s in range(ep)]
    rng.shuffle(all_pids)
    table_np = np.full((table_rows, table_cols), -1, dtype=np.int32)
    cursor = 0
    for r, n_p in enumerate(row_pages_needed):
        assert cursor + n_p <= len(all_pids)
        for p in range(n_p):
            table_np[r, p] = all_pids[cursor]
            cursor += 1
    table = mx.array(table_np, dtype=mx.int32)
    mx.eval(table)
    return table


def _scatter_streams(
    slabs: list[mx.array],
    extent_pages: list[int],
    region_offsets: list[int],
    streams: list[kq.KVStream],
    table: mx.array,
    pool_page_rows: int,
    per_row_tensors: list[list[mx.array]],
    trows: list[int],
):
    cur = slabs
    for tensors, trow in zip(per_row_tensors, trows, strict=True):
        if tensors[0].shape[2] == 0:
            continue
        params = mx.array([trow], dtype=mx.int32)
        mx.eval(params)
        ref = kq.KVPoolRef(
            cur,
            extent_pages,
            region_offsets,
            table,
            pool_page_rows,
            streams,
            params,
            0,
            -1,
        )
        cur = kq.kv_pool_scatter(ref, tensors, 0)
    mx.eval(*cur)
    return cur


def _ref_decode_gqa_np(
    q_np: np.ndarray,
    k_np: np.ndarray,
    v_np: np.ndarray,
    scale: float,
    ends: list[int],
):
    B, n_q_heads, qL, D = q_np.shape
    n_kv_heads = k_np.shape[1]
    gqa = n_q_heads // n_kv_heads
    out = np.zeros((B, n_q_heads, qL, D), dtype=np.float32)
    lse = np.full((B, n_q_heads, qL), -np.inf, dtype=np.float32)
    for b in range(B):
        end = ends[b]
        for qh in range(n_q_heads):
            kvh = qh // gqa
            for qi in range(qL):
                lim = min(end - qL + qi, end - 1)
                if lim < 0:
                    continue
                kk = k_np[b, kvh, : lim + 1].astype(np.float32)
                vv = v_np[b, kvh, : lim + 1].astype(np.float32)
                s = (kk @ q_np[b, qh, qi].astype(np.float32)) * scale
                m = float(np.max(s))
                w = np.exp(s - m)
                denom = float(np.sum(w))
                out[b, qh, qi] = (w / denom) @ vv
                lse[b, qh, qi] = math.log(denom) + m
    return out, lse


def _ref_fa_verify_np(
    q_np: np.ndarray,
    k_np: np.ndarray,
    v_np: np.ndarray,
    scale: float,
    q_len: int,
    ends: list[int],
):
    B, n_q_groups, n_rows, D = q_np.shape
    n_kv_heads = k_np.shape[1]
    q_chunks = n_q_groups // n_kv_heads
    out = np.zeros((B, n_q_groups, n_rows, D), dtype=np.float32)
    lse = np.full((B, n_q_groups, n_rows), -np.inf, dtype=np.float32)
    for b in range(B):
        end = ends[b]
        for qg in range(n_q_groups):
            kvh = qg // q_chunks
            for r in range(n_rows):
                lim = min(end - q_len + (r % q_len), end - 1)
                if lim < 0:
                    continue
                kk = k_np[b, kvh, : lim + 1].astype(np.float32)
                vv = v_np[b, kvh, : lim + 1].astype(np.float32)
                s = (kk @ q_np[b, qg, r].astype(np.float32)) * scale
                m = float(np.max(s))
                w = np.exp(s - m)
                denom = float(np.sum(w))
                out[b, qg, r] = (w / denom) @ vv
                lse[b, qg, r] = math.log(denom) + m
    return out, lse


def _ref_paged_rows_np(
    q_np: np.ndarray,
    k_np: np.ndarray,
    v_np: np.ndarray,
    scale: float,
    pages_np: np.ndarray,
    ends_np: np.ndarray,
    page_rows: int,
    tail_page: bool,
):
    B, Hq, qL, D = q_np.shape
    Hkv = k_np.shape[1]
    gqa = Hq // Hkv
    N = k_np.shape[2]
    out = np.zeros((B, Hq, qL, D), dtype=np.float32)
    for b in range(B):
        for h in range(Hq):
            kvh = h // gqa
            for l in range(qL):
                end = min(int(ends_np[b, l]), N)
                plist = (
                    list(pages_np[b, kvh, l])
                    if pages_np.ndim == 4
                    else list(pages_np[b, l])
                )
                if tail_page and end > 0:
                    plist.append(end // page_rows)
                uniq = sorted(
                    {int(p) for p in plist if int(p) >= 0 and int(p) * page_rows < end}
                )
                rows = [
                    p * page_rows + i
                    for p in uniq
                    for i in range(page_rows)
                    if p * page_rows + i < end
                ]
                if not rows:
                    continue
                kk = k_np[b, kvh, rows].astype(np.float32)
                vv = v_np[b, kvh, rows].astype(np.float32)
                s = (kk @ q_np[b, h, l].astype(np.float32)) * scale
                w = np.exp(s - float(np.max(s)))
                out[b, h, l] = (w / float(np.sum(w))) @ vv
    return out


def _ref_fa_indexed_np(
    q_np: np.ndarray,
    kv_np: np.ndarray,
    idx_np: np.ndarray,
    scale: float,
    kv_len: int,
):
    _, Hq, Q, D = q_np.shape
    out = np.zeros((1, Hq, Q, D), dtype=np.float32)
    for j in range(Q):
        rows = [int(r) for r in idx_np[j] if 0 <= int(r) < kv_len]
        if not rows:
            continue
        kk = kv_np[0, 0, rows].astype(np.float32)
        s = (q_np[0, :, j].astype(np.float32) @ kk.T) * scale
        m = np.max(s, axis=-1, keepdims=True)
        w = np.exp(s - m)
        out[0, :, j] = (w / np.sum(w, axis=-1, keepdims=True)) @ kk
    return out


def _rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-6))


# ============================================================================
# Generalized stream indices on sdpa_decode_gqa_pool and sdpa_fa_verify_pool
# ============================================================================


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("qL", [1, 3])
def test_decode_gqa_pool_1stream_mla_and_nstream(dtype, qL):
    rng = np.random.default_rng(101 + qL)
    B, Hq, D = 2, 8, 512
    pool_page_rows = 32
    lens = [45, 72]
    max_len = max(lens)
    extent_pages = [3, 4]
    table_cols = 4
    scale = 1.0 / math.sqrt(D)

    # 1-stream K == V MLA pool (k_stream_idx=0, v_stream_idx=0).
    streams_mla = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams_mla,
        table_rows=3,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(
        rng,
        extent_pages,
        3,
        table_cols,
        [(ln + pool_page_rows - 1) // pool_page_rows for ln in lens] + [0],
    )
    kv_rows = [
        mx.array(rng.standard_normal((1, 1, ln, D)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    slabs = _scatter_streams(
        slabs,
        extent_pages,
        roffs,
        streams_mla,
        table,
        pool_page_rows,
        [[r] for r in kv_rows],
        [0, 1],
    )
    params = mx.array([0, 1, lens[0], lens[1]], dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, Hq, qL, D)).astype(np.float32) * 0.3).astype(
        dtype
    )
    mx.eval(q, params)
    ref_pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams_mla, params, 0, 2
    )
    got, got_lse = kq.sdpa_decode_gqa_pool(
        q,
        ref_pool,
        scale,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=max_len,
        return_lse=True,
    )
    _eval_or_skip(got, got_lse)

    kv_pad = np.zeros((B, 1, max_len, D), dtype=np.float32)
    for b, r in enumerate(kv_rows):
        kv_pad[b, :, : lens[b]] = np.array(r.astype(mx.float32))[0]
    ref_out, ref_lse = _ref_decode_gqa_np(
        np.array(q.astype(mx.float32)), kv_pad, kv_pad, scale, lens
    )
    assert _rel_err(np.array(got.astype(mx.float32)), ref_out) < _REL_TOL[dtype]
    np.testing.assert_allclose(np.array(got_lse), ref_lse, atol=2e-2, rtol=2e-2)

    # 6-stream pool where K and V sit at indices 2 and 4 (plus non-matching streams).
    Hkv = 2
    D2 = 128
    streams_n = [
        kq.KVStream(1, 32, 1, mx.uint8),
        kq.KVStream(Hkv, 64, 4, mx.float16),
        kq.KVStream(Hkv, D2, 1, dtype),
        kq.KVStream(1, 16, 2, mx.uint8),
        kq.KVStream(Hkv, D2, 1, dtype),
        kq.KVStream(Hkv, D2, 1, mx.float32),
    ]
    slabs_n, roffs_n, _ = _make_n_stream_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams_n,
        table_rows=3,
        table_cols=table_cols,
    )
    k_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D2)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    v_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D2)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    # Scatter only streams 2 and 4 by constructing a 2-stream view with their offsets.
    sub_roffs = [roffs_n[e * 6 + si] for e in range(len(extent_pages)) for si in (2, 4)]
    slabs_n = _scatter_streams(
        slabs_n,
        extent_pages,
        sub_roffs,
        [streams_n[2], streams_n[4]],
        table,
        pool_page_rows,
        [[k_list[b], v_list[b]] for b in range(B)],
        [0, 1],
    )
    q2 = mx.array(rng.standard_normal((B, 8, qL, D2)).astype(np.float32) * 0.3).astype(
        dtype
    )
    mx.eval(q2)
    ref_n = kq.KVPoolRef(
        slabs_n, extent_pages, roffs_n, table, pool_page_rows, streams_n, params, 0, 2
    )
    got2 = kq.sdpa_decode_gqa_pool(
        q2,
        ref_n,
        1.0 / math.sqrt(D2),
        k_stream_idx=2,
        v_stream_idx=4,
        max_kv_len=max_len,
    )
    _eval_or_skip(got2)

    k_pad = np.zeros((B, Hkv, max_len, D2), dtype=np.float32)
    v_pad = np.zeros((B, Hkv, max_len, D2), dtype=np.float32)
    for b in range(B):
        k_pad[b, :, : lens[b]] = np.array(k_list[b].astype(mx.float32))[0]
        v_pad[b, :, : lens[b]] = np.array(v_list[b].astype(mx.float32))[0]
    ref2, _ = _ref_decode_gqa_np(
        np.array(q2.astype(mx.float32)), k_pad, v_pad, 1.0 / math.sqrt(D2), lens
    )
    assert _rel_err(np.array(got2.astype(mx.float32)), ref2) < _REL_TOL[dtype]


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_fa_verify_pool_1stream_mla_and_nstream(dtype):
    rng = np.random.default_rng(202)
    B, q_len, D = 2, 4, 256
    pool_page_rows = 32
    lens = [38, 66]
    max_len = max(lens)
    extent_pages = [3, 3]
    table_cols = 4
    scale = 1.0 / math.sqrt(D)

    # 1-stream K == V MLA verify.
    streams_1 = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams_1,
        table_rows=2,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(
        rng,
        extent_pages,
        2,
        table_cols,
        [(ln + pool_page_rows - 1) // pool_page_rows for ln in lens],
    )
    kv_rows = [
        mx.array(rng.standard_normal((1, 1, ln, D)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    slabs = _scatter_streams(
        slabs,
        extent_pages,
        roffs,
        streams_1,
        table,
        pool_page_rows,
        [[r] for r in kv_rows],
        [0, 1],
    )
    params = mx.array([0, 1, lens[0], lens[1]], dtype=mx.int32)
    # G=4 -> n_rows = 4 * q_len = 16.
    q = mx.array(
        rng.standard_normal((B, 1, 4 * q_len, D)).astype(np.float32) * 0.3
    ).astype(dtype)
    mx.eval(q, params)
    ref_1 = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams_1, params, 0, 2
    )
    got, got_lse = kq.sdpa_fa_verify_pool(
        q,
        ref_1,
        scale,
        q_len,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=max_len,
        return_lse=True,
    )
    _eval_or_skip(got, got_lse)

    kv_pad = np.zeros((B, 1, max_len, D), dtype=np.float32)
    for b, r in enumerate(kv_rows):
        kv_pad[b, :, : lens[b]] = np.array(r.astype(mx.float32))[0]
    ref_out, ref_lse = _ref_fa_verify_np(
        np.array(q.astype(mx.float32)), kv_pad, kv_pad, scale, q_len, lens
    )
    assert _rel_err(np.array(got.astype(mx.float32)), ref_out) < _REL_TOL[dtype]
    np.testing.assert_allclose(np.array(got_lse), ref_lse, atol=2e-2, rtol=2e-2)

    # 4-stream QSA-style pool: (K, V, k_block, v_block), reading (0, 1) and (2, 3).
    Hkv = 2
    streams_4 = [
        kq.KVStream(Hkv, D, 1, dtype),
        kq.KVStream(Hkv, D, 1, dtype),
        kq.KVStream(Hkv, D, 1, dtype),
        kq.KVStream(Hkv, D, 1, dtype),
    ]
    slabs4, roffs4, _ = _make_n_stream_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams_4,
        table_rows=2,
        table_cols=table_cols,
    )
    k_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    v_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    slabs4 = _scatter_streams(
        slabs4,
        extent_pages,
        roffs4,
        streams_4,
        table,
        pool_page_rows,
        [[k_list[b], v_list[b], k_list[b] * 0.5, v_list[b] * 0.5] for b in range(B)],
        [0, 1],
    )
    q4 = mx.array(
        rng.standard_normal((B, Hkv, 2 * q_len, D)).astype(np.float32) * 0.3
    ).astype(dtype)
    mx.eval(q4)
    ref_4 = kq.KVPoolRef(
        slabs4, extent_pages, roffs4, table, pool_page_rows, streams_4, params, 0, 2
    )
    got4 = kq.sdpa_fa_verify_pool(
        q4, ref_4, scale, q_len, k_stream_idx=2, v_stream_idx=3, max_kv_len=max_len
    )
    _eval_or_skip(got4)
    k_pad = np.zeros((B, Hkv, max_len, D), dtype=np.float32)
    v_pad = np.zeros((B, Hkv, max_len, D), dtype=np.float32)
    for b in range(B):
        k_pad[b, :, : lens[b]] = np.array((k_list[b] * 0.5).astype(mx.float32))[0]
        v_pad[b, :, : lens[b]] = np.array((v_list[b] * 0.5).astype(mx.float32))[0]
    ref4, _ = _ref_fa_verify_np(
        np.array(q4.astype(mx.float32)), k_pad, v_pad, scale, q_len, lens
    )
    assert _rel_err(np.array(got4.astype(mx.float32)), ref4) < _REL_TOL[dtype]


def test_stream_idx_guards():
    dtype = mx.float16
    D = 128
    streams = [
        kq.KVStream(2, D, 1, dtype),
        kq.KVStream(2, D, 1, mx.bfloat16),
        kq.KVStream(4, D, 1, dtype),
        kq.KVStream(2, D, 2, dtype),
    ]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[2], pool_page_rows=32, streams=streams, table_rows=1, table_cols=2
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 32], dtype=mx.int32)
    q = mx.zeros((1, 4, 1, D), dtype=dtype)
    qf = mx.zeros((1, 2, 4, D), dtype=dtype)
    mx.eval(table, params, q, qf)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, params, 0, 1)

    for fn, q_in, extra in [
        (kq.sdpa_decode_gqa_pool, q, {}),
        (kq.sdpa_fa_verify_pool, qf, {"q_len": 2}),
    ]:
        with pytest.raises(ValueError, match="k_stream_idx"):
            fn(q_in, pool, 0.1, k_stream_idx=-1, v_stream_idx=0, **extra)
        with pytest.raises(ValueError, match="k_stream_idx"):
            fn(q_in, pool, 0.1, k_stream_idx=0, v_stream_idx=4, **extra)
        with pytest.raises(ValueError, match="dtype"):
            fn(q_in, pool, 0.1, k_stream_idx=0, v_stream_idx=1, **extra)
        with pytest.raises(ValueError, match="heads"):
            fn(q_in, pool, 0.1, k_stream_idx=0, v_stream_idx=2, **extra)
        with pytest.raises(ValueError, match="tokens_per_row"):
            fn(q_in, pool, 0.1, k_stream_idx=0, v_stream_idx=3, **extra)


# ============================================================================
# Pooled paged-rows SDPA (sdpa_paged_rows_pool)
# ============================================================================


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "D,page_rows,Hq,Hkv,qL,window,per_head_pages,use_ends,tail_page",
    [
        (64, 0, 8, 2, 3, -1, False, True, True),
        (128, 0, 8, 2, 4, 0, True, True, False),
        (256, 0, 12, 2, 4, 2, False, False, True),
        (256, 4, 16, 2, 8, -1, False, True, True),
        (256, 4, 8, 2, 64, -1, False, True, True),  # hits bmask_nax on tensor-op GPU
        (
            256,
            4,
            32,
            8,
            64,
            -1,
            False,
            False,
            True,
        ),  # hits 1pass_nax: B=2 * Hkv=8 * n_win=16 = 256 >= max(32, gpu_core_count())
        (512, 0, 8, 1, 3, -1, False, True, True),
    ],
)
def test_sdpa_paged_rows_pool_parity(
    dtype,
    D,
    page_rows,
    Hq,
    Hkv,
    qL,
    window,
    per_head_pages,
    use_ends,
    tail_page,
    monkeypatch,
):
    rng = np.random.default_rng(D * 19 + qL * 7 + page_rows)
    pr = page_rows or _TILE[D]
    B = 2 if (qL <= 8 or (D == 256 and page_rows == 4 and not use_ends)) else 1
    pool_page_rows = 32
    lens = [max(qL + 2 * pr, 96 + 5 * b) for b in range(B)]
    max_len = max(lens)
    pages_needed = [(ln + pool_page_rows - 1) // pool_page_rows for ln in lens]
    extent_pages = [max(2, sum(pages_needed) // 2 + 1), max(2, sum(pages_needed))]
    table_cols = max(pages_needed) + 1

    streams = [kq.KVStream(Hkv, D, 1, dtype), kq.KVStream(Hkv, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B + 1,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(
        rng, extent_pages, B + 1, table_cols, pages_needed + [0]
    )
    k_rows = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    v_rows = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            dtype
        )
        for ln in lens
    ]
    slabs = _scatter_streams(
        slabs,
        extent_pages,
        roffs,
        streams,
        table,
        pool_page_rows,
        [[k_rows[b], v_rows[b]] for b in range(B)],
        list(range(B)),
    )

    q = mx.array(rng.standard_normal((B, Hq, qL, D)).astype(np.float32) * 0.3).astype(
        dtype
    )
    ends_np = np.zeros((B, qL), dtype=np.int32)
    for b in range(B):
        if use_ends:
            ends_np[b] = np.clip(lens[b] - qL + 1 + np.arange(qL), 1, lens[b]).astype(
                np.int32
            )
        else:
            ends_np[b] = lens[b]

    n_sel = min(6, max(2, lens[0] // pr))
    if per_head_pages:
        pages_np = np.full((B, Hkv, qL, n_sel), -1, dtype=np.int32)
        for b in range(B):
            for kvh in range(Hkv):
                for l in range(qL):
                    avail = max(1, int(ends_np[b, l]) // pr)
                    chosen = rng.integers(0, avail, size=n_sel, dtype=np.int32)
                    # Include an intentional duplicate and a negative sentinel.
                    chosen[-1] = -1
                    if n_sel >= 3:
                        chosen[1] = chosen[0]
                    pages_np[b, kvh, l] = chosen
    else:
        pages_np = np.full((B, qL, n_sel), -1, dtype=np.int32)
        for b in range(B):
            for l in range(qL):
                avail = max(1, int(ends_np[b, l]) // pr)
                chosen = rng.integers(0, avail, size=n_sel, dtype=np.int32)
                chosen[-1] = -1
                if n_sel >= 3:
                    chosen[1] = chosen[0]
                pages_np[b, l] = chosen

    params = mx.array(list(range(B)) + lens, dtype=mx.int32)
    pages_mx = mx.array(pages_np)
    ends_mx = mx.array(ends_np) if use_ends else None
    mx.eval(q, params, pages_mx)
    if ends_mx is not None:
        mx.eval(ends_mx)

    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, B
    )
    scale = 1.0 / math.sqrt(D)

    k_pad = np.zeros((B, Hkv, max_len, D), dtype=np.float32)
    v_pad = np.zeros((B, Hkv, max_len, D), dtype=np.float32)
    for b in range(B):
        k_pad[b, :, : lens[b]] = np.array(k_rows[b].astype(mx.float32))[0]
        v_pad[b, :, : lens[b]] = np.array(v_rows[b].astype(mx.float32))[0]
    ref = _ref_paged_rows_np(
        np.array(q.astype(mx.float32)),
        k_pad,
        v_pad,
        scale,
        pages_np,
        ends_np,
        pr,
        tail_page,
    )

    # Test default (NAX on tensor-op GPU) and forced ALU (KQ_DISABLE_NAX=1).
    modes = ["0", "1"] if _HAS_METAL else ["0"]
    for disable_nax in modes:
        monkeypatch.setenv("KQ_DISABLE_NAX", disable_nax)
        got = kq.sdpa_paged_rows_pool(
            q,
            pool,
            scale,
            pages_mx,
            ends=ends_mx,
            page_rows=page_rows,
            tail_page=tail_page,
            window=window,
            max_kv_len=max_len,
        )
        _eval_or_skip(got)
        assert _rel_err(np.array(got.astype(mx.float32)), ref) < _REL_TOL[dtype]


@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize("slab_byte_offset", [0, 8])
def test_sdpa_paged_rows_pool_extents_and_8b_align(n_extents, slab_byte_offset):
    rng = np.random.default_rng(303 + n_extents + slab_byte_offset)
    dtype = mx.float16
    B, Hq, Hkv, qL, D = 1, 8, 2, 4, 256
    pool_page_rows = 32
    ln = n_extents * pool_page_rows if n_extents <= 4 else 16 * pool_page_rows
    extent_pages = [1] * n_extents
    if n_extents == 1:
        extent_pages = [4]
        ln = 96
    n_pages_needed = (ln + pool_page_rows - 1) // pool_page_rows
    streams = [kq.KVStream(Hkv, D, 1, dtype), kq.KVStream(Hkv, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=1,
        table_cols=n_pages_needed,
        slab_byte_offset=slab_byte_offset,
    )
    table = _assign_scattered_pages(
        rng, extent_pages, 1, n_pages_needed, [n_pages_needed]
    )
    k_row = mx.array(
        rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3
    ).astype(dtype)
    v_row = mx.array(
        rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3
    ).astype(dtype)
    slabs = _scatter_streams(
        slabs,
        extent_pages,
        roffs,
        streams,
        table,
        pool_page_rows,
        [[k_row, v_row]],
        [0],
    )
    q = mx.array(rng.standard_normal((B, Hq, qL, D)).astype(np.float32) * 0.3).astype(
        dtype
    )
    pr = 4
    n_blocks = ln // pr
    # Sample pages spanning all extents.
    pages_np = np.stack(
        [np.linspace(0, n_blocks - 1, 16, dtype=np.int32) for _ in range(qL)], axis=0
    )[None]
    ends_np = np.full((B, qL), ln, dtype=np.int32)
    params = mx.array([0, ln], dtype=mx.int32)
    mx.eval(q, params)
    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, 1
    )
    scale = 1.0 / math.sqrt(D)
    got = kq.sdpa_paged_rows_pool(
        q,
        pool,
        scale,
        mx.array(pages_np),
        ends=mx.array(ends_np),
        page_rows=pr,
        tail_page=True,
        max_kv_len=ln,
    )
    _eval_or_skip(got)
    ref = _ref_paged_rows_np(
        np.array(q.astype(mx.float32)),
        np.array(k_row.astype(mx.float32)),
        np.array(v_row.astype(mx.float32)),
        scale,
        pages_np,
        ends_np,
        pr,
        True,
    )
    assert _rel_err(np.array(got.astype(mx.float32)), ref) < _REL_TOL[dtype]


@pytest.mark.parametrize("window", [0, -1])
def test_sdpa_paged_rows_pool_runtime_nan_and_cache0(window):
    rng = np.random.default_rng(404 + window)
    dtype = mx.float16
    B, Hq, Hkv, qL, D = 2, 8, 2, 2, 256
    pool_page_rows = 32
    streams = [kq.KVStream(Hkv, D, 1, dtype), kq.KVStream(Hkv, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=2,
        table_cols=2,
    )
    # Row 0 has page 0 mapped, page 1 unmapped (-1). Row 1 has both pages mapped.
    table = mx.array([[0, -1], [0, 1]], dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, Hq, qL, D)).astype(np.float32) * 0.3).astype(
        dtype
    )
    pages_mx = mx.array(
        [[[0, 8], [0, 8]], [[0, 8], [0, 8]]], dtype=mx.int32
    )  # page 8 * 4 = row 32 -> pool page 1 (unmapped for row 0)
    # Lazy params so host check defers to runtime NaN.
    params_lazy = mx.array([0, 1, 48, 48], dtype=mx.int32) + mx.zeros(
        (4,), dtype=mx.int32
    )
    pool = kq.KVPoolRef(
        slabs, [2], roffs, table, pool_page_rows, streams, params_lazy, 0, 2
    )
    out = kq.sdpa_paged_rows_pool(
        q, pool, 1.0 / math.sqrt(D), pages_mx, page_rows=4, window=window, max_kv_len=64
    )
    _eval_or_skip(out)
    out_np = np.array(out.astype(mx.float32))
    assert np.all(np.isnan(out_np[0])), "unmapped active page must return NaN"
    assert np.all(np.isfinite(out_np[1])), "valid row must remain finite"

    # Runtime OOB trow and OOB len -> NaN.
    bad_params = mx.array([-1, 1, 32, 99], dtype=mx.int32) + mx.zeros(
        (4,), dtype=mx.int32
    )
    pool_bad = kq.KVPoolRef(
        slabs, [2], roffs, table, pool_page_rows, streams, bad_params, 0, 2
    )
    out_bad = kq.sdpa_paged_rows_pool(
        q,
        pool_bad,
        1.0 / math.sqrt(D),
        mx.zeros((B, qL, 2), dtype=mx.int32),
        page_rows=4,
        window=window,
        max_kv_len=64,
    )
    _eval_or_skip(out_bad)
    out_bad_np = np.array(out_bad.astype(mx.float32))
    assert np.all(np.isnan(out_bad_np[0]))
    assert np.all(np.isnan(out_bad_np[1]))

    # Repeated calls under cache_limit(0) + mx.compile.
    old_limit = mx.set_cache_limit(0)
    try:
        good_params = mx.array([1, 1, 48, 48], dtype=mx.int32)
        mx.eval(good_params)

        def run_once(q_in, p_in):
            pref = kq.KVPoolRef(
                slabs, [2], roffs, table, pool_page_rows, streams, p_in, 0, 2
            )
            return kq.sdpa_paged_rows_pool(
                q_in,
                pref,
                1.0 / math.sqrt(D),
                mx.zeros((B, qL, 2), dtype=mx.int32),
                page_rows=4,
                window=window,
                max_kv_len=64,
            )

        compiled = mx.compile(run_once)
        r1 = run_once(q, good_params)
        r2 = compiled(q, good_params)
        _eval_or_skip(r1, r2)
        np.testing.assert_allclose(
            np.array(r1.astype(mx.float32)), np.array(r2.astype(mx.float32)), atol=1e-3
        )
    finally:
        mx.set_cache_limit(old_limit)


@pytest.mark.parametrize("route", ["bmask_nax", "1pass_nax"])
def test_sdpa_paged_rows_pool_nax_routes_runtime_nan(route):
    """Cover runtime NaN on both bmask_nax (has_ends=True, qL=64) and 1pass_nax
    (has_ends=False, B=2, Hkv=8, Hq=32, qL=64 -> 256 >= max(32, cores))."""
    rng = np.random.default_rng(4041 if route == "bmask_nax" else 4042)
    dtype = mx.float16
    B, qL, D = 2, 64, 256
    Hkv = 2 if route == "bmask_nax" else 8
    Hq = 8 if route == "bmask_nax" else 32
    pool_page_rows = 32
    streams = [kq.KVStream(Hkv, D, 1, dtype), kq.KVStream(Hkv, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=2,
        table_cols=2,
    )
    # Row 0 has page 1 unmapped (-1). Row 1 has both pages mapped.
    table = mx.array([[0, -1], [0, 1]], dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, Hq, qL, D)).astype(np.float32) * 0.2).astype(
        dtype
    )
    # Page 8 * 4 = row 32 -> pool page 1 (unmapped for row 0).
    pages_mx = mx.array(np.broadcast_to(np.array([0, 8], dtype=np.int32), (B, qL, 2)))
    ends_mx = mx.full((B, qL), 48, dtype=mx.int32) if route == "bmask_nax" else None
    params_lazy = mx.array([0, 1, 48, 48], dtype=mx.int32) + mx.zeros(
        (4,), dtype=mx.int32
    )
    mx.eval(table, q, pages_mx)
    if ends_mx is not None:
        mx.eval(ends_mx)
    pool = kq.KVPoolRef(
        slabs, [2], roffs, table, pool_page_rows, streams, params_lazy, 0, 2
    )
    out = kq.sdpa_paged_rows_pool(
        q,
        pool,
        1.0 / math.sqrt(D),
        pages_mx,
        ends=ends_mx,
        page_rows=4,
        window=-1,
        max_kv_len=64,
    )
    _eval_or_skip(out)
    out_np = np.array(out.astype(mx.float32))
    assert np.all(np.isnan(out_np[0])), f"{route}: unmapped page must return NaN"
    assert np.all(np.isfinite(out_np[1])), f"{route}: valid row must stay finite"

    # Runtime OOB trow and OOB len -> NaN.
    bad_params = mx.array([-1, 1, 32, 99], dtype=mx.int32) + mx.zeros(
        (4,), dtype=mx.int32
    )
    ends_bad = (
        mx.array(
            np.stack(
                [np.full((qL,), 32, dtype=np.int32), np.full((qL,), 99, dtype=np.int32)]
            )
        )
        + mx.zeros((B, qL), dtype=mx.int32)
        if route == "bmask_nax"
        else None
    )
    pool_bad = kq.KVPoolRef(
        slabs, [2], roffs, table, pool_page_rows, streams, bad_params, 0, 2
    )
    out_bad = kq.sdpa_paged_rows_pool(
        q,
        pool_bad,
        1.0 / math.sqrt(D),
        mx.zeros((B, qL, 2), dtype=mx.int32),
        ends=ends_bad,
        page_rows=4,
        window=-1,
        max_kv_len=64,
    )
    _eval_or_skip(out_bad)
    out_bad_np = np.array(out_bad.astype(mx.float32))
    assert np.all(np.isnan(out_bad_np[0])), route
    assert np.all(np.isnan(out_bad_np[1])), route


@_REQUIRES_METAL
def test_sdpa_paged_rows_pool_direct_replay():
    rng = np.random.default_rng(405)
    dtype = mx.float16
    B, Hq, Hkv, qL, D = 1, 8, 2, 4, 256
    pool_page_rows = 32
    streams = [kq.KVStream(Hkv, D, 1, dtype), kq.KVStream(Hkv, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[3],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=1,
        table_cols=3,
    )
    table = mx.array([[0, 1, 2]], dtype=mx.int32)
    k_row = mx.array(
        rng.standard_normal((1, Hkv, 80, D)).astype(np.float32) * 0.3
    ).astype(dtype)
    v_row = mx.array(
        rng.standard_normal((1, Hkv, 80, D)).astype(np.float32) * 0.3
    ).astype(dtype)
    slabs = _scatter_streams(
        slabs, [3], roffs, streams, table, pool_page_rows, [[k_row, v_row]], [0]
    )
    q = mx.array(rng.standard_normal((B, Hq, qL, D)).astype(np.float32) * 0.3).astype(
        dtype
    )
    pages_mx = mx.array(rng.integers(0, 8, size=(B, qL, 4), dtype=np.int32))
    params_arr, params_mv = kq.arena_alloc([2], 4)
    params_i32 = params_arr.view(mx.int32)
    params_np = np.frombuffer(params_mv, dtype=np.int32)
    params_np[:] = [0, 40]
    mx.eval(q, pages_mx, params_i32)

    def build_graph(s0, tab, prm, q_in, pg_in):
        pref = kq.KVPoolRef([s0], [3], roffs, tab, pool_page_rows, streams, prm, 0, 1)
        return [
            kq.sdpa_paged_rows_pool(
                q_in, pref, 1.0 / math.sqrt(D), pg_in, page_rows=4, max_kv_len=96
            )
        ]

    was_env = kq.env_cache(True)
    handle = None
    try:
        ins0 = [slabs[0], table, params_i32, q, pages_mx]
        handle = kq.fuse_graph(ins0, build_graph(*ins0), direct=True)
        names = kq.fused_info(handle)[0]
        assert "KQuantSDPAPagedRowsPool" in names, names
        pad = mx.zeros((64,), dtype=mx.uint8)
        moved_buf = mx.concatenate([pad, slabs[0], pad])
        mx.eval(moved_buf)
        moved_slab = moved_buf[64 : 64 + slabs[0].nbytes]
        for s_in, cur_len in (
            (slabs[0], 40),
            (slabs[0], 64),
            (moved_slab, 72),
            (moved_slab, 48),
            (slabs[0], 56),
        ):
            params_np[:] = [0, cur_len]
            (y,) = kq.fused_call(handle, [s_in, table, params_i32, q, pages_mx])
            p_chk = mx.array([0, cur_len], dtype=mx.int32)
            mx.eval(y, p_chk)
            (e,) = build_graph(s_in, table, p_chk, q, pages_mx)
            _eval_or_skip(e)
            assert mx.array_equal(y, e)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        assert info["replays"] >= 3, info
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was_env)


def test_sdpa_paged_rows_pool_guards():
    dtype = mx.float16
    D = 256
    streams = [kq.KVStream(2, D, 1, dtype), kq.KVStream(2, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[2], pool_page_rows=32, streams=streams, table_rows=1, table_cols=2
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 32], dtype=mx.int32)
    q = mx.zeros((1, 4, 2, D), dtype=dtype)
    pages = mx.zeros((1, 2, 4), dtype=mx.int32)
    ends = mx.array([[16, 32]], dtype=mx.int32)
    mx.eval(table, params, q, pages, ends)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, params, 0, 1)

    with pytest.raises(ValueError, match="window"):
        kq.sdpa_paged_rows_pool(q, pool, 0.1, pages, window=33)
    with pytest.raises(ValueError, match="4-D"):
        kq.sdpa_paged_rows_pool(mx.zeros((4, 2, D), dtype=dtype), pool, 0.1, pages)
    with pytest.raises(ValueError, match="positive"):
        kq.sdpa_paged_rows_pool(mx.zeros((1, 0, 2, D), dtype=dtype), pool, 0.1, pages)
    with pytest.raises(ValueError, match="head_dim"):
        kq.sdpa_paged_rows_pool(mx.zeros((1, 4, 2, 96), dtype=dtype), pool, 0.1, pages)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        kq.sdpa_paged_rows_pool(
            mx.zeros((1, 4, 2, D), dtype=mx.float32), pool, 0.1, pages
        )
    with pytest.raises(ValueError, match="splits"):
        kq.sdpa_paged_rows_pool(q, pool, 0.1, pages, splits=129)
    with pytest.raises(ValueError, match="page_rows"):
        kq.sdpa_paged_rows_pool(q, pool, 0.1, pages, page_rows=8)
    with pytest.raises(ValueError, match="ends"):
        kq.sdpa_paged_rows_pool(
            q, pool, 0.1, pages, ends=mx.zeros((1, 3), dtype=mx.int32)
        )
    with pytest.raises(ValueError, match="multiple"):
        kq.sdpa_paged_rows_pool(mx.zeros((1, 3, 2, D), dtype=dtype), pool, 0.1, pages)
    with pytest.raises(ValueError, match="gqa_factor"):
        kq.sdpa_paged_rows_pool(mx.zeros((1, 34, 2, D), dtype=dtype), pool, 0.1, pages)
    with pytest.raises(ValueError, match="pages"):
        kq.sdpa_paged_rows_pool(q, pool, 0.1, mx.zeros((1, 2, 4), dtype=mx.uint32))
    with pytest.raises(ValueError, match="pages"):
        kq.sdpa_paged_rows_pool(q, pool, 0.1, mx.zeros((1, 3, 2, 4), dtype=mx.int32))
    with pytest.raises(ValueError, match="max_kv_len"):
        lazy_p = mx.array([0, 32], dtype=mx.int32) + mx.zeros((2,), dtype=mx.int32)
        p_lazy = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, lazy_p, 0, 1)
        kq.sdpa_paged_rows_pool(q, p_lazy, 0.1, pages, max_kv_len=0)
    with pytest.raises(ValueError, match="aligned"):
        bad_slab = mx.zeros((slabs[0].size + 2,), dtype=mx.uint8)[2:]
        mx.eval(bad_slab)
        p_unaligned = kq.KVPoolRef(
            [bad_slab], [2], roffs, table, 32, streams, params, 0, 1
        )
        kq.sdpa_paged_rows_pool(q, p_unaligned, 0.1, pages, max_kv_len=64)
    with pytest.raises(ValueError, match="multiple of 32"):
        p_bad_pr = kq.KVPoolRef(slabs, [2], roffs, table, 16, streams, params, 0, 1)
        kq.sdpa_paged_rows_pool(q, p_bad_pr, 0.1, pages, max_kv_len=32)


# ============================================================================
# Pooled indexed FlashAttention (sdpa_fa_indexed_pool)
# ============================================================================


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize("use_ends", [False, True])
def test_sdpa_fa_indexed_pool_parity(dtype, n_extents, use_ends, monkeypatch):
    rng = np.random.default_rng(505 + n_extents + int(use_ends))
    Hq, Q, D, M = 36, 3, 512, 48
    pool_page_rows = 32
    extent_pages = [1] * n_extents if n_extents > 1 else [4]
    total_pages = sum(extent_pages)
    kv_len = total_pages * pool_page_rows - 7

    # Put the MLA latent stream at index 1 (after a dummy stream at index 0).
    streams = [
        kq.KVStream(1, 64, 1, mx.uint8),
        kq.KVStream(1, D, 1, dtype),
    ]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=2,
        table_cols=total_pages,
    )
    table = _assign_scattered_pages(rng, extent_pages, 2, total_pages, [total_pages, 0])
    kv_row = mx.array(
        rng.standard_normal((1, 1, kv_len, D)).astype(np.float32) * 0.25
    ).astype(dtype)
    dummy_row = mx.zeros((1, 1, kv_len, 64), dtype=mx.uint8)
    slabs = _scatter_streams(
        slabs,
        extent_pages,
        roffs,
        streams,
        table,
        pool_page_rows,
        [[dummy_row, kv_row]],
        [0],
    )

    q = mx.array(rng.standard_normal((1, Hq, Q, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    idx_np = rng.integers(0, kv_len, size=(Q, M), dtype=np.int32)
    idx_np[:, -3:] = np.array([-1, kv_len, kv_len + 5], dtype=np.int32)
    effective_len = kv_len - 10 if use_ends else kv_len
    ends_mx = mx.array([effective_len], dtype=mx.int32) if use_ends else None
    params = mx.array([0, kv_len], dtype=mx.int32)
    idx_mx = mx.array(idx_np)
    mx.eval(q, params, idx_mx)
    if ends_mx is not None:
        mx.eval(ends_mx)

    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, 1
    )
    scale = 1.0 / math.sqrt(D)
    ref = _ref_fa_indexed_np(
        np.array(q.astype(mx.float32)),
        np.array(kv_row.astype(mx.float32)),
        idx_np,
        scale,
        effective_len,
    )

    modes = ["1", "0"] if _HAS_METAL else ["1"]
    for idx_nax in modes:
        monkeypatch.setenv("KQ_SDPA_IDX_NAX", idx_nax)
        got = kq.sdpa_fa_indexed_pool(
            q,
            pool,
            idx_mx,
            scale,
            ends=ends_mx,
            kv_stream_idx=1,
            max_kv_len=kv_len,
        )
        _eval_or_skip(got)
        assert _rel_err(np.array(got.astype(mx.float32)), ref) < _REL_TOL[dtype]


def test_sdpa_fa_indexed_pool_8b_align_runtime_nan_and_cache0(monkeypatch):
    rng = np.random.default_rng(606)
    dtype = mx.float16
    Hq, Q, D = 32, 2, 512
    pool_page_rows = 32
    streams = [kq.KVStream(1, D, 1, dtype)]
    table = mx.array([[0, -1], [0, 1]], dtype=mx.int32)
    kv_row = mx.array(
        rng.standard_normal((1, 1, 64, D)).astype(np.float32) * 0.2
    ).astype(dtype)
    q = mx.array(rng.standard_normal((1, Hq, Q, D)).astype(np.float32) * 0.2).astype(
        dtype
    )
    idx_np = np.tile(np.arange(0, 48, 3, dtype=np.int32), (Q, 1))
    idx_mx = mx.array(idx_np)
    scale = 1.0 / math.sqrt(D)
    params_ok = mx.array([1, 64], dtype=mx.int32)
    mx.eval(table, kv_row, q, idx_mx, params_ok)

    # 1. Separate 8B-aligned slab check (falls back to ALU on GPU, works on CPU).
    slabs_8b, roffs_8b, _ = _make_n_stream_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=2,
        table_cols=2,
        slab_byte_offset=8,
    )
    slabs_8b = _scatter_streams(
        slabs_8b, [2], roffs_8b, streams, table, pool_page_rows, [[kv_row]], [1]
    )
    pool_8b = kq.KVPoolRef(
        slabs_8b, [2], roffs_8b, table, pool_page_rows, streams, params_ok, 0, 1
    )
    got_8b = kq.sdpa_fa_indexed_pool(q, pool_8b, idx_mx, scale, max_kv_len=64)
    _eval_or_skip(got_8b)
    ref_ok = _ref_fa_indexed_np(
        np.array(q.astype(mx.float32)),
        np.array(kv_row.astype(mx.float32)),
        idx_np,
        scale,
        64,
    )
    assert _rel_err(np.array(got_8b.astype(mx.float32)), ref_ok) < _REL_TOL[dtype]

    # 2. 16B-aligned pool so idx_nax="1" actually runs NAX and idx_nax="0" runs ALU
    # for runtime NaN and set_cache_limit(0).
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=2,
        table_cols=2,
        slab_byte_offset=0,
    )
    slabs = _scatter_streams(
        slabs, [2], roffs, streams, table, pool_page_rows, [[kv_row]], [1]
    )
    pool_ok = kq.KVPoolRef(
        slabs, [2], roffs, table, pool_page_rows, streams, params_ok, 0, 1
    )

    for idx_nax in ["1", "0"] if _HAS_METAL else ["1"]:
        monkeypatch.setenv("KQ_SDPA_IDX_NAX", idx_nax)
        got_ok = kq.sdpa_fa_indexed_pool(q, pool_ok, idx_mx, scale, max_kv_len=64)
        _eval_or_skip(got_ok)
        assert _rel_err(np.array(got_ok.astype(mx.float32)), ref_ok) < _REL_TOL[dtype]

        lazy_p = mx.array([0, 48], dtype=mx.int32) + mx.zeros((2,), dtype=mx.int32)
        pool_bad = kq.KVPoolRef(
            slabs, [2], roffs, table, pool_page_rows, streams, lazy_p, 0, 1
        )
        out_bad = kq.sdpa_fa_indexed_pool(q, pool_bad, idx_mx, scale, max_kv_len=64)
        _eval_or_skip(out_bad)
        assert np.all(np.isnan(np.array(out_bad.astype(mx.float32))))

        lazy_trow = mx.array([5, 48], dtype=mx.int32) + mx.zeros((2,), dtype=mx.int32)
        pool_oob = kq.KVPoolRef(
            slabs, [2], roffs, table, pool_page_rows, streams, lazy_trow, 0, 1
        )
        out_oob = kq.sdpa_fa_indexed_pool(q, pool_oob, idx_mx, scale, max_kv_len=64)
        _eval_or_skip(out_oob)
        assert np.all(np.isnan(np.array(out_oob.astype(mx.float32))))

        old_limit = mx.set_cache_limit(0)
        try:
            r1 = kq.sdpa_fa_indexed_pool(q, pool_ok, idx_mx, scale, max_kv_len=64)
            r2 = kq.sdpa_fa_indexed_pool(q, pool_ok, idx_mx, scale, max_kv_len=64)
            _eval_or_skip(r1, r2)
            np.testing.assert_allclose(
                np.array(r1.astype(mx.float32)),
                np.array(r2.astype(mx.float32)),
                atol=1e-3,
            )
        finally:
            mx.set_cache_limit(old_limit)


@_REQUIRES_METAL
def test_sdpa_fa_indexed_pool_direct_replay():
    rng = np.random.default_rng(607)
    dtype = mx.float16
    Hq, Q, D, M = 32, 2, 512, 16
    streams = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[2], pool_page_rows=32, streams=streams, table_rows=1, table_cols=2
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    kv_row = mx.array(
        rng.standard_normal((1, 1, 64, D)).astype(np.float32) * 0.2
    ).astype(dtype)
    slabs = _scatter_streams(slabs, [2], roffs, streams, table, 32, [[kv_row]], [0])
    q = mx.array(rng.standard_normal((1, Hq, Q, D)).astype(np.float32) * 0.2).astype(
        dtype
    )
    idx_mx = mx.array(rng.integers(0, 60, size=(Q, M), dtype=np.int32))
    params_arr, params_mv = kq.arena_alloc([2], 4)
    params_i32 = params_arr.view(mx.int32)
    params_np = np.frombuffer(params_mv, dtype=np.int32)
    params_np[:] = [0, 40]
    mx.eval(q, idx_mx, params_i32)

    def build_graph(s0, tab, prm, q_in, ix_in):
        pref = kq.KVPoolRef([s0], [2], roffs, tab, 32, streams, prm, 0, 1)
        return [
            kq.sdpa_fa_indexed_pool(
                q_in, pref, ix_in, 1.0 / math.sqrt(D), max_kv_len=64
            )
        ]

    was_env = kq.env_cache(True)
    handle = None
    try:
        ins0 = [slabs[0], table, params_i32, q, idx_mx]
        handle = kq.fuse_graph(ins0, build_graph(*ins0), direct=True)
        names = kq.fused_info(handle)[0]
        assert "KQuantSDPAFAIndexedPool" in names, names
        pad = mx.zeros((64,), dtype=mx.uint8)
        moved_buf = mx.concatenate([pad, slabs[0], pad])
        mx.eval(moved_buf)
        moved_slab = moved_buf[64 : 64 + slabs[0].nbytes]
        for s_in, cur_len in (
            (slabs[0], 40),
            (slabs[0], 52),
            (moved_slab, 64),
            (moved_slab, 48),
            (slabs[0], 60),
        ):
            params_np[:] = [0, cur_len]
            (y,) = kq.fused_call(handle, [s_in, table, params_i32, q, idx_mx])
            p_chk = mx.array([0, cur_len], dtype=mx.int32)
            mx.eval(y, p_chk)
            (e,) = build_graph(s_in, table, p_chk, q, idx_mx)
            _eval_or_skip(e)
            assert mx.array_equal(y, e)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        assert info["replays"] >= 3, info
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was_env)


def test_sdpa_fa_indexed_pool_guards():
    dtype = mx.float16
    D = 512
    streams = [kq.KVStream(1, D, 1, dtype), kq.KVStream(2, D, 1, dtype)]
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[2], pool_page_rows=32, streams=streams, table_rows=1, table_cols=2
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 32], dtype=mx.int32)
    q = mx.zeros((1, 8, 2, D), dtype=dtype)
    idx = mx.zeros((2, 8), dtype=mx.int32)
    mx.eval(table, params, q, idx)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, params, 0, 1)

    with pytest.raises(ValueError, match="4-D"):
        kq.sdpa_fa_indexed_pool(mx.zeros((8, 2, D), dtype=dtype), pool, idx, 0.1)
    with pytest.raises(ValueError, match="batch size"):
        kq.sdpa_fa_indexed_pool(mx.zeros((2, 8, 2, D), dtype=dtype), pool, idx, 0.1)
    with pytest.raises(ValueError, match="512"):
        kq.sdpa_fa_indexed_pool(mx.zeros((1, 8, 2, 256), dtype=dtype), pool, idx, 0.1)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        kq.sdpa_fa_indexed_pool(
            mx.zeros((1, 8, 2, D), dtype=mx.float32), pool, idx, 0.1
        )
    with pytest.raises(ValueError, match="idx"):
        kq.sdpa_fa_indexed_pool(q, pool, mx.zeros((3, 8), dtype=mx.int32), 0.1)
    with pytest.raises(ValueError, match="idx"):
        kq.sdpa_fa_indexed_pool(q, pool, mx.zeros((2, 8), dtype=mx.uint32), 0.1)
    with pytest.raises(ValueError, match="splits"):
        kq.sdpa_fa_indexed_pool(q, pool, idx, 0.1, splits=129)
    with pytest.raises(ValueError, match="ends"):
        kq.sdpa_fa_indexed_pool(q, pool, idx, 0.1, ends=mx.zeros((2,), dtype=mx.int32))
    with pytest.raises(ValueError, match="exactly 1 head"):
        kq.sdpa_fa_indexed_pool(q, pool, idx, 0.1, kv_stream_idx=1)
    with pytest.raises(ValueError, match="k_stream_idx"):
        kq.sdpa_fa_indexed_pool(q, pool, idx, 0.1, kv_stream_idx=5)


# ============================================================================
# Zero-copy single-run kv_pool_view in dsa_sparse_attention
# ============================================================================


@_REQUIRES_METAL
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dsa_sparse_attention_kv_pool_view_zero_copy(dtype):
    rng = np.random.default_rng(707)
    H, D = 64, 512
    qL = 2
    local_len = 64
    pooled_len = 96
    topk_n = 32
    ratio = 4
    window = 32
    q_offset = 256
    pool_page_rows = 32

    # Build a 2-stream pool with stream 0 = local latent [1, local_len, D],
    # stream 1 = pooled latent [1, pooled_len, D] using contiguous single-run
    # pages (0, 1, 2, ...) so kv_pool_view returns zero-copy views directly into
    # the slab.
    streams = [
        kq.KVStream(1, D, 1, dtype),
        kq.KVStream(1, D, 1, dtype),
    ]
    n_pages = 4
    slabs, roffs, _ = _make_n_stream_pool(
        extent_pages=[n_pages],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=1,
        table_cols=n_pages,
    )
    table = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
    local_src = mx.array(
        rng.standard_normal((1, 1, local_len, D)).astype(np.float32) * 0.25
    ).astype(dtype)
    pooled_src = mx.array(
        rng.standard_normal((1, 1, pooled_len, D)).astype(np.float32) * 0.25
    ).astype(dtype)
    # Scatter stream 0 (local) and stream 1 (pooled) separately.
    slabs = _scatter_streams(
        slabs,
        [n_pages],
        [roffs[0]],
        [streams[0]],
        table,
        pool_page_rows,
        [[local_src]],
        [0],
    )
    slabs = _scatter_streams(
        slabs,
        [n_pages],
        [roffs[1]],
        [streams[1]],
        table,
        pool_page_rows,
        [[pooled_src]],
        [0],
    )

    local_view = kq.kv_pool_view(
        slabs[0], n_pages, pool_page_rows, streams[0], roffs[0], 0, local_len
    )
    pooled_view = kq.kv_pool_view(
        slabs[0], n_pages, pool_page_rows, streams[1], roffs[1], 0, pooled_len
    ).reshape(1, pooled_len, D)

    q = mx.array(rng.standard_normal((1, H, qL, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    sinks = mx.array(rng.standard_normal((H,)).astype(np.float32) * 0.2).astype(dtype)
    topk_np = np.stack(
        [rng.choice(pooled_len, size=topk_n, replace=False) for _ in range(qL)], axis=0
    ).astype(np.uint32)[None, None]
    topk = mx.array(topk_np)
    mx.eval(q, sinks, topk, local_view, pooled_view)
    assert kq.buffer_id(local_view) == kq.buffer_id(slabs[0])
    assert kq.buffer_id(pooled_view) == kq.buffer_id(slabs[0])

    scale = 1.0 / math.sqrt(D)
    got_view = kq.dsa_sparse_attention(
        q, local_view, pooled_view, topk, sinks, scale, q_offset, ratio, window
    )
    h = kq.fuse_graph(
        [q, local_view, pooled_view, topk, sinks], [got_view], direct=False
    )
    try:
        names = kq.fused_info(h)[0]
        assert "Contiguous" not in names, names
    finally:
        kq.fuse_release(h)
    got_dense = kq.dsa_sparse_attention(
        q,
        local_src,
        pooled_src.reshape(1, pooled_len, D),
        topk,
        sinks,
        scale,
        q_offset,
        ratio,
        window,
    )
    _eval_or_skip(got_view, got_dense)
    np.testing.assert_allclose(
        np.array(got_view.astype(mx.float32)),
        np.array(got_dense.astype(mx.float32)),
        atol=1e-4,
    )


@_REQUIRES_METAL
def test_pool_ops_direct_check_subprocess():
    """Run KQ_FUSED_DIRECT_CHECK=1 in a child process across all 6 newly
    direct-listed pool primitives (gather_rows, paged_rows_pool,
    fa_indexed_pool, qsa_batch_dense_attend_pool, qsa_batch_sparse_attend_pool,
    and sdpa_sparse_decode_pool decode + prefill) with mutated params and
    64B-shifted moved slabs."""
    script = """
import numpy as np, mlx.core as mx, mlx_kquant as kq
kq.env_cache(True)
rng = np.random.default_rng(8181)

def r_arr(shape, dt, scale=0.2):
    a = mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(dt)
    mx.eval(a)
    return a

def shift_slab(s):
    pad = mx.zeros((64,), dtype=mx.uint8)
    big = mx.concatenate([pad, s, pad])
    mx.eval(big)
    v = big[64 : 64 + s.nbytes]
    mx.eval(v)
    return v

def make_slab(ep, P, streams):
    off, roffs = 0, []
    for st in streams:
        off = ((off + 63) // 64) * 64
        roffs.append(off)
        off += st.heads * ep * (P // st.tokens_per_row) * st.width * st.dtype.size
    s = mx.zeros((off,), dtype=mx.uint8)
    mx.eval(s)
    return s, roffs

p_sc = mx.array([0], dtype=mx.int32)
mx.eval(p_sc)

# 1. KQuantKVPoolGatherRows
P, ep = 16, 4
st_g = [kq.KVStream(2, 16, 1, mx.float16), kq.KVStream(1, 8, 4, mx.uint32)]
s_g, ro_g = make_slab(ep, P, st_g)
tab_g = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
x_g0 = r_arr((1, 2, 64, 16), mx.float16, 1.0)
x_g1 = mx.array(rng.integers(0, 1000, size=(1, 1, 16, 8), dtype=np.uint32))
mx.eval(tab_g, x_g1)
ref_sc_g = kq.KVPoolRef([s_g], [ep], ro_g, tab_g, P, st_g, p_sc, 0)
(s_g,) = kq.kv_pool_scatter(ref_sc_g, [x_g0, x_g1], 0)
mx.eval(s_g)
s_g_m = shift_slab(s_g)
prm_g0 = mx.array([0, 64], dtype=mx.int32)
prm_g1 = mx.array([0, 32], dtype=mx.int32)
idx_g0 = mx.array([0, 3, 7, 15], dtype=mx.int32)
idx_g1 = mx.array([15, 7, -1, 0], dtype=mx.int32)
mx.eval(prm_g0, prm_g1, idx_g0, idx_g1)
def fn_g(s, tab, prm, ind):
    pref = kq.KVPoolRef([s], [ep], ro_g, tab, P, st_g, prm, 0, 1)
    return kq.kv_pool_gather_rows(pref, ind)
ins_g = [s_g, tab_g, prm_g0, idx_g0]
hg = kq.fuse_graph(ins_g, fn_g(*ins_g), direct=True)
assert "KQuantKVPoolGatherRows" in kq.fused_info(hg)[0]
for s_i, p_i, ind_i in [
    (s_g, prm_g0, idx_g0),
    (s_g, prm_g1, idx_g1),
    (s_g_m, prm_g1, idx_g0),
    (s_g_m, prm_g0, idx_g1),
    (s_g, prm_g1, idx_g0),
]:
    got = kq.fused_call(hg, [s_i, tab_g, p_i, ind_i])
    ref = fn_g(s_i, tab_g, p_i, ind_i)
    mx.eval(*got, *ref)
    for a, b in zip(got, ref):
        assert mx.array_equal(a, b).item()
ig = kq.fused_direct_info(hg)
assert ig["state"] == "replay" and ig["plain_runs"] == 0 and ig["replays"] >= 3, ig
kq.fuse_release(hg)

# 2. KQuantSDPAPagedRowsPool
P2, ep2, D2 = 32, 3, 256
st_pr = [kq.KVStream(2, D2, 1, mx.float16), kq.KVStream(2, D2, 1, mx.float16)]
s_pr, ro_pr = make_slab(ep2, P2, st_pr)
tab_pr = mx.array([[0, 1, 2]], dtype=mx.int32)
k_pr = r_arr((1, 2, 96, D2), mx.float16)
v_pr = r_arr((1, 2, 96, D2), mx.float16)
q_pr = r_arr((1, 4, 2, D2), mx.float16)
pg_pr = mx.array(rng.integers(0, 8, size=(1, 2, 4), dtype=np.int32))
mx.eval(tab_pr, pg_pr)
ref_sc_pr = kq.KVPoolRef([s_pr], [ep2], ro_pr, tab_pr, P2, st_pr, p_sc, 0)
(s_pr,) = kq.kv_pool_scatter(ref_sc_pr, [k_pr, v_pr], 0)
mx.eval(s_pr)
s_pr_m = shift_slab(s_pr)
pa, pmv = kq.arena_alloc([2], 4)
pi32 = pa.view(mx.int32)
pnp = np.frombuffer(pmv, dtype=np.int32)
pnp[:] = [0, 40]
mx.eval(pi32)
def fn_pr(s, tab, prm, qi, pgi):
    pref = kq.KVPoolRef([s], [ep2], ro_pr, tab, P2, st_pr, prm, 0, 1)
    return [
        kq.sdpa_paged_rows_pool(qi, pref, D2**-0.5, pgi, page_rows=4, max_kv_len=96)
    ]
ins_pr = [s_pr, tab_pr, pi32, q_pr, pg_pr]
hpr = kq.fuse_graph(ins_pr, fn_pr(*ins_pr), direct=True)
assert "KQuantSDPAPagedRowsPool" in kq.fused_info(hpr)[0]
for s_i, ln in [(s_pr, 40), (s_pr, 64), (s_pr_m, 72), (s_pr_m, 48), (s_pr, 56)]:
    pnp[:] = [0, ln]
    (y,) = kq.fused_call(hpr, [s_i, tab_pr, pi32, q_pr, pg_pr])
    pc = mx.array([0, ln], dtype=mx.int32)
    mx.eval(y, pc)
    (e,) = fn_pr(s_i, tab_pr, pc, q_pr, pg_pr)
    mx.eval(e)
    assert mx.array_equal(y, e).item()
ipr = kq.fused_direct_info(hpr)
assert ipr["state"] == "replay" and ipr["plain_runs"] == 0 and ipr["replays"] >= 3, ipr
kq.fuse_release(hpr)

# 3. KQuantSDPAFAIndexedPool + 6. KQSdpaSparseDecodePool (decode + prefill)
P5, ep5, D5 = 32, 2, 512
st_5 = [kq.KVStream(1, D5, 1, mx.float16)]
s_5, ro_5 = make_slab(ep5, P5, st_5)
tab_5 = mx.array([[0, 1]], dtype=mx.int32)
kv_5 = r_arr((1, 1, 64, D5), mx.float16)
q_idx = r_arr((1, 32, 2, D5), mx.float16)
ix_idx = mx.array(rng.integers(0, 60, size=(2, 16), dtype=np.int32))
q_sp = r_arr((1, 8, 2, D5), mx.float16)
win_sp = r_arr((1, 1, 4, D5), mx.float16)
ix_sp = mx.array(rng.integers(0, 60, size=(1, 2, 8), dtype=np.int32))
mx.eval(tab_5, ix_idx, ix_sp)
ref_sc_5 = kq.KVPoolRef([s_5], [ep5], ro_5, tab_5, P5, st_5, p_sc, 0)
(s_5,) = kq.kv_pool_scatter(ref_sc_5, [kv_5], 0)
mx.eval(s_5)
s_5_m = shift_slab(s_5)

def fn_idx(s, tab, prm, qi, ixi):
    pref = kq.KVPoolRef([s], [ep5], ro_5, tab, P5, st_5, prm, 0, 1)
    return [kq.sdpa_fa_indexed_pool(qi, pref, ixi, D5**-0.5, max_kv_len=64)]
pnp[:] = [0, 40]
ins_idx = [s_5, tab_5, pi32, q_idx, ix_idx]
hidx = kq.fuse_graph(ins_idx, fn_idx(*ins_idx), direct=True)
assert "KQuantSDPAFAIndexedPool" in kq.fused_info(hidx)[0]
for s_i, ln in [(s_5, 40), (s_5, 52), (s_5_m, 64), (s_5_m, 48), (s_5, 60)]:
    pnp[:] = [0, ln]
    (y,) = kq.fused_call(hidx, [s_i, tab_5, pi32, q_idx, ix_idx])
    pc = mx.array([0, ln], dtype=mx.int32)
    mx.eval(y, pc)
    (e,) = fn_idx(s_i, tab_5, pc, q_idx, ix_idx)
    mx.eval(e)
    assert mx.array_equal(y, e).item()
iidx = kq.fused_direct_info(hidx)
assert iidx["state"] == "replay" and iidx["plain_runs"] == 0, iidx
assert iidx["replays"] >= 3, iidx
kq.fuse_release(hidx)

def fn_spd(s, tab, prm, qi, wi, ixi):
    pref = kq.KVPoolRef([s], [ep5], ro_5, tab, P5, st_5, prm, 0, 1)
    return [kq.sdpa_sparse_decode_pool(qi, wi, pref, ixi, D5**-0.5, max_pool_rows=64)]
def fn_spp(s, tab, prm, qi, wi, ixi):
    pref = kq.KVPoolRef([s], [ep5], ro_5, tab, P5, st_5, prm, 0, 1)
    return [
        kq.sdpa_sparse_prefill_pool(
            qi, wi, pref, ixi, D5**-0.5, band=4, max_pool_rows=64
        )
    ]
pnp[:] = [0, 32]
ins_sp = [s_5, tab_5, pi32, q_sp, win_sp, ix_sp]
hspd = kq.fuse_graph(ins_sp, fn_spd(*ins_sp), direct=True)
hspp = kq.fuse_graph(ins_sp, fn_spp(*ins_sp), direct=True)
assert "KQSdpaSparseDecodePool" in kq.fused_info(hspd)[0]
assert "KQSdpaSparseDecodePool" in kq.fused_info(hspp)[0]
for s_i, ln in [(s_5, 32), (s_5, 48), (s_5_m, 64), (s_5_m, 40), (s_5, 56)]:
    pnp[:] = [0, ln]
    (yd,) = kq.fused_call(hspd, [s_i, tab_5, pi32, q_sp, win_sp, ix_sp])
    (yp,) = kq.fused_call(hspp, [s_i, tab_5, pi32, q_sp, win_sp, ix_sp])
    pc = mx.array([0, ln], dtype=mx.int32)
    mx.eval(yd, yp, pc)
    (ed,) = fn_spd(s_i, tab_5, pc, q_sp, win_sp, ix_sp)
    (ep_out,) = fn_spp(s_i, tab_5, pc, q_sp, win_sp, ix_sp)
    mx.eval(ed, ep_out)
    assert mx.array_equal(yd, ed).item() and mx.array_equal(yp, ep_out).item()
for h in (hspd, hspp):
    ih = kq.fused_direct_info(h)
    assert ih["state"] == "replay" and ih["plain_runs"] == 0 and ih["replays"] >= 3, ih
    kq.fuse_release(h)

# 4 & 5. KQuantQSABatchDenseAttendPool + KQuantQSABatchSparseAttendPool
Pq, epq, Dq = 32, 2, 128
st_q = [kq.KVStream(2, Dq, 1, mx.bfloat16), kq.KVStream(2, Dq, 1, mx.bfloat16)]
s_q, ro_q = make_slab(epq, Pq, st_q)
tab_q = mx.array([[0, 1]], dtype=mx.int32)
k_q = r_arr((1, 2, 64, Dq), mx.bfloat16)
v_q = r_arr((1, 2, 64, Dq), mx.bfloat16)
q_q = r_arr((1, 4, 2, Dq), mx.bfloat16)
pg_q = mx.array(rng.integers(0, 8, size=(1, 2, 4), dtype=np.int32))
mx.eval(tab_q, pg_q)
ref_sc_q = kq.KVPoolRef([s_q], [epq], ro_q, tab_q, Pq, st_q, p_sc, 0)
(s_q,) = kq.kv_pool_scatter(ref_sc_q, [k_q, v_q], 0)
mx.eval(s_q)
s_q_m = shift_slab(s_q)
def fn_qd(s, tab, prm, qi):
    pref = kq.KVPoolRef([s], [epq], ro_q, tab, Pq, st_q, prm, 0, 1)
    return [kq.qsa_batch_dense_attend_pool(qi, pref, Dq**-0.5, max_kv_len=64)]
def fn_qs(s, tab, prm, qi, pgi):
    pref = kq.KVPoolRef([s], [epq], ro_q, tab, Pq, st_q, prm, 0, 1)
    return [
        kq.qsa_batch_sparse_attend_pool(
            qi, pref, pgi, Dq**-0.5, page_rows=4, max_kv_len=64
        )
    ]
pnp[:] = [0, 24]
ins_qd = [s_q, tab_q, pi32, q_q]
ins_qs = [s_q, tab_q, pi32, q_q, pg_q]
hqd = kq.fuse_graph(ins_qd, fn_qd(*ins_qd), direct=True)
hqs = kq.fuse_graph(ins_qs, fn_qs(*ins_qs), direct=True)
assert "KQuantQSABatchDenseAttendPool" in kq.fused_info(hqd)[0]
assert "KQuantQSABatchSparseAttendPool" in kq.fused_info(hqs)[0]
for s_i, ln in [(s_q, 24), (s_q, 40), (s_q_m, 56), (s_q_m, 32), (s_q, 48)]:
    pnp[:] = [0, ln]
    (yd,) = kq.fused_call(hqd, [s_i, tab_q, pi32, q_q])
    (ys,) = kq.fused_call(hqs, [s_i, tab_q, pi32, q_q, pg_q])
    pc = mx.array([0, ln], dtype=mx.int32)
    mx.eval(yd, ys, pc)
    (ed,) = fn_qd(s_i, tab_q, pc, q_q)
    (es,) = fn_qs(s_i, tab_q, pc, q_q, pg_q)
    mx.eval(ed, es)
    assert mx.array_equal(yd, ed).item() and mx.array_equal(ys, es).item()
for h in (hqd, hqs):
    ih = kq.fused_direct_info(h)
    assert ih["state"] == "replay" and ih["plain_runs"] == 0 and ih["replays"] >= 3, ih
    kq.fuse_release(h)
print("DIRECT_CHECK_6_OK")
"""
    env = dict(os.environ)
    env["KQ_FUSED_DIRECT_CHECK"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "DIRECT_CHECK_6_OK" in proc.stdout
