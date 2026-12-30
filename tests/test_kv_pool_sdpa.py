"""Tests for M3 paged KV pool ops: kv_pool_append, sdpa_decode_gqa_pool,
and sdpa_fa_verify_pool (GPU + CPU paths, extent classes 1/4/16, bounds-checked
table reads, direct replay, cache_limit(0), and host input guards).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import kvarn_ref as kref
import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

_HAS_METAL = mx.metal.is_available() and not os.environ.get("KQUANT_FORCE_CPU")
_REQUIRES_METAL = pytest.mark.skipif(
    not _HAS_METAL,
    reason="Metal GPU path disabled (KQUANT_FORCE_CPU or no Metal device).",
)


def _page_id(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _make_dense_pool(
    *,
    extent_pages: list[int],
    pool_page_rows: int,
    n_kv_heads: int,
    head_dim: int,
    dtype: mx.Dtype,
    table_rows: int,
    table_cols: int,
    region_pad: int = 0,
):
    """Allocate a multi-extent 2-stream (K, V) dense pool."""
    item = dtype.size
    streams = [
        kq.KVStream(n_kv_heads, head_dim, 1, dtype),
        kq.KVStream(n_kv_heads, head_dim, 1, dtype),
    ]
    slabs: list[mx.array] = []
    region_offsets: list[int] = []
    for ep in extent_pages:
        rbytes = n_kv_heads * ep * pool_page_rows * head_dim * item
        k_off = region_pad
        v_off = k_off + rbytes + region_pad
        total = v_off + rbytes + region_pad
        slabs.append(mx.zeros((total,), dtype=mx.uint8))
        region_offsets.extend([k_off, v_off])
    table = mx.full((table_rows, table_cols), -1, dtype=mx.int32)
    mx.eval(*slabs, table)
    return slabs, region_offsets, streams, table


def _assign_scattered_pages(
    rng: np.random.Generator,
    extent_pages: list[int],
    table_rows: int,
    table_cols: int,
    row_pages_needed: list[int],
    *,
    sentinel_after_end: int = -1,
):
    """Assign random distinct physical pages across all extents for each row."""
    all_pids = [_page_id(e, s) for e, ep in enumerate(extent_pages) for s in range(ep)]
    rng.shuffle(all_pids)
    table_np = np.full((table_rows, table_cols), -1, dtype=np.int32)
    cursor = 0
    for r, n_p in enumerate(row_pages_needed):
        assert cursor + n_p <= len(all_pids)
        for p in range(n_p):
            table_np[r, p] = all_pids[cursor]
            cursor += 1
        if n_p < table_cols:
            table_np[r, n_p] = sentinel_after_end
    table = mx.array(table_np, dtype=mx.int32)
    mx.eval(table)
    return table


def _scatter_batched_kv(
    slabs: list[mx.array],
    extent_pages: list[int],
    region_offsets: list[int],
    streams: list[kq.KVStream],
    table: mx.array,
    pool_page_rows: int,
    k_list: list[mx.array],
    v_list: list[mx.array],
    trows: list[int],
):
    """Populate per-row K/V tensors into the pool via kv_pool_scatter."""
    cur_slabs = slabs
    for k_row, v_row, trow in zip(k_list, v_list, trows, strict=True):
        if k_row.shape[2] == 0:
            continue
        params = mx.array([trow], dtype=mx.int32)
        mx.eval(params)
        ref = kq.KVPoolRef(
            cur_slabs,
            extent_pages,
            region_offsets,
            table,
            pool_page_rows,
            streams,
            params,
            0,
            -1,
        )
        cur_slabs = kq.kv_pool_scatter(ref, [k_row, v_row], 0)
    mx.eval(*cur_slabs)
    return cur_slabs


def _ref_sdpa_np(
    q_np: np.ndarray,
    k_np: np.ndarray,
    v_np: np.ndarray,
    scale: float,
    *,
    sinks_np: np.ndarray | None = None,
    starts: list[int] | None = None,
    ends: list[int] | None = None,
    pages_np: np.ndarray | None = None,
    tile_c: int = 32,
):
    """Exact float32 numpy reference for sdpa_decode_gqa_pool."""
    B, n_q_heads, qL, D = q_np.shape
    n_kv_heads = k_np.shape[1]
    gqa = n_q_heads // n_kv_heads
    out = np.zeros((B, n_q_heads, qL, D), dtype=np.float32)
    lse = np.full((B, n_q_heads, qL), -np.inf, dtype=np.float32)
    for b in range(B):
        end = ends[b] if ends is not None else k_np.shape[2]
        start = max(0, starts[b]) if starts is not None else 0
        for qh in range(n_q_heads):
            kvh = qh // gqa
            for qi in range(qL):
                lim = end - qL + qi
                if pages_np is not None:
                    ks = []
                    for pt in pages_np[b, kvh]:
                        kt = int(pt) * tile_c
                        if kt < 0 or kt >= end:
                            continue
                        for r in range(tile_c):
                            kg = kt + r
                            if start <= kg < end and kg <= lim:
                                ks.append(kg)
                else:
                    hi = min(lim, end - 1)
                    ks = list(range(start, hi + 1)) if hi >= start else []
                q_vec = q_np[b, qh, qi].astype(np.float32)
                scores = []
                vals = []
                for kg in ks:
                    scores.append(
                        float(np.dot(q_vec, k_np[b, kvh, kg].astype(np.float32)))
                        * scale
                    )
                    vals.append(v_np[b, kvh, kg].astype(np.float32))
                m = -np.inf
                if scores:
                    m = max(scores)
                if sinks_np is not None:
                    m = max(m, float(sinks_np[qh]))
                if not np.isfinite(m):
                    out[b, qh, qi] = 0.0
                    lse[b, qh, qi] = -np.inf
                    continue
                ws = [math.exp(s - m) for s in scores]
                denom = sum(ws)
                if sinks_np is not None:
                    denom += math.exp(float(sinks_np[qh]) - m)
                acc = np.zeros((D,), dtype=np.float32)
                for w, vv in zip(ws, vals, strict=True):
                    acc += w * vv
                out[b, qh, qi] = acc / denom if denom > 0 else 0.0
                lse[b, qh, qi] = math.log(denom) + m if denom > 0 else -np.inf
    return out, lse


def _ref_fa_verify_np(
    q_np: np.ndarray,
    k_np: np.ndarray,
    v_np: np.ndarray,
    scale: float,
    q_len: int,
    *,
    starts: list[int] | None = None,
    ends: list[int] | None = None,
    window: int = 0,
):
    """Exact float32 numpy reference for sdpa_fa_verify_pool."""
    B, n_q_groups, n_rows, D = q_np.shape
    n_kv_heads = k_np.shape[1]
    q_chunks = n_q_groups // n_kv_heads
    out = np.zeros((B, n_q_groups, n_rows, D), dtype=np.float32)
    lse = np.full((B, n_q_groups, n_rows), -np.inf, dtype=np.float32)
    for b in range(B):
        end = ends[b] if ends is not None else k_np.shape[2]
        start = max(0, starts[b]) if starts is not None else 0
        for qg in range(n_q_groups):
            kvh = qg // q_chunks
            for r in range(n_rows):
                lim = end - q_len + (r % q_len)
                lo = max(start, lim - window + 1) if window > 0 else start
                hi = min(lim, end - 1)
                if hi < lo:
                    out[b, qg, r] = 0.0
                    lse[b, qg, r] = -np.inf
                    continue
                q_vec = q_np[b, qg, r].astype(np.float32)
                k_sl = k_np[b, kvh, lo : hi + 1].astype(np.float32)
                v_sl = v_np[b, kvh, lo : hi + 1].astype(np.float32)
                scores = (k_sl @ q_vec) * scale
                m = float(np.max(scores))
                w = np.exp(scores - m)
                denom = float(np.sum(w))
                out[b, qg, r] = (w[:, None] * v_sl).sum(axis=0) / denom
                lse[b, qg, r] = math.log(denom) + m
    return out, lse


# ============================================================================
# kv_pool_append tests (GPU and CPU via default device)
# ============================================================================


@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize(
    "dtype", [mx.float16, mx.bfloat16, mx.float32, mx.uint8, mx.uint32]
)
def test_kv_pool_append_batched_multistream(n_extents, dtype):
    rng = np.random.default_rng(100 + n_extents * 7)
    P = 32
    B = 3
    heads = 2
    width = 16
    extent_pages = [2 + (e % 2) for e in range(n_extents)]
    min_total_pages = 5 * 3
    if sum(extent_pages) < min_total_pages:
        need = (min_total_pages + n_extents - 1) // n_extents
        extent_pages = [max(need, ep) for ep in extent_pages]
    # Two streams: main stream (tpr=1) + pooled stream (tpr=4, uint8)
    streams = [
        kq.KVStream(heads, width, 1, dtype),
        kq.KVStream(heads, 8, 4, mx.uint8),
    ]
    slabs = []
    region_offsets = []
    for ep in extent_pages:
        r0 = heads * ep * P * width * dtype.size
        r1 = heads * ep * (P // 4) * 8 * 1
        off0 = 16
        off1 = off0 + r0 + 16
        slabs.append(mx.zeros((off1 + r1 + 16,), dtype=mx.uint8))
        region_offsets.extend([off0, off1])
    table = _assign_scattered_pages(rng, extent_pages, 5, 4, [3, 3, 3, 3, 3])
    trows = [4, 1, 3]
    start_lens = [0, 28, 60]  # crosses page boundaries for rows 1 & 2, divisible by 4
    n_tok = 12
    params = mx.array(trows + start_lens, dtype=mx.int32)
    mx.eval(*slabs, table, params)

    if dtype in (mx.uint8, mx.uint32):
        x0 = mx.array(rng.integers(0, 200, size=(B, heads, n_tok, width)), dtype=dtype)
    else:
        x0 = mx.array(rng.standard_normal((B, heads, n_tok, width)), dtype=dtype)
    x1 = mx.array(rng.integers(0, 250, size=(B, heads, n_tok // 4, 8)), dtype=mx.uint8)
    mx.eval(x0, x1)

    pool = kq.KVPoolRef(
        slabs, extent_pages, region_offsets, table, P, streams, params, 0, B
    )
    out_slabs = kq.kv_pool_append(pool, [x0, x1])
    mx.eval(*out_slabs)

    # Verify every batch row's appended slice matches via kv_pool_gather.
    for b in range(B):
        gp = mx.array([trows[b]], dtype=mx.int32)
        mx.eval(gp)
        gpool = kq.KVPoolRef(
            out_slabs, extent_pages, region_offsets, table, P, streams, gp, 0, -1
        )
        g0, g1 = kq.kv_pool_gather(gpool, start_lens[b], n_tok)
        mx.eval(g0, g1)
        assert mx.array_equal(g0, x0[b : b + 1])
        assert mx.array_equal(g1, x1[b : b + 1])


def test_kv_pool_append_strided_aliasing_and_zero_count():
    rng = np.random.default_rng(202)
    P = 32
    slabs, roffs, streams, table = _make_dense_pool(
        extent_pages=[4],
        pool_page_rows=P,
        n_kv_heads=2,
        head_dim=16,
        dtype=mx.float16,
        table_rows=2,
        table_cols=4,
    )
    table = _assign_scattered_pages(rng, [4], 2, 4, [2, 2])
    params = mx.array([0, 1, 4, 12], dtype=mx.int32)
    mx.eval(params)

    # Non-contiguous x (transposed then sliced)
    raw_k = mx.array(rng.standard_normal((2, 6, 2, 16)), dtype=mx.float16)
    raw_v = mx.array(rng.standard_normal((2, 6, 2, 16)), dtype=mx.float16)
    xk = mx.transpose(raw_k, (0, 2, 1, 3))
    xv = mx.transpose(raw_v, (0, 2, 1, 3))
    mx.eval(xk, xv)
    pool = kq.KVPoolRef(slabs, [4], roffs, table, P, streams, params, 0, 2)
    out_slabs = kq.kv_pool_append(pool, [xk, xv])
    mx.eval(*out_slabs)

    # Slab-aliasing append: view from slab 0 appended into another offset on slab 0
    k_view = kq.kv_pool_view(out_slabs[0], 4, P, streams[0], roffs[0], 0, 4)
    v_view = kq.kv_pool_view(out_slabs[0], 4, P, streams[1], roffs[1], 0, 4)
    k_expected = mx.array(np.array(k_view))
    v_expected = mx.array(np.array(v_view))
    params_alias = mx.array([0, 20], dtype=mx.int32)
    mx.eval(k_view, v_view, k_expected, v_expected, params_alias)
    pool_alias = kq.KVPoolRef(
        out_slabs, [4], roffs, table, P, streams, params_alias, 0, 1
    )
    out_slabs = kq.kv_pool_append(pool_alias, [k_view, v_view])
    mx.eval(*out_slabs)
    gk, gv = kq.kv_pool_gather(pool_alias, 20, 4)
    mx.eval(gk, gv)
    assert mx.array_equal(gk, k_expected)
    assert mx.array_equal(gv, v_expected)

    # Zero-row append is a safe no-op
    z = mx.zeros((2, 2, 0, 16), dtype=mx.float16)
    mx.eval(z)
    out_zero = kq.kv_pool_append(pool, [z, z])
    mx.eval(*out_zero)


def test_kv_pool_append_lazy_inputs_and_cache_limit_zero():
    rng = np.random.default_rng(303)
    P = 32
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=[2, 2],
        pool_page_rows=P,
        n_kv_heads=2,
        head_dim=16,
        dtype=mx.float16,
        table_rows=2,
        table_cols=2,
    )
    base_table = _assign_scattered_pages(rng, [2, 2], 2, 2, [2, 2])
    base_params = mx.array([0, 1, 2, 30], dtype=mx.int32)
    mx.eval(base_table, base_params)

    prev = mx.set_cache_limit(0)
    try:
        for step in range(4):
            lazy_table = base_table + mx.array(0, dtype=mx.int32)
            lazy_params = base_params + mx.array(
                [0, 0, step * 2, step * 2], dtype=mx.int32
            )
            xk = mx.array(rng.standard_normal((2, 2, 2, 16)), dtype=mx.float16)
            xv = mx.array(rng.standard_normal((2, 2, 2, 16)), dtype=mx.float16)
            pool = kq.KVPoolRef(
                slabs, [2, 2], roffs, lazy_table, P, streams, lazy_params, 0, 2
            )
            slabs = kq.kv_pool_append(pool, [xk, xv])
            mx.eval(*slabs)
            # Check written values
            for b in range(2):
                p_check = mx.array([b], dtype=mx.int32)
                gpool = kq.KVPoolRef(
                    slabs, [2, 2], roffs, base_table, P, streams, p_check, 0, -1
                )
                start = (2 if b == 0 else 30) + step * 2
                gk, gv = kq.kv_pool_gather(gpool, start, 2)
                mx.eval(gk, gv)
                assert mx.array_equal(gk, xk[b : b + 1])
                assert mx.array_equal(gv, xv[b : b + 1])
    finally:
        mx.set_cache_limit(prev)


def test_kv_pool_append_guards():
    P = 32
    slabs, roffs, streams, table = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=2,
        head_dim=16,
        dtype=mx.float16,
        table_rows=2,
        table_cols=2,
    )
    table_ok = mx.array([[0, 1], [1, -1]], dtype=mx.int32)
    params_ok = mx.array([0, 1, 0, 0], dtype=mx.int32)
    xk = mx.zeros((2, 2, 4, 16), dtype=mx.float16)
    xv = mx.zeros((2, 2, 4, 16), dtype=mx.float16)
    mx.eval(table_ok, params_ok, xk, xv)

    # len_slot == -1
    with pytest.raises(ValueError, match="len_slot"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, params_ok, 0, -1),
            [xk, xv],
        )

    # xs length mismatch
    with pytest.raises(ValueError, match="xs length"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, params_ok, 0, 2),
            [xk],
        )

    # wrong dtype
    with pytest.raises(ValueError, match="dtype"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, params_ok, 0, 2),
            [xk, xv.astype(mx.bfloat16)],
        )

    # mismatched batch size across streams
    with pytest.raises(ValueError, match="batch size"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, params_ok, 0, 2),
            [xk, xv[:1]],
        )

    # mismatched token count across streams
    with pytest.raises(ValueError, match="same number of tokens"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, params_ok, 0, 2),
            [xk, xv[:, :, :2, :]],
        )

    # params too short for B entries
    p_short = mx.array([0, 1, 0], dtype=mx.int32)
    mx.eval(p_short)
    with pytest.raises(ValueError, match="params must hold B"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_short, 0, 2),
            [xk, xv],
        )

    # out-of-range trow
    p_bad_row = mx.array([0, 5, 0, 0], dtype=mx.int32)
    mx.eval(p_bad_row)
    with pytest.raises(ValueError, match="out of table row bounds"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_bad_row, 0, 2),
            [xk, xv],
        )

    # start + count exceeds capacity
    p_oob_len = mx.array([0, 1, 62, 0], dtype=mx.int32)
    mx.eval(p_oob_len)
    with pytest.raises(ValueError, match="exceeds table capacity"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_oob_len, 0, 2),
            [xk, xv],
        )

    # unmapped target page (-1 at table[1, 1])
    p_unmapped = mx.array([0, 1, 0, 30], dtype=mx.int32)
    mx.eval(p_unmapped)
    with pytest.raises(ValueError, match="must be mapped"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_unmapped, 0, 2),
            [xk, xv],
        )

    # overlapping writes to the same physical page
    # (row 0 page 1 == pid 1, row 1 page 0 == pid 1)
    p_overlap = mx.array([0, 1, 34, 2], dtype=mx.int32)  # both hit pid 1 rows [2, 6)
    mx.eval(p_overlap)
    with pytest.raises(ValueError, match="overlapping rows"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_overlap, 0, 2),
            [xk, xv],
        )

    # negative trow or start_tok is a no-op row (does not raise or write)
    p_neg = mx.array([0, -1, -1, 0], dtype=mx.int32)
    xk_ones = mx.ones((2, 2, 4, 16), dtype=mx.float16)
    xv_ones = mx.ones((2, 2, 4, 16), dtype=mx.float16)
    mx.eval(p_neg, xk_ones, xv_ones)
    out_neg = kq.kv_pool_append(
        kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_neg, 0, 2),
        [xk_ones, xv_ones],
    )
    mx.eval(*out_neg)
    assert mx.all(out_neg[0] == 0).item()

    # start_tok not divisible by tokens_per_row
    st_tpr = [kq.KVStream(2, 16, 4, mx.float16)]
    rbytes_tpr = 2 * 2 * (32 // 4) * 16 * mx.float16.size
    slabs_tpr = [mx.zeros((rbytes_tpr,), dtype=mx.uint8)]
    roffs_tpr = [0]
    tab_tpr = mx.array([[0, 1]], dtype=mx.int32)
    p_misalign = mx.array([0, 2], dtype=mx.int32)  # 2 % 4 != 0
    x_tpr = mx.zeros((1, 2, 1, 16), dtype=mx.float16)
    mx.eval(*slabs_tpr, tab_tpr, p_misalign, x_tpr)
    with pytest.raises(ValueError, match="divisible by stream.tokens_per_row"):
        kq.kv_pool_append(
            kq.KVPoolRef(
                slabs_tpr, [2], roffs_tpr, tab_tpr, 32, st_tpr, p_misalign, 0, 1
            ),
            [x_tpr],
        )

    # bad x ndim / shape
    with pytest.raises(ValueError, match=r"shape \[B, heads, rows, width\]"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, params_ok, 0, 2),
            [mx.zeros((2, 2, 16), dtype=mx.float16), xv],
        )
    with pytest.raises(ValueError, match=r"shape \[B, heads, rows, width\]"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, params_ok, 0, 2),
            [mx.zeros((2, 3, 4, 16), dtype=mx.float16), xv],
        )

    # OOB extent/slot pid in table
    tab_oob = mx.array([[_page_id(4, 0), 1], [1, -1]], dtype=mx.int32)
    mx.eval(tab_oob)
    with pytest.raises(ValueError, match="out of bounds"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, tab_oob, P, streams, params_ok, 0, 2),
            [xk, xv],
        )

    # disjoint rows on the same physical page succeed
    p_disjoint = mx.array([0, 1, 32, 8], dtype=mx.int32)  # pid 1 rows [0, 4) vs [8, 12)
    mx.eval(p_disjoint)
    out = kq.kv_pool_append(
        kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_disjoint, 0, 2),
        [xk, xv],
    )
    mx.eval(*out)


# ============================================================================
# sdpa_decode_gqa_pool tests
# ============================================================================


@_REQUIRES_METAL
@pytest.mark.parametrize("n_extents", [1, 3, 4, 5, 16])
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_sdpa_decode_gqa_pool_bit_exact_gpu(n_extents, head_dim, dtype):
    rng = np.random.default_rng(1000 + n_extents * 31 + head_dim)
    P = 128 if head_dim == 512 else 64
    B = 2
    n_kv_heads = 2
    gqa = 4
    n_q_heads = n_kv_heads * gqa
    qL = 1
    row_lens = [P + 37, 2 * P + 11]
    max_len = max(row_lens)
    table_cols = 4
    extent_pages = [max(2, (16 // n_extents) + 1) for _ in range(n_extents)]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        table_rows=B + 1,
        table_cols=table_cols,
        region_pad=64,
    )
    # Put garbage sentinel right after ceil(row_end / P) to verify
    # bounds-checked table reads.
    row_pages = [(ln + P - 1) // P for ln in row_lens]
    table = _assign_scattered_pages(
        rng,
        extent_pages,
        B + 1,
        table_cols,
        [0] + row_pages,
        sentinel_after_end=0x7FFFFFFF,
    )
    trows = [1, 2]
    k_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25, dtype=dtype
    )
    v_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25, dtype=dtype
    )
    q = mx.array(rng.standard_normal((B, n_q_heads, qL, head_dim)) * 0.25, dtype=dtype)
    sinks = mx.array(rng.standard_normal((n_q_heads,)) * 0.5, dtype=mx.float32)
    starts = mx.array([13, 0], dtype=mx.int32)
    ends = mx.array(row_lens, dtype=mx.int32)
    mx.eval(k_full, v_full, q, sinks, starts, ends)

    slabs = _scatter_batched_kv(
        slabs,
        extent_pages,
        roffs,
        streams,
        table,
        P,
        [k_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        [v_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        trows,
    )
    # Fill [0, starts[0]) in row 0 with 0xFF NaN on the pool to prove skipped
    # prefix rows never contaminate V!
    pid0 = int(table[trows[0], 0].item())
    slabs = kq.kv_pool_fill(
        slabs,
        extent_pages,
        roffs,
        streams,
        mx.array([[pid0, 0, int(starts[0].item())]], dtype=mx.int32),
        P,
    )
    mx.eval(*slabs)

    params = mx.array(trows + row_lens, dtype=mx.int32)
    mx.eval(params)
    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    scale = 1.0 / math.sqrt(head_dim)
    splits = 4

    out_pool, lse_pool = kq.sdpa_decode_gqa_pool(
        q,
        pool,
        scale,
        sinks=sinks,
        splits=splits,
        starts=starts,
        return_lse=True,
    )
    out_ref, lse_ref = kq.sdpa_decode_gqa(
        q,
        k_full,
        v_full,
        scale,
        sinks=sinks,
        splits=splits,
        starts=starts,
        ends=ends,
        return_lse=True,
    )
    mx.eval(out_pool, lse_pool, out_ref, lse_ref)
    if (
        head_dim == 128
        and kq.nax_available()
        and os.environ.get("KQ_DISABLE_NAX") != "1"
    ):
        # At D=128 on NAX GPUs, sdpa_decode_gqa_pool takes the faster NAX
        # kernel (which supports per-row ends) while contiguous sdpa_decode_gqa
        # with ends takes the ALU kernel (1 ULP rounding diff in P @ V).
        # Verify bit-exact parity against NAX sdpa_fa_verify(q_len=1) without
        # sinks, and tight parity against ALU sdpa_decode_gqa with sinks.
        tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
        assert np.allclose(
            np.array(out_pool.astype(mx.float32)),
            np.array(out_ref.astype(mx.float32)),
            atol=tol,
            rtol=tol,
        )
        assert np.allclose(np.array(lse_pool), np.array(lse_ref), atol=tol, rtol=tol)
        # Bit-exact check on row 1 (start=0, aligned) against NAX sdpa_fa_verify
        qf = mx.reshape(q, (B, n_kv_heads, gqa, head_dim))
        onax_p, lnax_p = kq.sdpa_decode_gqa_pool(
            q, pool, scale, splits=splits, starts=starts, return_lse=True
        )
        onax_r, lnax_r = kq.sdpa_fa_verify(
            qf,
            k_full,
            v_full,
            scale,
            1,
            splits=splits,
            starts=starts,
            ends=ends,
            return_lse=True,
        )
        onax_r = mx.reshape(onax_r, q.shape)
        lnax_r = mx.reshape(lnax_r, lse_pool.shape)
        mx.eval(onax_p, lnax_p, onax_r, lnax_r)
        assert mx.array_equal(onax_p[1], onax_r[1])
        assert mx.array_equal(lnax_p[1], lnax_r[1])
    else:
        assert mx.array_equal(out_pool, out_ref)
        assert mx.array_equal(lse_pool, lse_ref)


@_REQUIRES_METAL
@pytest.mark.parametrize("head_dim,qL", [(128, 3), (256, 4), (512, 2)])
def test_sdpa_decode_gqa_pool_verify_width_and_pages_gpu(head_dim, qL):
    rng = np.random.default_rng(1400 + head_dim + qL)
    P = 64
    B = 2
    n_kv_heads = 2
    gqa = 4
    n_q_heads = n_kv_heads * gqa
    row_lens = [P + 21, 2 * P + 9]
    max_len = max(row_lens)
    extent_pages = [3, 3, 3, 3]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=mx.bfloat16,
        table_rows=B,
        table_cols=4,
    )
    table = _assign_scattered_pages(
        rng,
        extent_pages,
        B,
        4,
        [(ln + P - 1) // P for ln in row_lens],
        sentinel_after_end=-1,
    )
    k_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25,
        dtype=mx.bfloat16,
    )
    v_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25,
        dtype=mx.bfloat16,
    )
    q = mx.array(
        rng.standard_normal((B, n_q_heads, qL, head_dim)) * 0.25, dtype=mx.bfloat16
    )
    ends = mx.array(row_lens, dtype=mx.int32)
    params = mx.array([0, 1, 999, 999], dtype=mx.int32)  # ends overrides len_slot
    mx.eval(k_full, v_full, q, ends, params)

    slabs = _scatter_batched_kv(
        slabs,
        extent_pages,
        roffs,
        streams,
        table,
        P,
        [k_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        [v_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        [0, 1],
    )
    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, 2)
    scale = 1.0 / math.sqrt(head_dim)
    out_p = kq.sdpa_decode_gqa_pool(q, pool, scale, splits=4, ends=ends)
    out_r = kq.sdpa_decode_gqa(q, k_full, v_full, scale, splits=4, ends=ends)
    mx.eval(out_p, out_r)
    assert mx.array_equal(out_p, out_r)

    # Also test sparse pages mode (qL = 1) at D = 256 (tile_c = 4 and default 16)
    if head_dim == 256:
        q1 = q[:, :, :1, :]
        for tile_c in (16, 4):
            n_tiles_0 = row_lens[0] // tile_c
            p_np = np.zeros((B, n_kv_heads, 3), dtype=np.int32)
            p_np[0, :, :] = [0, 2, n_tiles_0 - 1]
            p_np[1, :, :] = [1, 3, n_tiles_0]
            pages = mx.array(p_np, dtype=mx.int32)
            # Match equal lengths for contiguous sdpa_decode_gqa_paged reference
            eq_ends = mx.array([row_lens[0], row_lens[0]], dtype=mx.int32)
            p_np[1, :, 2] = n_tiles_0 - 1
            pages = mx.array(p_np, dtype=mx.int32)
            mx.eval(q1, pages, eq_ends)
            out_pg = kq.sdpa_decode_gqa_pool(
                q1, pool, scale, splits=2, tile_c=tile_c, ends=eq_ends, pages=pages
            )
            out_pg_ref = kq.sdpa_decode_gqa_paged(
                q1,
                k_full[:, :, : row_lens[0], :],
                v_full[:, :, : row_lens[0], :],
                scale,
                pages,
                splits=2,
                tile_c=tile_c,
            )
            mx.eval(out_pg, out_pg_ref)
            assert mx.array_equal(out_pg, out_pg_ref)


@_REQUIRES_METAL
@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("n_extents", [1, 4, 16])
def test_sdpa_decode_gqa_pool_nax_path_gpu(head_dim, n_extents):
    """Exercise the NAX pass-1 paths at D=128 and D=512 (above min rows threshold)."""
    if not kq.nax_available():
        pytest.skip("NAX not available on this GPU")
    rng = np.random.default_rng(1700 + head_dim + n_extents)
    P = 128
    B = 1
    n_kv_heads = 4
    gqa = 4
    n_q_heads = n_kv_heads * gqa
    # Above kQGqaNaxMinRows (8192) and kQGqaNax128MinRows (4096)
    kv_len = 2300  # 4 * 2300 = 9200 >= 8192
    n_pages_needed = (kv_len + P - 1) // P  # 18 pages
    per_ext = max(2, (n_pages_needed + n_extents - 1) // n_extents + 1)
    extent_pages = [per_ext for _ in range(n_extents)]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=mx.bfloat16,
        table_rows=1,
        table_cols=n_pages_needed + 2,
        region_pad=64,
    )
    table = _assign_scattered_pages(
        rng,
        extent_pages,
        1,
        n_pages_needed + 2,
        [n_pages_needed],
        sentinel_after_end=0x7FFFFFFF,
    )
    k_full = mx.array(
        rng.standard_normal((B, n_kv_heads, kv_len, head_dim)) * 0.2, dtype=mx.bfloat16
    )
    v_full = mx.array(
        rng.standard_normal((B, n_kv_heads, kv_len, head_dim)) * 0.2, dtype=mx.bfloat16
    )
    q = mx.array(
        rng.standard_normal((B, n_q_heads, 1, head_dim)) * 0.2, dtype=mx.bfloat16
    )
    params = mx.array([0, kv_len], dtype=mx.int32)
    mx.eval(k_full, v_full, q, params)
    slabs = _scatter_batched_kv(
        slabs, extent_pages, roffs, streams, table, P, [k_full], [v_full], [0]
    )
    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, 1)
    scale = 1.0 / math.sqrt(head_dim)
    out_p, lse_p = kq.sdpa_decode_gqa_pool(q, pool, scale, splits=8, return_lse=True)
    out_r, lse_r = kq.sdpa_decode_gqa(
        q, k_full, v_full, scale, splits=8, return_lse=True
    )
    mx.eval(out_p, lse_p, out_r, lse_r)
    assert mx.array_equal(out_p, out_r)
    assert mx.array_equal(lse_p, lse_r)


# ============================================================================
# sdpa_fa_verify_pool tests
# ============================================================================


@_REQUIRES_METAL
@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize(
    "head_dim,q_len,q_chunks",
    [
        (64, 8, 2),
        (128, 16, 2),
        (128, 64, 1),
        (256, 8, 2),
        (512, 8, 1),
    ],
)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_sdpa_fa_verify_pool_batched_bit_exact_gpu(
    n_extents, head_dim, q_len, q_chunks, dtype
):
    rng = np.random.default_rng(2000 + n_extents * 17 + head_dim + q_len)
    P = 64
    B = 3
    n_kv_heads = 2
    n_q_groups = n_kv_heads * q_chunks
    max_rows = 32 if head_dim == 512 else 64
    n_rows = min(max_rows, q_len * 2) if q_len * 2 <= max_rows else q_len
    row_lens = [P + q_len + 5, 2 * P, 2 * P + 19]
    max_len = max(row_lens)
    table_cols = 5
    extent_pages = [max(2, (20 // n_extents) + 1) for _ in range(n_extents)]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        table_rows=B,
        table_cols=table_cols,
        region_pad=64,
    )
    row_pages = [(l + P - 1) // P for l in row_lens]
    table = _assign_scattered_pages(
        rng, extent_pages, B, table_cols, row_pages, sentinel_after_end=0x7FFFFFFF
    )
    k_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25, dtype=dtype
    )
    v_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25, dtype=dtype
    )
    q = mx.array(
        rng.standard_normal((B, n_q_groups, n_rows, head_dim)) * 0.25, dtype=dtype
    )
    starts = mx.array([17, 0, 5], dtype=mx.int32)
    ends = mx.array(row_lens, dtype=mx.int32)
    params = mx.array([0, 1, 2] + row_lens, dtype=mx.int32)
    mx.eval(k_full, v_full, q, starts, ends, params)

    slabs = _scatter_batched_kv(
        slabs,
        extent_pages,
        roffs,
        streams,
        table,
        P,
        [k_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        [v_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        [0, 1, 2],
    )
    # Audit NaN-fill [0, starts[0]) in row 0 to prove unaligned starts never read
    # below starts[b].
    pid0 = int(table[0, 0].item())
    slabs = kq.kv_pool_fill(
        slabs,
        extent_pages,
        roffs,
        streams,
        mx.array([[pid0, 0, int(starts[0].item())]], dtype=mx.int32),
        P,
    )
    mx.eval(*slabs)

    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    scale = 1.0 / math.sqrt(head_dim)
    splits = 4

    if head_dim != 512:
        # Compare bit-for-bit against contiguous sdpa_fa_verify (including window)
        for window in (0, 53):
            out_p, lse_p = kq.sdpa_fa_verify_pool(
                q,
                pool,
                scale,
                q_len,
                splits=splits,
                starts=starts,
                window=window,
                return_lse=True,
            )
            out_r, lse_r = kq.sdpa_fa_verify(
                q,
                k_full,
                v_full,
                scale,
                q_len,
                splits=splits,
                starts=starts,
                ends=ends,
                window=window,
                return_lse=True,
            )
            mx.eval(out_p, lse_p, out_r, lse_r)
            # When starts/window is unaligned across a page boundary, tile splits
            # shorten at the page boundary (different FP accumulation grouping),
            # so aligned cases are bit-equal and unaligned window/starts are tight.
            if window == 0:
                # Row 1 has start=0 (aligned), rows 0 & 2 have unaligned starts
                assert mx.array_equal(out_p[1], out_r[1])
                assert mx.array_equal(lse_p[1], lse_r[1])
            tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
            assert np.allclose(
                np.array(out_p.astype(mx.float32)),
                np.array(out_r.astype(mx.float32)),
                atol=tol,
                rtol=tol,
            )
            assert np.allclose(np.array(lse_p), np.array(lse_r), atol=tol, rtol=tol)
    else:
        # D=512 supports starts/ends/window in pool mode; check against numpy
        # ref and bit-equal vs contiguous sdpa_fa_verify at B=1.
        out_p, lse_p = kq.sdpa_fa_verify_pool(
            q,
            pool,
            scale,
            q_len,
            splits=splits,
            starts=starts,
            window=53,
            return_lse=True,
        )
        mx.eval(out_p, lse_p)
        ref_o, ref_l = _ref_fa_verify_np(
            np.array(q.astype(mx.float32)),
            np.array(k_full.astype(mx.float32)),
            np.array(v_full.astype(mx.float32)),
            scale,
            q_len,
            starts=[17, 0, 5],
            ends=row_lens,
            window=53,
        )
        tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
        assert np.allclose(
            np.array(out_p.astype(mx.float32)), ref_o, atol=tol, rtol=tol
        )
        assert np.allclose(np.array(lse_p), ref_l, atol=tol, rtol=tol)

        # Bit-exact check vs contiguous sdpa_fa_verify on uniform length row 1
        p1 = mx.array([1, row_lens[1]], dtype=mx.int32)
        mx.eval(p1)
        pool1 = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, p1, 0, 1)
        o1_p, l1_p = kq.sdpa_fa_verify_pool(
            q[1:2], pool1, scale, q_len, splits=splits, return_lse=True
        )
        o1_r, l1_r = kq.sdpa_fa_verify(
            q[1:2],
            k_full[1:2, :, : row_lens[1], :],
            v_full[1:2, :, : row_lens[1], :],
            scale,
            q_len,
            splits=splits,
            return_lse=True,
        )
        mx.eval(o1_p, l1_p, o1_r, l1_r)
        assert mx.array_equal(o1_p, o1_r)
        assert mx.array_equal(l1_p, l1_r)


@_REQUIRES_METAL
def test_sdpa_fa_verify_pool_alu_subprocess():
    """Verify ALU pool paths at D=128/256 with KQ_FA_VERIFY_NAX=0 and KQ_GQA_NAX=0."""
    code = """
import math, numpy as np, mlx.core as mx, mlx_kquant as kq
rng = np.random.default_rng(77)
for D in (128, 256):
    P, B, Hkv, qc, ql = 64, 2, 2, 2, 4
    lens = [P + 13, 2 * P + 7]
    M = max(lens)
    rbytes = Hkv * 4 * P * D * 2
    s0 = mx.zeros((2 * rbytes,), dtype=mx.uint8)
    s1 = mx.zeros((2 * rbytes,), dtype=mx.uint8)
    streams = [
        kq.KVStream(Hkv, D, 1, mx.bfloat16),
        kq.KVStream(Hkv, D, 1, mx.bfloat16),
    ]
    roffs = [0, rbytes, 0, rbytes]
    table = mx.array(
        [[0, (1 << 20) | 1, -1, -1], [(1 << 20) | 0, 2, 3, -1]], dtype=mx.int32
    )
    kf = mx.array(rng.standard_normal((B, Hkv, M, D)) * 0.2, dtype=mx.bfloat16)
    vf = mx.array(rng.standard_normal((B, Hkv, M, D)) * 0.2, dtype=mx.bfloat16)
    q = mx.array(
        rng.standard_normal((B, Hkv * qc, ql * 2, D)) * 0.2, dtype=mx.bfloat16
    )
    slabs = [s0, s1]
    for b in range(B):
        pr = mx.array([b], dtype=mx.int32)
        slabs = kq.kv_pool_scatter(
            kq.KVPoolRef(slabs, [4, 4], roffs, table, P, streams, pr, 0, -1),
            [kf[b : b + 1, :, : lens[b], :], vf[b : b + 1, :, : lens[b], :]],
            0,
        )
    params = mx.array([0, 1] + lens, dtype=mx.int32)
    ends = mx.array(lens, dtype=mx.int32)
    starts = mx.array([13, 0], dtype=mx.int32)
    sinks = mx.array(rng.standard_normal((Hkv * 4,)) * 0.3, dtype=mx.float32)
    qg = mx.array(
        rng.standard_normal((B, Hkv * 4, 1, D)) * 0.2, dtype=mx.bfloat16
    )
    mx.eval(*slabs, params, ends, starts, sinks, q, qg, kf, vf)
    pool = kq.KVPoolRef(slabs, [4, 4], roffs, table, P, streams, params, 0, B)
    sc = 1.0 / math.sqrt(D)
    op, lp = kq.sdpa_fa_verify_pool(q, pool, sc, ql, splits=4, return_lse=True)
    or_, lr = kq.sdpa_fa_verify(
        q, kf, vf, sc, ql, splits=4, ends=ends, return_lse=True
    )
    og_p, lg_p = kq.sdpa_decode_gqa_pool(
        qg, pool, sc, sinks=sinks, splits=4, starts=starts, return_lse=True
    )
    og_r, lg_r = kq.sdpa_decode_gqa(
        qg, kf, vf, sc, sinks=sinks, splits=4, starts=starts, ends=ends, return_lse=True
    )
    mx.eval(op, lp, or_, lr, og_p, lg_p, og_r, lg_r)
    assert mx.array_equal(op, or_), f"ALU verify mismatch at D={D}"
    assert mx.array_equal(lp, lr), f"ALU verify LSE mismatch at D={D}"
    assert mx.array_equal(og_p, og_r), f"ALU gqa mismatch at D={D}"
    assert mx.array_equal(lg_p, lg_r), f"ALU gqa LSE mismatch at D={D}"
print("OK")
"""
    env = dict(os.environ, KQ_FA_VERIFY_NAX="0", KQ_GQA_NAX="0")
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "OK" in res.stdout


# ============================================================================
# CPU + default-device parity, empty rows, and unmapped-page NaN tests
# ============================================================================


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_sdpa_pool_cpu_and_default_device_parity(head_dim, dtype):
    """Runs on default device (GPU on Mac, CPU on Linux/KQUANT_FORCE_CPU=1)
    and also explicitly tests stream=mx.cpu."""
    rng = np.random.default_rng(3000 + head_dim)
    P = 32
    B = 3
    n_kv_heads = 2
    gqa = 2
    n_q_heads = n_kv_heads * gqa
    row_lens = [0, P + 7, 2 * P]
    max_len = max(row_lens)
    extent_pages = [2, 3]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        table_rows=B,
        table_cols=4,
    )
    table = _assign_scattered_pages(
        rng,
        extent_pages,
        B,
        4,
        [(l + P - 1) // P for l in row_lens],
        sentinel_after_end=0x7FFFFFFF,
    )
    k_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25, dtype=dtype
    )
    v_full = mx.array(
        rng.standard_normal((B, n_kv_heads, max_len, head_dim)) * 0.25, dtype=dtype
    )
    q_gqa = mx.array(
        rng.standard_normal((B, n_q_heads, 2, head_dim)) * 0.25, dtype=dtype
    )
    q_ver = mx.array(
        rng.standard_normal((B, n_kv_heads * 2, 4, head_dim)) * 0.25, dtype=dtype
    )
    sinks = mx.array(rng.standard_normal((n_q_heads,)) * 0.3, dtype=mx.float32)
    starts = mx.array([0, 9, 3], dtype=mx.int32)
    params = mx.array([0, 1, 2] + row_lens, dtype=mx.int32)
    mx.eval(k_full, v_full, q_gqa, q_ver, sinks, starts, params)

    slabs = _scatter_batched_kv(
        slabs,
        extent_pages,
        roffs,
        streams,
        table,
        P,
        [k_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        [v_full[b : b + 1, :, : row_lens[b], :] for b in range(B)],
        [0, 1, 2],
    )
    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    scale = 1.0 / math.sqrt(head_dim)
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3

    ref_gqa_o, ref_gqa_l = _ref_sdpa_np(
        np.array(q_gqa.astype(mx.float32)),
        np.array(k_full.astype(mx.float32)),
        np.array(v_full.astype(mx.float32)),
        scale,
        sinks_np=np.array(sinks),
        starts=[0, 9, 3],
        ends=row_lens,
    )
    ref_ver_o, ref_ver_l = _ref_fa_verify_np(
        np.array(q_ver.astype(mx.float32)),
        np.array(k_full.astype(mx.float32)),
        np.array(v_full.astype(mx.float32)),
        scale,
        2,
        starts=[0, 9, 3],
        ends=row_lens,
        window=25,
    )

    for stream_arg in (None, mx.cpu):
        og, lg = kq.sdpa_decode_gqa_pool(
            q_gqa,
            pool,
            scale,
            sinks=sinks,
            splits=2,
            starts=starts,
            return_lse=True,
            stream=stream_arg,
        )
        ov, lv = kq.sdpa_fa_verify_pool(
            q_ver,
            pool,
            scale,
            2,
            splits=2,
            starts=starts,
            window=25,
            return_lse=True,
            stream=stream_arg,
        )
        mx.eval(og, lg, ov, lv)
        assert np.allclose(
            np.array(og.astype(mx.float32)), ref_gqa_o, atol=tol, rtol=tol
        )
        assert np.allclose(np.array(lg), ref_gqa_l, atol=tol, rtol=tol)
        assert np.allclose(
            np.array(ov.astype(mx.float32)), ref_ver_o, atol=tol, rtol=tol
        )
        # Empty row (b=0) produces -inf LSE in both ref and op
        assert np.all(np.isneginf(np.array(lv[0])))
        assert np.allclose(np.array(lv[1:]), ref_ver_l[1:], atol=tol, rtol=tol)


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_sdpa_pool_lazy_unmapped_page_returns_nan(head_dim):
    """When table is lazy (not host-validated), an unmapped page inside
    [r_start, row_end) produces NaN in both out and LSE across all-unmapped,
    mixed-split, sinks, ALU, and NAX paths, while query rows that only attend
    mapped pages stay finite and exact."""
    rng = np.random.default_rng(7000 + head_dim)
    P = 32
    n_kv_heads = 1
    gqa = 2
    scale = 1.0 / math.sqrt(head_dim)
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=mx.float16,
        table_rows=1,
        table_cols=2,
    )
    # Fill page 0 with valid finite K/V.
    k0 = mx.array(
        rng.standard_normal((1, n_kv_heads, P, head_dim)) * 0.2, dtype=mx.float16
    )
    v0 = mx.array(
        rng.standard_normal((1, n_kv_heads, P, head_dim)) * 0.2, dtype=mx.float16
    )
    t_fill = mx.array([[0, 1]], dtype=mx.int32)
    p_fill = mx.array([0], dtype=mx.int32)
    mx.eval(k0, v0, t_fill, p_fill)
    slabs = kq.kv_pool_scatter(
        kq.KVPoolRef(slabs, [2], roffs, t_fill, P, streams, p_fill, 0, -1),
        [k0, v0],
        0,
    )
    mx.eval(*slabs)

    mixed_table = mx.array([[0, -1]], dtype=mx.int32)
    all_bad_table = mx.array([[-1, -1]], dtype=mx.int32)
    params_48 = mx.array([0, 48], dtype=mx.int32)
    params_24 = mx.array([0, 24], dtype=mx.int32)
    q_gqa = mx.array(
        rng.standard_normal((1, n_kv_heads * gqa, 1, head_dim)) * 0.2,
        dtype=mx.float16,
    )
    q_ver = mx.array(
        rng.standard_normal((1, n_kv_heads, gqa, head_dim)) * 0.2,
        dtype=mx.float16,
    )
    sinks = mx.array([0.5, -0.5], dtype=mx.float32)
    mx.eval(mixed_table, all_bad_table, params_48, params_24, q_gqa, q_ver, sinks)

    # Eager table raises on host
    with pytest.raises(ValueError, match="must be mapped"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, mixed_table, P, streams, params_48, 0, 1),
            scale,
        )
    with pytest.raises(ValueError, match="must be mapped"):
        kq.sdpa_fa_verify_pool(
            q_ver,
            kq.KVPoolRef(slabs, [2], roffs, mixed_table, P, streams, params_48, 0, 1),
            scale,
            1,
        )

    # 1) Mixed-split [[0, -1]] at row_end=48 -> both out and LSE must be all NaN
    lazy_mixed = mixed_table + mx.array(0, dtype=mx.int32)
    pool_mixed = kq.KVPoolRef(
        slabs, [2], roffs, lazy_mixed, P, streams, params_48, 0, 1
    )
    og, lg = kq.sdpa_decode_gqa_pool(
        q_gqa, pool_mixed, scale, splits=2, sinks=sinks, return_lse=True, max_kv_len=64
    )
    ov, lv = kq.sdpa_fa_verify_pool(
        q_ver, pool_mixed, scale, 1, splits=2, return_lse=True, max_kv_len=64
    )
    mx.eval(og, lg, ov, lv)
    assert np.all(np.isnan(np.array(og.astype(mx.float32))))
    assert np.all(np.isnan(np.array(lg)))
    assert np.all(np.isnan(np.array(ov.astype(mx.float32))))
    assert np.all(np.isnan(np.array(lv)))

    # 2) All-unmapped [[-1, -1]] at row_end=24 (both splits=1 and splits=2) -> all NaN
    for sp in (1, 2):
        lazy_all_bad = all_bad_table + mx.array(0, dtype=mx.int32)
        pool_all_bad = kq.KVPoolRef(
            slabs, [2], roffs, lazy_all_bad, P, streams, params_24, 0, 1
        )
        og2, lg2 = kq.sdpa_decode_gqa_pool(
            q_gqa,
            pool_all_bad,
            scale,
            splits=sp,
            sinks=sinks,
            return_lse=True,
            max_kv_len=64,
        )
        ov2, lv2 = kq.sdpa_fa_verify_pool(
            q_ver, pool_all_bad, scale, 1, splits=sp, return_lse=True, max_kv_len=64
        )
        mx.eval(og2, lg2, ov2, lv2)
        assert np.all(np.isnan(np.array(og2.astype(mx.float32))))
        assert np.all(np.isnan(np.array(lg2)))
        assert np.all(np.isnan(np.array(ov2.astype(mx.float32))))
        assert np.all(np.isnan(np.array(lv2)))

    # 3) Per-row isolation: row_end=34, q_len=4, table=[[0, -1]]
    #    Query rows 0, 1 have lim=30, 31 (only page 0) -> finite & match ref;
    #    Query rows 2, 3 have lim=32, 33 (touch unmapped page 1) -> all NaN.
    params_34 = mx.array([0, 34], dtype=mx.int32)
    q_ver4 = mx.array(
        rng.standard_normal((1, n_kv_heads, gqa * 4, head_dim)) * 0.2,
        dtype=mx.float16,
    )
    q_gqa4 = q_ver4.reshape(1, n_kv_heads * gqa, 4, head_dim)
    mx.eval(params_34, q_ver4, q_gqa4)
    pool_iso = kq.KVPoolRef(
        slabs,
        [2],
        roffs,
        mixed_table + mx.array(0, dtype=mx.int32),
        P,
        streams,
        params_34,
        0,
        1,
    )
    ov4, lv4 = kq.sdpa_fa_verify_pool(
        q_ver4, pool_iso, scale, 4, splits=2, return_lse=True, max_kv_len=64
    )
    og4, lg4 = kq.sdpa_decode_gqa_pool(
        q_gqa4, pool_iso, scale, splits=2, return_lse=True, max_kv_len=64
    )
    mx.eval(ov4, lv4, og4, lg4)
    ov4_np = np.array(ov4.astype(mx.float32)).reshape(gqa, 4, head_dim)
    lv4_np = np.array(lv4).reshape(gqa, 4)
    og4_np = np.array(og4.astype(mx.float32)).reshape(gqa, 4, head_dim)
    lg4_np = np.array(lg4).reshape(gqa, 4)
    assert np.all(np.isfinite(ov4_np[:, :2, :]))
    assert np.all(np.isfinite(lv4_np[:, :2]))
    assert np.all(np.isnan(ov4_np[:, 2:, :]))
    assert np.all(np.isnan(lv4_np[:, 2:]))
    assert np.all(np.isfinite(og4_np[:, :2, :]))
    assert np.all(np.isfinite(lg4_np[:, :2]))
    assert np.all(np.isnan(og4_np[:, 2:, :]))
    assert np.all(np.isnan(lg4_np[:, 2:]))
    # Check finite rows 0, 1 match dense causal reference over page 0 (len 32)
    ref_o, ref_l = _ref_sdpa_np(
        np.array(q_gqa4[:, :, :2, :].astype(mx.float32)),
        np.array(k0.astype(mx.float32)),
        np.array(v0.astype(mx.float32)),
        scale,
        ends=[32],
    )
    assert np.allclose(ov4_np[:, :2, :], ref_o[0], atol=2e-3, rtol=2e-3)
    assert np.allclose(lv4_np[:, :2], ref_l[0], atol=2e-3, rtol=2e-3)
    assert np.allclose(og4_np[:, :2, :], ref_o[0], atol=2e-3, rtol=2e-3)
    assert np.allclose(lg4_np[:, :2], ref_l[0], atol=2e-3, rtol=2e-3)


def test_sdpa_pool_evicted_prefix_window_and_lazy_starts():
    """validate_dense_sdpa_pool accepts evicted (-1) prefix pages outside the
    sliding window or when starts is unevaluated, and output matches reference."""
    rng = np.random.default_rng(7500)
    P = 32
    D = 128
    n_kv_heads = 2
    gqa = 2
    q_len = 4
    window = 24
    scale = 1.0 / math.sqrt(D)
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=D,
        dtype=mx.float16,
        table_rows=1,
        table_cols=3,
    )
    # Full logical KV length = 96 (pages 0, 1, 2). With window=24 and q_len=4,
    # k_win_min = 96 - 4 - 24 + 1 = 69, so pages 0 and 1 are evicted (-1) and
    # only page 2 (pid 0) is mapped.
    k_full = rng.standard_normal((1, n_kv_heads, 96, D)).astype(np.float16)
    v_full = rng.standard_normal((1, n_kv_heads, 96, D)).astype(np.float16)
    t_seed = mx.array([[1, 1, 0]], dtype=mx.int32)
    p_seed = mx.array([0], dtype=mx.int32)
    k_p2 = mx.array(k_full[:, :, 64:96, :], dtype=mx.float16)
    v_p2 = mx.array(v_full[:, :, 64:96, :], dtype=mx.float16)
    mx.eval(t_seed, p_seed, k_p2, v_p2)
    slabs = kq.kv_pool_scatter(
        kq.KVPoolRef(slabs, [2], roffs, t_seed, P, streams, p_seed, 0, -1),
        [k_p2, v_p2],
        64,
    )
    mx.eval(*slabs)

    evicted_tab = mx.array([[-1, -1, 0]], dtype=mx.int32)
    params_96 = mx.array([0, 96], dtype=mx.int32)
    q_ver = mx.array(
        rng.standard_normal((1, n_kv_heads, gqa * q_len, D)) * 0.2,
        dtype=mx.float16,
    )
    q_gqa = mx.array(
        rng.standard_normal((1, n_kv_heads * gqa, 1, D)) * 0.2,
        dtype=mx.float16,
    )
    mx.eval(evicted_tab, params_96, q_ver, q_gqa)

    # 1) Eager evicted prefix with window=24 passes host validation and matches ref
    pool_win = kq.KVPoolRef(slabs, [2], roffs, evicted_tab, P, streams, params_96, 0, 1)
    ov = kq.sdpa_fa_verify_pool(q_ver, pool_win, scale, q_len, splits=2, window=window)
    mx.eval(ov)
    ref_v, _ = _ref_fa_verify_np(
        np.array(q_ver.astype(mx.float32)),
        k_full.astype(np.float32),
        v_full.astype(np.float32),
        scale,
        q_len,
        ends=[96],
        window=window,
    )
    assert np.allclose(np.array(ov.astype(mx.float32)), ref_v, atol=2e-3, rtol=2e-3)

    # 2) Lazy starts=64 with eager evicted_tab passes host validation and matches ref
    lazy_starts = mx.array([64], dtype=mx.int32) + mx.array(0, dtype=mx.int32)
    og = kq.sdpa_decode_gqa_pool(
        q_gqa, pool_win, scale, splits=2, starts=lazy_starts, max_kv_len=96
    )
    ov_ls = kq.sdpa_fa_verify_pool(
        q_ver, pool_win, scale, q_len, splits=2, starts=lazy_starts, max_kv_len=96
    )
    mx.eval(og, ov_ls)
    ref_g, _ = _ref_sdpa_np(
        np.array(q_gqa.astype(mx.float32)),
        k_full.astype(np.float32),
        v_full.astype(np.float32),
        scale,
        ends=[96],
        starts=[64],
    )
    ref_vls, _ = _ref_fa_verify_np(
        np.array(q_ver.astype(mx.float32)),
        k_full.astype(np.float32),
        v_full.astype(np.float32),
        scale,
        q_len,
        ends=[96],
        starts=[64],
    )
    assert np.allclose(np.array(og.astype(mx.float32)), ref_g, atol=2e-3, rtol=2e-3)
    assert np.allclose(
        np.array(ov_ls.astype(mx.float32)), ref_vls, atol=2e-3, rtol=2e-3
    )


@_REQUIRES_METAL
@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_sdpa_pool_nax_unaligned_8b_fallback_gpu(head_dim):
    """8-byte aligned (not 16-byte aligned) region_offset exercises the
    nax_aligned == false ALU fallback on NAX-eligible shapes."""
    rng = np.random.default_rng(7800 + head_dim)
    P = 64
    B = 2
    n_kv_heads = 2
    gqa = 2
    scale = 1.0 / math.sqrt(head_dim)
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=[4],
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=mx.float16,
        table_rows=B,
        table_cols=2,
        region_pad=8,  # 8-byte aligned, NOT 16-byte aligned
    )
    assert roffs[0] % 16 == 8
    table = _assign_scattered_pages(rng, [4], B, 2, [2, 2])
    row_lens = [P + 12, P + 25]
    max_len = max(row_lens)
    k_rows = [
        mx.array(
            rng.standard_normal((1, n_kv_heads, ln, head_dim)) * 0.2, dtype=mx.float16
        )
        for ln in row_lens
    ]
    v_rows = [
        mx.array(
            rng.standard_normal((1, n_kv_heads, ln, head_dim)) * 0.2, dtype=mx.float16
        )
        for ln in row_lens
    ]
    mx.eval(*k_rows, *v_rows)
    slabs = _scatter_batched_kv(
        slabs, [4], roffs, streams, table, P, k_rows, v_rows, [0, 1]
    )
    k_np = np.zeros((B, n_kv_heads, max_len, head_dim), dtype=np.float32)
    v_np = np.zeros((B, n_kv_heads, max_len, head_dim), dtype=np.float32)
    for b, ln in enumerate(row_lens):
        k_np[b, :, :ln, :] = np.array(k_rows[b][0].astype(mx.float32))
        v_np[b, :, :ln, :] = np.array(v_rows[b][0].astype(mx.float32))
    params = mx.array([0, 1] + row_lens, dtype=mx.int32)
    q_gqa = mx.array(
        rng.standard_normal((B, n_kv_heads * gqa, 1, head_dim)) * 0.2,
        dtype=mx.float16,
    )
    q_ver = mx.array(
        rng.standard_normal((B, n_kv_heads, gqa * 2, head_dim)) * 0.2,
        dtype=mx.float16,
    )
    mx.eval(params, q_gqa, q_ver)
    pool = kq.KVPoolRef(slabs, [4], roffs, table, P, streams, params, 0, B)
    og = kq.sdpa_decode_gqa_pool(q_gqa, pool, scale, splits=2)
    ov = kq.sdpa_fa_verify_pool(q_ver, pool, scale, 2, splits=2)
    mx.eval(og, ov)
    ref_g, _ = _ref_sdpa_np(
        np.array(q_gqa.astype(mx.float32)), k_np, v_np, scale, ends=row_lens
    )
    ref_v, _ = _ref_fa_verify_np(
        np.array(q_ver.astype(mx.float32)), k_np, v_np, scale, 2, ends=row_lens
    )
    assert np.allclose(np.array(og.astype(mx.float32)), ref_g, atol=2e-3, rtol=2e-3)
    assert np.allclose(np.array(ov.astype(mx.float32)), ref_v, atol=2e-3, rtol=2e-3)


# ============================================================================
# Direct replay + cache_limit(0) tests
# ============================================================================


@_REQUIRES_METAL
def test_sdpa_pool_direct_replay_and_cache_limit_zero():
    """Verify kv_pool_append -> sdpa_decode_gqa_pool and sdpa_fa_verify_pool
    replay directly inside kq.fuse_graph(..., direct=True) as params updates
    in place, and pass repeated calls under mx.set_cache_limit(0)."""
    rng = np.random.default_rng(4242)
    P = 64
    B = 2
    n_kv_heads = 2
    gqa = 4
    D = 128
    extent_pages = [3, 3]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=D,
        dtype=mx.bfloat16,
        table_rows=B,
        table_cols=3,
        region_pad=64,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, 3, [3, 3])
    params_arr, params_mv = kq.arena_alloc([4], 4)
    params_i32 = params_arr.view(mx.int32)
    params_np = np.frombuffer(params_mv, dtype=np.int32)
    params_np[:] = [0, 1, 10, 70]
    mx.eval(*slabs, table, params_i32)

    # Seed initial prefix rows
    for b, ln in enumerate([10, 70]):
        k0 = mx.array(
            rng.standard_normal((1, n_kv_heads, ln, D)) * 0.2, dtype=mx.bfloat16
        )
        v0 = mx.array(
            rng.standard_normal((1, n_kv_heads, ln, D)) * 0.2, dtype=mx.bfloat16
        )
        p0 = mx.array([b], dtype=mx.int32)
        mx.eval(k0, v0, p0)
        slabs = kq.kv_pool_scatter(
            kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, p0, 0, -1),
            [k0, v0],
            0,
        )
    mx.eval(*slabs)

    scale = 1.0 / math.sqrt(D)
    max_kv = 3 * P

    def build_graph(s0, s1, tab, prm, q_dec, q_ver, xk, xv):
        pool0 = kq.KVPoolRef([s0, s1], extent_pages, roffs, tab, P, streams, prm, 0, B)
        ns0, ns1 = kq.kv_pool_append(pool0, [xk, xv])
        prm_after = prm + mx.array([0, 0, 1, 1], dtype=mx.int32)
        pool1 = kq.KVPoolRef(
            [ns0, ns1], extent_pages, roffs, tab, P, streams, prm_after, 0, B
        )
        y_dec = kq.sdpa_decode_gqa_pool(
            q_dec, pool1, scale, splits=4, max_kv_len=max_kv
        )
        y_ver = kq.sdpa_fa_verify_pool(
            q_ver, pool1, scale, 1, splits=4, max_kv_len=max_kv
        )
        return [y_dec, y_ver, ns0, ns1]

    was_env = kq.env_cache(True)
    prev_cache = mx.set_cache_limit(0)
    handle = None
    try:
        q_dec0 = mx.array(
            rng.standard_normal((B, n_kv_heads * gqa, 1, D)) * 0.2,
            dtype=mx.bfloat16,
        )
        q_ver0 = mx.array(
            rng.standard_normal((B, n_kv_heads, gqa, D)) * 0.2,
            dtype=mx.bfloat16,
        )
        xk0 = mx.array(
            rng.standard_normal((B, n_kv_heads, 1, D)) * 0.2, dtype=mx.bfloat16
        )
        xv0 = mx.array(
            rng.standard_normal((B, n_kv_heads, 1, D)) * 0.2, dtype=mx.bfloat16
        )
        mx.eval(q_dec0, q_ver0, xk0, xv0)
        ins0 = [slabs[0], slabs[1], table, params_i32, q_dec0, q_ver0, xk0, xv0]
        handle = kq.fuse_graph(ins0, build_graph(*ins0), direct=True)
        names = kq.fused_info(handle)[0]
        assert "KQuantKVPoolAppend" in names, names
        assert "KQuantSDPAGQAPool" in names, names
        assert "KQuantSDPAFAVerifyPool" in names, names

        for step in range(4):
            cur_lens = [10 + step, 70 + step]
            params_np[:] = [0, 1] + cur_lens
            q_dec = mx.array(
                rng.standard_normal((B, n_kv_heads * gqa, 1, D)) * 0.2,
                dtype=mx.bfloat16,
            )
            q_ver = mx.array(
                rng.standard_normal((B, n_kv_heads, gqa, D)) * 0.2,
                dtype=mx.bfloat16,
            )
            xk = mx.array(
                rng.standard_normal((B, n_kv_heads, 1, D)) * 0.2, dtype=mx.bfloat16
            )
            xv = mx.array(
                rng.standard_normal((B, n_kv_heads, 1, D)) * 0.2, dtype=mx.bfloat16
            )
            mx.eval(q_dec, q_ver, xk, xv)
            y_dec, y_ver, s0, s1 = kq.fused_call(
                handle, [slabs[0], slabs[1], table, params_i32, q_dec, q_ver, xk, xv]
            )
            mx.eval(y_dec, y_ver, s0, s1)
            slabs = [s0, s1]

            prm_check = mx.array(
                [0, 1, cur_lens[0] + 1, cur_lens[1] + 1], dtype=mx.int32
            )
            mx.eval(prm_check)
            pool_chk = kq.KVPoolRef(
                slabs, extent_pages, roffs, table, P, streams, prm_check, 0, B
            )
            ref_dec = kq.sdpa_decode_gqa_pool(
                q_dec, pool_chk, scale, splits=4, max_kv_len=max_kv
            )
            ref_ver = kq.sdpa_fa_verify_pool(
                q_ver, pool_chk, scale, 1, splits=4, max_kv_len=max_kv
            )
            mx.eval(ref_dec, ref_ver)
            assert mx.array_equal(y_dec, ref_dec)
            assert mx.array_equal(y_ver, ref_ver)

        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        assert info["replays"] >= 2, info

        # Also verify mx.compile with mx.set_cache_limit(0).
        @mx.compile
        def compiled_pool_sdpa(s0, s1, tab, prm, qd, qv):
            p = kq.KVPoolRef([s0, s1], extent_pages, roffs, tab, P, streams, prm, 0, B)
            return (
                kq.sdpa_decode_gqa_pool(qd, p, scale, splits=4, max_kv_len=max_kv),
                kq.sdpa_fa_verify_pool(qv, p, scale, 1, splits=4, max_kv_len=max_kv),
            )

        for _ in range(3):
            cd, cv = compiled_pool_sdpa(
                slabs[0], slabs[1], table, prm_check, q_dec, q_ver
            )
            mx.eval(cd, cv)
            assert mx.array_equal(cd, ref_dec)
            assert mx.array_equal(cv, ref_ver)
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        mx.set_cache_limit(prev_cache)
        kq.env_cache(was_env)


# ============================================================================
# Host input guards for sdpa_decode_gqa_pool & sdpa_fa_verify_pool
# ============================================================================


def test_sdpa_pool_host_guards():
    P = 64
    D = 128
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=2,
        head_dim=D,
        dtype=mx.float16,
        table_rows=2,
        table_cols=2,
    )
    table = mx.array([[0, 1], [1, 0]], dtype=mx.int32)
    params = mx.array([0, 1, 32, 40], dtype=mx.int32)
    q_gqa = mx.zeros((2, 4, 1, D), dtype=mx.float16)
    q_ver = mx.zeros((2, 2, 4, D), dtype=mx.float16)
    mx.eval(table, params, q_gqa, q_ver)

    pool_ok = kq.KVPoolRef(slabs, [2], roffs, table, P, streams, params, 0, 2)
    scale = 1.0 / math.sqrt(D)

    # 1. Out-of-range default v_stream_idx=1 on a 1-stream pool
    with pytest.raises(
        ValueError, match="k_stream_idx and v_stream_idx must index into pool.streams"
    ):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], [roffs[0]], table, P, [streams[0]], params, 0, 2),
            scale,
        )
    with pytest.raises(
        ValueError, match="k_stream_idx and v_stream_idx must index into pool.streams"
    ):
        kq.sdpa_fa_verify_pool(
            q_ver,
            kq.KVPoolRef(slabs, [2], [roffs[0]], table, P, [streams[0]], params, 0, 2),
            scale,
            2,
        )

    # 2. pool_page_rows not multiple of 32
    with pytest.raises(ValueError, match="multiple of 32"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, table, 24, streams, params, 0, 2),
            scale,
        )

    # 3. tokens_per_row != 1
    bad_streams = [kq.KVStream(2, D, 2, mx.float16), kq.KVStream(2, D, 2, mx.float16)]
    with pytest.raises(ValueError, match="tokens_per_row == 1"):
        kq.sdpa_fa_verify_pool(
            q_ver,
            kq.KVPoolRef(slabs, [2], roffs, table, P, bad_streams, params, 0, 2),
            scale,
            2,
        )

    # 4. Misaligned region_offset (not 4 * itemsize = 8 bytes)
    with pytest.raises(ValueError, match="aligned to 4"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], [2, roffs[1]], table, P, streams, params, 0, 2),
            scale,
        )

    # 5. Misaligned slab byte offset
    misaligned_slab = slabs[0][2:]
    mx.eval(misaligned_slab)
    with pytest.raises(ValueError, match="aligned to 4"):
        kq.sdpa_fa_verify_pool(
            q_ver,
            kq.KVPoolRef(
                [misaligned_slab],
                [1],
                [0, roffs[1] // 2],
                table,
                P,
                streams,
                params,
                0,
                2,
            ),
            scale,
            2,
        )

    # 6. len_slot == -1 without ends
    with pytest.raises(ValueError, match="len_slot"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, table, P, streams, params, 0, -1),
            scale,
        )

    # 7. Unevaluated lengths with max_kv_len == 0
    lazy_params = params + mx.array(0, dtype=mx.int32)
    with pytest.raises(ValueError, match="max_kv_len > 0"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, table, P, streams, lazy_params, 0, 2),
            scale,
        )

    # 8. max_kv_len exceeds table capacity
    with pytest.raises(ValueError, match="max_kv_len"):
        kq.sdpa_fa_verify_pool(q_ver, pool_ok, scale, 2, max_kv_len=P * 2 + 1)

    # 9. q_len bounds & divisibility
    with pytest.raises(ValueError, match="query length"):
        kq.sdpa_decode_gqa_pool(
            mx.zeros((2, 4, 5, D), dtype=mx.float16), pool_ok, scale
        )
    with pytest.raises(ValueError, match="multiple of q_len"):
        kq.sdpa_fa_verify_pool(q_ver, pool_ok, scale, 3)

    # 10. pages with qL > 1
    with pytest.raises(ValueError, match="query length 1"):
        kq.sdpa_decode_gqa_pool(
            mx.zeros((2, 4, 2, D), dtype=mx.float16),
            pool_ok,
            scale,
            pages=mx.zeros((2, 2, 1), dtype=mx.int32),
        )

    # 11. Negative window
    with pytest.raises(ValueError, match="window"):
        kq.sdpa_fa_verify_pool(q_ver, pool_ok, scale, 2, window=-1)

    # 12. Unsupported head_dim
    with pytest.raises(ValueError, match="head_dim"):
        kq.sdpa_decode_gqa_pool(
            mx.zeros((2, 4, 1, 96), dtype=mx.float16), pool_ok, scale
        )

    # 13. Bad splits
    with pytest.raises(ValueError, match="splits"):
        kq.sdpa_fa_verify_pool(q_ver, pool_ok, scale, 2, splits=129)

    # 14. OOB extent id in eager table
    bad_ext_table = mx.array([[_page_id(5, 0), 1], [1, 0]], dtype=mx.int32)
    mx.eval(bad_ext_table)
    with pytest.raises(ValueError, match="out of extent bounds"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, bad_ext_table, P, streams, params, 0, 2),
            scale,
        )

    # 15. n_extents == 0 or > 16, extent_pages / region_offsets length mismatch,
    #     extent_pages out of [1, 1048576]
    with pytest.raises(ValueError, match="1 to 16"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef([], [], [], table, P, streams, params, 0, 2),
            scale,
        )
    with pytest.raises(ValueError, match="1 to 16"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(
                slabs * 17, [2] * 17, roffs * 17, table, P, streams, params, 0, 2
            ),
            scale,
        )
    with pytest.raises(ValueError, match="extent_pages length"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2, 2], roffs, table, P, streams, params, 0, 2),
            scale,
        )
    with pytest.raises(ValueError, match="region_offsets"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], [0, 0, 0], table, P, streams, params, 0, 2),
            scale,
        )
    with pytest.raises(ValueError, match="extent_pages"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [0], roffs, table, P, streams, params, 0, 2),
            scale,
        )
    with pytest.raises(ValueError, match="extent_pages"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [1048577], roffs, table, P, streams, params, 0, 2),
            scale,
        )

    # 16. K/V stream mismatch (heads, width, dtype)
    with pytest.raises(ValueError, match="share heads"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(
                slabs,
                [2],
                roffs,
                table,
                P,
                [kq.KVStream(2, D, 1, mx.float16), kq.KVStream(1, D, 1, mx.float16)],
                params,
                0,
                2,
            ),
            scale,
        )
    with pytest.raises(ValueError, match="share heads"):
        kq.sdpa_fa_verify_pool(
            q_ver,
            kq.KVPoolRef(
                slabs,
                [2],
                roffs,
                table,
                P,
                [kq.KVStream(2, D, 1, mx.float16), kq.KVStream(2, D, 1, mx.bfloat16)],
                params,
                0,
                2,
            ),
            scale,
            2,
        )

    # 17. Region exceeds slab size
    tiny_slab = mx.zeros((64,), dtype=mx.uint8)
    mx.eval(tiny_slab)
    with pytest.raises(ValueError, match="exceeds slab byte length"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef([tiny_slab], [2], roffs, table, P, streams, params, 0, 2),
            scale,
        )

    # 18. Non-contiguous table / params and row_slot + B > n_params
    nc_table = table[:, ::2]
    nc_params = mx.arange(8, dtype=mx.int32)[::2]
    mx.eval(nc_table, nc_params)
    with pytest.raises(ValueError, match="contiguous"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, nc_table, P, streams, params, 0, 2),
            scale,
        )
    with pytest.raises(ValueError, match="contiguous"):
        kq.sdpa_fa_verify_pool(
            q_ver,
            kq.KVPoolRef(slabs, [2], roffs, table, P, streams, nc_params, 0, 2),
            scale,
            2,
        )
    with pytest.raises(ValueError, match="row_slot"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, table, P, streams, params, 3, 2),
            scale,
        )

    # 19. GQA divisibility, gqa_factor > 16, q_groups % n_kv_heads != 0
    with pytest.raises(ValueError, match="multiple of stream heads"):
        kq.sdpa_decode_gqa_pool(
            mx.zeros((2, 3, 1, D), dtype=mx.float16), pool_ok, scale
        )
    with pytest.raises(ValueError, match="gqa_factor"):
        kq.sdpa_decode_gqa_pool(
            mx.zeros((2, 34, 1, D), dtype=mx.float16), pool_ok, scale
        )
    with pytest.raises(ValueError, match="multiple of stream kv heads"):
        kq.sdpa_fa_verify_pool(
            mx.zeros((2, 3, 4, D), dtype=mx.float16), pool_ok, scale, 2
        )

    # 20. Invalid tile_c, qL > 1 non-default tile_c, bad pages shape/dtype
    with pytest.raises(ValueError, match="tile_c"):
        kq.sdpa_decode_gqa_pool(q_gqa, pool_ok, scale, tile_c=8)
    with pytest.raises(ValueError, match="tile_c"):
        kq.sdpa_decode_gqa_pool(
            mx.zeros((2, 4, 2, D), dtype=mx.float16), pool_ok, scale, tile_c=4
        )
    with pytest.raises(ValueError, match="pages"):
        kq.sdpa_decode_gqa_pool(
            q_gqa, pool_ok, scale, pages=mx.zeros((2, 2, 1), dtype=mx.float32)
        )
    with pytest.raises(ValueError, match="pages"):
        kq.sdpa_decode_gqa_pool(
            q_gqa, pool_ok, scale, pages=mx.zeros((2, 3, 1), dtype=mx.int32)
        )

    # 21. Bad sinks / starts / ends size or dtype
    with pytest.raises(ValueError, match="sinks"):
        kq.sdpa_decode_gqa_pool(
            q_gqa, pool_ok, scale, sinks=mx.zeros((3,), dtype=mx.float32)
        )
    with pytest.raises(ValueError, match="starts"):
        kq.sdpa_decode_gqa_pool(
            q_gqa, pool_ok, scale, starts=mx.zeros((2,), dtype=mx.float32)
        )
    with pytest.raises(ValueError, match="ends"):
        kq.sdpa_decode_gqa_pool(
            q_gqa, pool_ok, scale, ends=mx.zeros((3,), dtype=mx.int32)
        )
    with pytest.raises(ValueError, match="starts and ends"):
        kq.sdpa_fa_verify_pool(
            q_ver, pool_ok, scale, 2, starts=mx.zeros((3,), dtype=mx.int32)
        )
    with pytest.raises(ValueError, match="starts and ends"):
        kq.sdpa_fa_verify_pool(
            q_ver, pool_ok, scale, 2, ends=mx.zeros((2,), dtype=mx.float32)
        )

    # 22. Bad q dtype / ndim, and q_len > 32 at D == 512
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        kq.sdpa_decode_gqa_pool(
            mx.zeros((2, 4, 1, D), dtype=mx.float32), pool_ok, scale
        )
    with pytest.raises(ValueError, match="4-D"):
        kq.sdpa_fa_verify_pool(mx.zeros((2, 2, D), dtype=mx.float16), pool_ok, scale, 1)
    slabs512, roffs512, streams512, _ = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=1,
        head_dim=512,
        dtype=mx.float16,
        table_rows=1,
        table_cols=2,
    )
    tab512 = mx.array([[0, 1]], dtype=mx.int32)
    prm512 = mx.array([0, 64], dtype=mx.int32)
    mx.eval(tab512, prm512)
    with pytest.raises(ValueError, match="q_len"):
        kq.sdpa_fa_verify_pool(
            mx.zeros((1, 1, 33, 512), dtype=mx.float16),
            kq.KVPoolRef(slabs512, [2], roffs512, tab512, P, streams512, prm512, 0, 1),
            1.0 / math.sqrt(512),
            33,
        )

    # 23. Eager trow OOB and raw_end OOB
    bad_trow_p = mx.array([0, 9, 32, 40], dtype=mx.int32)
    bad_end_p = mx.array([0, 1, 32, 999], dtype=mx.int32)
    mx.eval(bad_trow_p, bad_end_p)
    with pytest.raises(ValueError, match="out of table row bounds"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], roffs, table, P, streams, bad_trow_p, 0, 2),
            scale,
        )
    with pytest.raises(ValueError, match="table capacity"):
        kq.sdpa_fa_verify_pool(
            q_ver,
            kq.KVPoolRef(slabs, [2], roffs, table, P, streams, bad_end_p, 0, 2),
            scale,
            2,
            max_kv_len=128,
        )


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_sdpa_pool_row_len_exceeds_max_kv_len(head_dim):
    """Eager row lengths past max_kv_len raise ValueError on the host;
    runtime (lazy) lengths past max_kv_len or < 0 return NaN for that row
    (in both out and LSE) without corrupting sibling rows."""
    rng = np.random.default_rng(9100 + head_dim)
    P = 64
    B = 3
    n_kv_heads = 1
    gqa = 2
    q_len = 4
    table_cols = 5  # capacity 320, larger than max_kv_len=256
    max_kv_len = 256
    scale = 1.0 / math.sqrt(head_dim)
    extent_pages = [8, 8]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=mx.float16,
        table_rows=B,
        table_cols=table_cols,
        region_pad=64,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, [5, 5, 5])
    # Fill 300 tokens per row so pages past 256 exist and hold valid finite data.
    k_rows = [
        mx.array(
            rng.standard_normal((1, n_kv_heads, 300, head_dim)) * 0.2,
            dtype=mx.float16,
        )
        for _ in range(B)
    ]
    v_rows = [
        mx.array(
            rng.standard_normal((1, n_kv_heads, 300, head_dim)) * 0.2,
            dtype=mx.float16,
        )
        for _ in range(B)
    ]
    mx.eval(*k_rows, *v_rows)
    slabs = _scatter_batched_kv(
        slabs, extent_pages, roffs, streams, table, P, k_rows, v_rows, [0, 1, 2]
    )

    q_gqa = mx.array(
        rng.standard_normal((B, n_kv_heads * gqa, 1, head_dim)) * 0.2,
        dtype=mx.float16,
    )
    q_ver = mx.array(
        rng.standard_normal((B, n_kv_heads, gqa * q_len, head_dim)) * 0.2,
        dtype=mx.float16,
    )
    sinks = mx.array([0.4, -0.3], dtype=mx.float32)
    params_oob = mx.array([0, 1, 2, 200, 257, 180], dtype=mx.int32)
    ends_oob = mx.array([200, 300, 180], dtype=mx.int32)
    params_ok = mx.array([0, 1, 2, 200, 200, 180], dtype=mx.int32)
    mx.eval(q_gqa, q_ver, sinks, params_oob, ends_oob, params_ok)

    # 1) Known lengths past max_kv_len raise on host (via params and via ends)
    pool_oob_p = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, params_oob, 0, B
    )
    pool_ok = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, params_ok, 0, B
    )
    with pytest.raises(ValueError, match="exceeds max_kv_len"):
        kq.sdpa_decode_gqa_pool(q_gqa, pool_oob_p, scale, max_kv_len=max_kv_len)
    with pytest.raises(ValueError, match="exceeds max_kv_len"):
        kq.sdpa_fa_verify_pool(q_ver, pool_oob_p, scale, q_len, max_kv_len=max_kv_len)
    with pytest.raises(ValueError, match="exceeds max_kv_len"):
        kq.sdpa_decode_gqa_pool(
            q_gqa, pool_ok, scale, ends=ends_oob, max_kv_len=max_kv_len
        )
    with pytest.raises(ValueError, match="exceeds max_kv_len"):
        kq.sdpa_fa_verify_pool(
            q_ver, pool_ok, scale, q_len, ends=ends_oob, max_kv_len=max_kv_len
        )

    # 2) Runtime (lazy) lengths [200, 257, -1] at max_kv_len=256:
    #    row 0 matches reference; rows 1 (>256) and 2 (<0) return NaN in out & LSE.
    lazy_params = mx.array([0, 1, 2, 200, 257, -1], dtype=mx.int32) + mx.array(
        0, dtype=mx.int32
    )
    pool_lazy = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, lazy_params, 0, B
    )
    og, lg = kq.sdpa_decode_gqa_pool(
        q_gqa,
        pool_lazy,
        scale,
        splits=2,
        sinks=sinks,
        return_lse=True,
        max_kv_len=max_kv_len,
    )
    lazy_params2 = mx.array([0, 1, 2, 200, 300, -1], dtype=mx.int32) + mx.array(
        0, dtype=mx.int32
    )
    pool_lazy2 = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, lazy_params2, 0, B
    )
    ov, lv = kq.sdpa_fa_verify_pool(
        q_ver,
        pool_lazy2,
        scale,
        q_len,
        splits=2,
        return_lse=True,
        max_kv_len=max_kv_len,
    )
    mx.eval(og, lg, ov, lv)

    og_np = np.array(og.astype(mx.float32))
    lg_np = np.array(lg)
    ov_np = np.array(ov.astype(mx.float32))
    lv_np = np.array(lv)

    k0_np = np.array(k_rows[0].astype(mx.float32))
    v0_np = np.array(v_rows[0].astype(mx.float32))
    ref_g_o, ref_g_l = _ref_sdpa_np(
        np.array(q_gqa[:1].astype(mx.float32)),
        k0_np,
        v0_np,
        scale,
        sinks_np=np.array(sinks),
        ends=[200],
    )
    ref_v_o, ref_v_l = _ref_fa_verify_np(
        np.array(q_ver[:1].astype(mx.float32)),
        k0_np,
        v0_np,
        scale,
        q_len,
        ends=[200],
    )
    assert np.allclose(og_np[:1], ref_g_o, atol=2e-3, rtol=2e-3)
    assert np.allclose(lg_np[:1], ref_g_l, atol=2e-3, rtol=2e-3)
    assert np.allclose(ov_np[:1], ref_v_o, atol=2e-3, rtol=2e-3)
    assert np.allclose(lv_np[:1], ref_v_l, atol=2e-3, rtol=2e-3)
    assert np.all(np.isnan(og_np[1:]))
    assert np.all(np.isnan(lg_np[1:]))
    assert np.all(np.isnan(ov_np[1:]))
    assert np.all(np.isnan(lv_np[1:]))


@_REQUIRES_METAL
def test_sdpa_decode_gqa_pool_d512_nax_batched_gpu():
    """Exercise kq_sdpa_gqa_nax_2pass_1 at head_dim=512 above its
    kQGqaNaxMinRows=3072 threshold (n_kv_heads * B * kL = 4 * 3 * 320 = 3840)
    with unequal row lengths, non-zero starts, one unmapped page, and one
    row exceeding max_kv_len."""
    rng = np.random.default_rng(9512)
    P = 64
    B = 3
    n_kv_heads = 4
    gqa = 2
    D = 512
    table_cols = 6  # capacity 384
    max_kv_len = 320  # 4 * 3 * 320 = 3840 >= 3072 -> D=512 NAX kernel
    scale = 1.0 / math.sqrt(D)
    extent_pages = [6, 6, 6, 6]
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=D,
        dtype=mx.float16,
        table_rows=B,
        table_cols=table_cols,
        region_pad=64,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, [6, 6, 6])
    row_lens = [190, 310, 260]
    starts_list = [37, 0, 71]
    k_rows = [
        mx.array(rng.standard_normal((1, n_kv_heads, 330, D)) * 0.15, dtype=mx.float16)
        for _ in range(B)
    ]
    v_rows = [
        mx.array(rng.standard_normal((1, n_kv_heads, 330, D)) * 0.15, dtype=mx.float16)
        for _ in range(B)
    ]
    mx.eval(*k_rows, *v_rows)
    slabs = _scatter_batched_kv(
        slabs, extent_pages, roffs, streams, table, P, k_rows, v_rows, [0, 1, 2]
    )
    k_np = np.stack([np.array(k[0].astype(mx.float32)) for k in k_rows], axis=0)
    v_np = np.stack([np.array(v[0].astype(mx.float32)) for v in v_rows], axis=0)

    q = mx.array(
        rng.standard_normal((B, n_kv_heads * gqa, 1, D)) * 0.15, dtype=mx.float16
    )
    starts = mx.array(starts_list, dtype=mx.int32)
    params = mx.array([0, 1, 2] + row_lens, dtype=mx.int32)
    mx.eval(q, starts, params)

    # A) Valid unequal lengths + non-zero starts on D=512 NAX path
    pool_ok = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    out_ok, lse_ok = kq.sdpa_decode_gqa_pool(
        q,
        pool_ok,
        scale,
        splits=4,
        starts=starts,
        return_lse=True,
        max_kv_len=max_kv_len,
    )
    mx.eval(out_ok, lse_ok)
    ref_o, ref_l = _ref_sdpa_np(
        np.array(q.astype(mx.float32)),
        k_np,
        v_np,
        scale,
        starts=starts_list,
        ends=row_lens,
    )
    assert np.allclose(np.array(out_ok.astype(mx.float32)), ref_o, atol=2e-3, rtol=2e-3)
    assert np.allclose(np.array(lse_ok), ref_l, atol=2e-3, rtol=2e-3)

    # B) One unmapped page in row 2 (page 3 covers [192, 256), inside [71, 260))
    bad_tab_np = np.array(table)
    bad_tab_np[2, 3] = -1
    lazy_bad_tab = mx.array(bad_tab_np, dtype=mx.int32) + mx.array(0, dtype=mx.int32)
    pool_bad_pg = kq.KVPoolRef(
        slabs, extent_pages, roffs, lazy_bad_tab, P, streams, params, 0, B
    )
    out_bp, lse_bp = kq.sdpa_decode_gqa_pool(
        q,
        pool_bad_pg,
        scale,
        splits=4,
        starts=starts,
        return_lse=True,
        max_kv_len=max_kv_len,
    )
    mx.eval(out_bp, lse_bp)
    assert mx.array_equal(out_bp[:2], out_ok[:2])
    assert mx.array_equal(lse_bp[:2], lse_ok[:2])
    assert np.all(np.isnan(np.array(out_bp[2].astype(mx.float32))))
    assert np.all(np.isnan(np.array(lse_bp[2])))

    # C) Row 1 exceeds max_kv_len (321 > 320) with lazy params
    lazy_oob_p = mx.array([0, 1, 2, 190, 321, 260], dtype=mx.int32) + mx.array(
        0, dtype=mx.int32
    )
    pool_oob = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, lazy_oob_p, 0, B
    )
    out_oob, lse_oob = kq.sdpa_decode_gqa_pool(
        q,
        pool_oob,
        scale,
        splits=4,
        starts=starts,
        return_lse=True,
        max_kv_len=max_kv_len,
    )
    mx.eval(out_oob, lse_oob)
    assert mx.array_equal(out_oob[0], out_ok[0])
    assert mx.array_equal(lse_oob[0], lse_ok[0])
    assert np.all(np.isnan(np.array(out_oob[1].astype(mx.float32))))
    assert np.all(np.isnan(np.array(lse_oob[1])))
    assert mx.array_equal(out_oob[2], out_ok[2])
    assert mx.array_equal(lse_oob[2], lse_ok[2])


# ---------------------------------------------------------------------------
# M5: 6-stream kv8 (bits=8, group_size=64) sdpa_decode_gqa_pool tests
# ---------------------------------------------------------------------------


def _align_up_bytes(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _make_kv8_pool(
    *,
    extent_pages: list[int],
    pool_page_rows: int,
    n_kv_heads: int,
    head_dim: int,
    dtype: mx.Dtype,
    table_rows: int,
    table_cols: int,
    region_pad: int = 0,
):
    """Allocate a multi-extent 6-stream (Kw, Ks, Kb, Vw, Vs, Vb) kv8 pool."""
    w_words = head_dim // 4
    w_scales = head_dim // 64
    streams = [
        kq.KVStream(n_kv_heads, w_words, 1, mx.uint32),
        kq.KVStream(n_kv_heads, w_scales, 1, dtype),
        kq.KVStream(n_kv_heads, w_scales, 1, dtype),
        kq.KVStream(n_kv_heads, w_words, 1, mx.uint32),
        kq.KVStream(n_kv_heads, w_scales, 1, dtype),
        kq.KVStream(n_kv_heads, w_scales, 1, dtype),
    ]
    slabs: list[mx.array] = []
    region_offsets: list[int] = []
    for ep in extent_pages:
        rows = ep * pool_page_rows
        cur = _align_up_bytes(region_pad, 16)
        for st in streams:
            align = 16 if st.dtype == mx.uint32 else st.dtype.size
            cur = _align_up_bytes(cur, align)
            region_offsets.append(cur)
            cur += n_kv_heads * rows * st.width * st.dtype.size + region_pad
        slabs.append(mx.zeros((cur,), dtype=mx.uint8))
    table = mx.full((table_rows, table_cols), -1, dtype=mx.int32)
    mx.eval(*slabs, table)
    return slabs, region_offsets, streams, table


def _dequant_q8_np(w_u32: np.ndarray, sc: np.ndarray, bi: np.ndarray, dtype):
    """Dequantize bits=8 group_size=64 affine KV [B, H, L, D/4] -> float32."""
    B, H, L, w_words = w_u32.shape
    D = w_words * 4
    b0 = (w_u32 & 0xFF).astype(np.float32)
    b1 = ((w_u32 >> 8) & 0xFF).astype(np.float32)
    b2 = ((w_u32 >> 16) & 0xFF).astype(np.float32)
    b3 = ((w_u32 >> 24) & 0xFF).astype(np.float32)
    q_bytes = np.stack([b0, b1, b2, b3], axis=-1).reshape(B, H, L, D)
    sc_exp = np.repeat(sc.astype(np.float32), 64, axis=-1)
    bi_exp = np.repeat(bi.astype(np.float32), 64, axis=-1)
    val = q_bytes * sc_exp + bi_exp
    # Match kernel staging truncation to T (float16 / bfloat16).
    arr = mx.array(val, dtype=dtype).astype(mx.float32)
    mx.eval(arr)
    return np.array(arr)


def _scatter_kv8_rows(
    slabs,
    extent_pages,
    roffs,
    streams,
    table,
    pool_page_rows,
    rows_6tuple,
    trows,
):
    cur_slabs = slabs
    for six, trow in zip(rows_6tuple, trows, strict=True):
        if six[0].shape[2] == 0:
            continue
        p = mx.array([trow], dtype=mx.int32)
        mx.eval(p)
        ref = kq.KVPoolRef(
            cur_slabs,
            extent_pages,
            roffs,
            table,
            pool_page_rows,
            streams,
            p,
            0,
            -1,
        )
        cur_slabs = kq.kv_pool_scatter(ref, list(six), 0)
    mx.eval(*cur_slabs)
    return cur_slabs


@pytest.mark.parametrize(
    "head_dim,dtype,qL,extent_pages",
    [
        (64, mx.float16, 1, [8]),
        (64, mx.bfloat16, 4, [2, 2, 2, 2]),
        (128, mx.float16, 1, [2, 2, 2, 2]),
        (128, mx.bfloat16, 4, [1] * 12),
        (256, mx.float16, 1, [3, 3, 3]),
        (512, mx.bfloat16, 1, [8]),
    ],
)
def test_sdpa_decode_gqa_pool_kv8_parity(head_dim, dtype, qL, extent_pages):
    """6-stream kv8 sdpa_decode_gqa_pool parity across D=64/128/256/512,
    f16/bf16, qL=1/4, extent classes 1/4/16, sinks, starts, ends, and LSE."""
    rng = np.random.default_rng(10000 + head_dim + qL * 17 + len(extent_pages))
    P = 32
    B = 3
    n_kv_heads = 2
    gqa = 2
    scale = 1.0 / math.sqrt(head_dim)
    row_lens = [19, 67, 45]
    starts_list = [5, 0, 17]
    pages_needed = [(r + P - 1) // P for r in row_lens]
    table_cols = max(pages_needed) + 1  # extra sentinel column = -1

    slabs, roffs, streams, _ = _make_kv8_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        table_rows=B,
        table_cols=table_cols,
        region_pad=16,
    )
    table = _assign_scattered_pages(
        rng, extent_pages, B, table_cols, pages_needed, sentinel_after_end=-1
    )

    max_l = max(row_lens)
    rows_6 = []
    k_deq_list = []
    v_deq_list = []
    for r in row_lens:
        kf = mx.array(rng.standard_normal((1, n_kv_heads, r, head_dim)) * 0.2, dtype)
        vf = mx.array(rng.standard_normal((1, n_kv_heads, r, head_dim)) * 0.2, dtype)
        kw, ks, kb = mx.quantize(kf, group_size=64, bits=8)
        vw, vs, vb = mx.quantize(vf, group_size=64, bits=8)
        mx.eval(kw, ks, kb, vw, vs, vb)
        rows_6.append((kw, ks, kb, vw, vs, vb))
        kd = _dequant_q8_np(
            np.array(kw),
            np.array(ks.astype(mx.float32)),
            np.array(kb.astype(mx.float32)),
            dtype,
        )
        vd = _dequant_q8_np(
            np.array(vw),
            np.array(vs.astype(mx.float32)),
            np.array(vb.astype(mx.float32)),
            dtype,
        )
        # Pad along seq axis to max_l for batched numpy reference.
        pad = max_l - r
        if pad > 0:
            kd = np.pad(kd, ((0, 0), (0, 0), (0, pad), (0, 0)))
            vd = np.pad(vd, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k_deq_list.append(kd[0])
        v_deq_list.append(vd[0])

    slabs = _scatter_kv8_rows(
        slabs, extent_pages, roffs, streams, table, P, rows_6, [0, 1, 2]
    )
    k_np = np.stack(k_deq_list, axis=0)
    v_np = np.stack(v_deq_list, axis=0)

    q = mx.array(
        rng.standard_normal((B, n_kv_heads * gqa, qL, head_dim)) * 0.2, dtype=dtype
    )
    sinks = mx.array(rng.standard_normal((n_kv_heads * gqa,)) * 0.3, dtype=mx.float32)
    starts = mx.array(starts_list, dtype=mx.int32)
    params = mx.array([0, 1, 2] + row_lens, dtype=mx.int32)
    ends = mx.array(row_lens, dtype=mx.int32)
    mx.eval(q, sinks, starts, params, ends)

    pool_p = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    out_p, lse_p = kq.sdpa_decode_gqa_pool(
        q,
        pool_p,
        scale,
        sinks=sinks,
        splits=4,
        starts=starts,
        return_lse=True,
    )
    pool_e = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, -1)
    out_e, lse_e = kq.sdpa_decode_gqa_pool(
        q,
        pool_e,
        scale,
        sinks=sinks,
        splits=4,
        starts=starts,
        ends=ends,
        return_lse=True,
    )
    mx.eval(out_p, lse_p, out_e, lse_e)

    ref_o, ref_l = _ref_sdpa_np(
        np.array(q.astype(mx.float32)),
        k_np,
        v_np,
        scale,
        sinks_np=np.array(sinks),
        starts=starts_list,
        ends=row_lens,
    )
    tol = 1.5e-2 if dtype == mx.bfloat16 else 3e-3
    assert np.allclose(np.array(out_p.astype(mx.float32)), ref_o, atol=tol, rtol=tol)
    assert np.allclose(np.array(lse_p), ref_l, atol=tol, rtol=tol)
    assert mx.array_equal(out_p, out_e)
    assert mx.array_equal(lse_p, lse_e)


@pytest.mark.parametrize("head_dim,tile_c", [(128, 32), (256, 16), (256, 4)])
def test_sdpa_decode_gqa_pool_kv8_sparse_pages(head_dim, tile_c):
    """Sparse pages selection on 6-stream kv8 sdpa_decode_gqa_pool."""
    rng = np.random.default_rng(10200 + head_dim + tile_c)
    P = 64
    B = 2
    n_kv_heads = 2
    gqa = 2
    scale = 1.0 / math.sqrt(head_dim)
    row_lens = [110, 128]
    extent_pages = [3, 3]
    table_cols = 2
    slabs, roffs, streams, _ = _make_kv8_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=mx.float16,
        table_rows=B,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, [2, 2])
    rows_6 = []
    k_list, v_list = [], []
    for r in row_lens:
        kf = mx.array(
            rng.standard_normal((1, n_kv_heads, r, head_dim)) * 0.2, mx.float16
        )
        vf = mx.array(
            rng.standard_normal((1, n_kv_heads, r, head_dim)) * 0.2, mx.float16
        )
        kw, ks, kb = mx.quantize(kf, group_size=64, bits=8)
        vw, vs, vb = mx.quantize(vf, group_size=64, bits=8)
        mx.eval(kw, ks, kb, vw, vs, vb)
        rows_6.append((kw, ks, kb, vw, vs, vb))
        kd = _dequant_q8_np(np.array(kw), np.array(ks), np.array(kb), mx.float16)[0]
        vd = _dequant_q8_np(np.array(vw), np.array(vs), np.array(vb), mx.float16)[0]
        if r < 128:
            kd = np.pad(kd, ((0, 0), (0, 128 - r), (0, 0)))
            vd = np.pad(vd, ((0, 0), (0, 128 - r), (0, 0)))
        k_list.append(kd)
        v_list.append(vd)
    slabs = _scatter_kv8_rows(
        slabs, extent_pages, roffs, streams, table, P, rows_6, [0, 1]
    )
    q = mx.array(
        rng.standard_normal((B, n_kv_heads * gqa, 1, head_dim)) * 0.2, mx.float16
    )
    if tile_c == 4:
        # Indices span across physical pool pages 0 (0..15) and 1 (16..31).
        pages_np = np.array(
            [[[0, 17, 26], [1, 20, -1]], [[0, 16, 31], [15, 31, 0]]], np.int32
        )
    else:
        pages_np = np.array([[[0, 2, 3], [1, 3, -1]], [[0, 1, 2], [2, 3, 0]]], np.int32)
    pages = mx.array(pages_np)
    params = mx.array([0, 1, 110, 128], dtype=mx.int32)
    mx.eval(q, pages, params)
    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    out, lse = kq.sdpa_decode_gqa_pool(
        q, pool, scale, splits=2, tile_c=tile_c, pages=pages, return_lse=True
    )
    mx.eval(out, lse)
    ref_o, ref_l = _ref_sdpa_np(
        np.array(q.astype(mx.float32)),
        np.stack(k_list, axis=0),
        np.stack(v_list, axis=0),
        scale,
        ends=row_lens,
        pages_np=pages_np,
        tile_c=tile_c,
    )
    assert np.allclose(np.array(out.astype(mx.float32)), ref_o, atol=3e-3, rtol=3e-3)
    assert np.allclose(np.array(lse), ref_l, atol=3e-3, rtol=3e-3)


def test_sdpa_decode_gqa_pool_kv8_max_kv_len_and_unmapped_nan():
    """6-stream kv8 max_kv_len hard bound (ValueError eager, NaN lazy) and
    lazy unmapped page NaN isolation."""
    rng = np.random.default_rng(10300)
    P = 32
    D = 128
    B = 2
    n_kv_heads = 2
    gqa = 2
    scale = 1.0 / math.sqrt(D)
    slabs, roffs, streams, _ = _make_kv8_pool(
        extent_pages=[4],
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=D,
        dtype=mx.float16,
        table_rows=B,
        table_cols=3,
    )
    table = mx.array([[0, 1, 2], [2, 3, -1]], dtype=mx.int32)
    mx.eval(table)
    rows_6 = []
    for _ in range(B):
        kf = mx.array(rng.standard_normal((1, n_kv_heads, 64, D)) * 0.2, mx.float16)
        vf = mx.array(rng.standard_normal((1, n_kv_heads, 64, D)) * 0.2, mx.float16)
        kw, ks, kb = mx.quantize(kf, group_size=64, bits=8)
        vw, vs, vb = mx.quantize(vf, group_size=64, bits=8)
        mx.eval(kw, ks, kb, vw, vs, vb)
        rows_6.append((kw, ks, kb, vw, vs, vb))
    slabs = _scatter_kv8_rows(slabs, [4], roffs, streams, table, P, rows_6, [0, 1])

    q = mx.array(rng.standard_normal((B, n_kv_heads * gqa, 1, D)) * 0.2, mx.float16)
    sinks = mx.array([0.2, -0.2, 0.1, 0.3], dtype=mx.float32)
    params_oob = mx.array([0, 1, 48, 65], dtype=mx.int32)
    mx.eval(q, sinks, params_oob)

    # Eager length > max_kv_len raises
    with pytest.raises(ValueError, match="exceeds max_kv_len"):
        kq.sdpa_decode_gqa_pool(
            q,
            kq.KVPoolRef(slabs, [4], roffs, table, P, streams, params_oob, 0, B),
            scale,
            max_kv_len=64,
        )

    # Lazy length > max_kv_len -> row 0 finite, row 1 NaN
    lazy_p = params_oob + mx.array(0, dtype=mx.int32)
    out_oob, lse_oob = kq.sdpa_decode_gqa_pool(
        q,
        kq.KVPoolRef(slabs, [4], roffs, table, P, streams, lazy_p, 0, B),
        scale,
        sinks=sinks,
        splits=2,
        return_lse=True,
        max_kv_len=64,
    )
    mx.eval(out_oob, lse_oob)
    assert np.all(np.isfinite(np.array(out_oob[0].astype(mx.float32))))
    assert np.all(np.isfinite(np.array(lse_oob[0])))
    assert np.all(np.isnan(np.array(out_oob[1].astype(mx.float32))))
    assert np.all(np.isnan(np.array(lse_oob[1])))

    # Lazy unmapped page on row 1 (len=80 touches col 2 == -1) -> row 0 ok, row 1 NaN
    params_80 = mx.array([0, 1, 48, 80], dtype=mx.int32)
    mx.eval(params_80)
    lazy_tab = table + mx.array(0, dtype=mx.int32)
    out_um, lse_um = kq.sdpa_decode_gqa_pool(
        q,
        kq.KVPoolRef(slabs, [4], roffs, lazy_tab, P, streams, params_80, 0, B),
        scale,
        sinks=sinks,
        splits=2,
        return_lse=True,
        max_kv_len=96,
    )
    mx.eval(out_um, lse_um)
    assert mx.array_equal(out_um[0], out_oob[0])
    assert mx.array_equal(lse_um[0], lse_oob[0])
    assert np.all(np.isnan(np.array(out_um[1].astype(mx.float32))))
    assert np.all(np.isnan(np.array(lse_um[1])))


@_REQUIRES_METAL
def test_sdpa_decode_gqa_pool_kv8_gpu_cpu_and_direct_replay():
    """6-stream kv8 GPU vs CPU parity and direct graph replay across
    kv_pool_append + sdpa_decode_gqa_pool (KQ_FUSED_DIRECT_CHECK=1 runs in
    test_sdpa_pool_m5_direct_check_subprocess)."""
    rng = np.random.default_rng(10400)
    P = 32
    D = 128
    B = 2
    H = 2
    gqa = 2
    scale = 1.0 / math.sqrt(D)
    extent_pages = [4, 4]
    slabs, roffs, streams, _ = _make_kv8_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=D,
        dtype=mx.float16,
        table_rows=B,
        table_cols=4,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, 4, [3, 3])
    rows_6 = []
    for _ in range(B):
        kf = mx.array(rng.standard_normal((1, H, 40, D)) * 0.2, mx.float16)
        vf = mx.array(rng.standard_normal((1, H, 40, D)) * 0.2, mx.float16)
        kw, ks, kb = mx.quantize(kf, group_size=64, bits=8)
        vw, vs, vb = mx.quantize(vf, group_size=64, bits=8)
        mx.eval(kw, ks, kb, vw, vs, vb)
        rows_6.append((kw, ks, kb, vw, vs, vb))
    slabs = _scatter_kv8_rows(
        slabs, extent_pages, roffs, streams, table, P, rows_6, [0, 1]
    )

    q = mx.array(rng.standard_normal((B, H * gqa, 1, D)) * 0.2, mx.float16)
    params = mx.array([0, 1, 40, 40, 41, 41], dtype=mx.int32)
    mx.eval(q, params)
    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, 2)
    og, lg = kq.sdpa_decode_gqa_pool(q, pool, scale, splits=4, return_lse=True)
    oc, lc = kq.sdpa_decode_gqa_pool(
        q, pool, scale, splits=4, return_lse=True, stream=mx.cpu
    )
    mx.eval(og, lg, oc, lc)
    assert np.allclose(
        np.array(og.astype(mx.float32)), np.array(oc.astype(mx.float32)), atol=3e-3
    )
    assert np.allclose(np.array(lg), np.array(lc), atol=3e-3)

    # Direct replay: kv_pool_append (6-stream) + sdpa_decode_gqa_pool
    def new_tok(seed):
        r = np.random.default_rng(seed)
        kf = mx.array(r.standard_normal((B, H, 1, D)) * 0.2, mx.float16)
        vf = mx.array(r.standard_normal((B, H, 1, D)) * 0.2, mx.float16)
        kw, ks, kb = mx.quantize(kf, group_size=64, bits=8)
        vw, vs, vb = mx.quantize(vf, group_size=64, bits=8)
        mx.eval(kw, ks, kb, vw, vs, vb)
        return [kw, ks, kb, vw, vs, vb]

    def graph(q_in, s0, s1, tab, p_in, x0, x1, x2, x3, x4, x5):
        ref_app = kq.KVPoolRef(
            [s0, s1], extent_pages, roffs, tab, P, streams, p_in, 0, 2
        )
        s_out = kq.kv_pool_append(ref_app, [x0, x1, x2, x3, x4, x5])
        ref_sdpa = kq.KVPoolRef(s_out, extent_pages, roffs, tab, P, streams, p_in, 0, 4)
        y = kq.sdpa_decode_gqa_pool(q_in, ref_sdpa, scale, splits=4, max_kv_len=96)
        return [y, s_out[0], s_out[1]]

    was = kq.env_cache(True)
    handle = None
    try:
        xs0 = new_tok(1)
        ins0 = [q, slabs[0], slabs[1], table, params, *xs0]
        handle = kq.fuse_graph(ins0, graph(*ins0), direct=True)
        for step in range(5):
            cur_len = 40 + step
            p_step = mx.array(
                [0, 1, cur_len, cur_len, cur_len + 1, cur_len + 1], dtype=mx.int32
            )
            xs = new_tok(10 + step)
            mx.eval(p_step)
            out = kq.fused_call(handle, [q, slabs[0], slabs[1], table, p_step, *xs])
            mx.eval(*out)
            # Compare against plain call on the updated slabs.
            ref_y = kq.sdpa_decode_gqa_pool(
                q,
                kq.KVPoolRef(
                    [out[1], out[2]],
                    extent_pages,
                    roffs,
                    table,
                    P,
                    streams,
                    p_step,
                    0,
                    4,
                ),
                scale,
                splits=4,
                max_kv_len=96,
            )
            mx.eval(ref_y)
            assert mx.array_equal(out[0], ref_y)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        assert info["replays"] >= 3, info
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was)


def test_sdpa_decode_gqa_pool_kv8_guards():
    """Host and eval guards for 6-stream kv8 sdpa_decode_gqa_pool."""
    P = 32
    D = 128
    slabs, roffs, streams, _ = _make_kv8_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=2,
        head_dim=D,
        dtype=mx.float16,
        table_rows=1,
        table_cols=2,
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 32], dtype=mx.int32)
    q = mx.zeros((1, 4, 1, D), dtype=mx.float16)
    mx.eval(table, params, q)
    scale = 1.0 / math.sqrt(D)

    # Wrong stream count (4 kv8 streams fall back to dense check and fail dtype/width)
    with pytest.raises(ValueError, match="K and V streams must"):
        kq.sdpa_decode_gqa_pool(
            q,
            kq.KVPoolRef(slabs, [2], roffs[:4], table, P, streams[:4], params, 0, 1),
            scale,
        )

    # Wrong wire dtype / width / scale dtype / scale width / tokens_per_row
    bad_cases = [
        [kq.KVStream(2, D // 4, 1, mx.float16), *streams[1:]],
        [kq.KVStream(2, D // 4 + 1, 1, mx.uint32), *streams[1:]],
        [streams[0], kq.KVStream(2, D // 64, 1, mx.bfloat16), *streams[2:]],
        [streams[0], kq.KVStream(2, D // 64 + 1, 1, mx.float16), *streams[2:]],
        [kq.KVStream(2, D // 4, 2, mx.uint32), *streams[1:]],
    ]
    for bs in bad_cases:
        with pytest.raises(ValueError, match="kv8 streams"):
            kq.sdpa_decode_gqa_pool(
                q, kq.KVPoolRef(slabs, [2], roffs, table, P, bs, params, 0, 1), scale
            )

    # Wire region_offset misaligned (not 16-byte aligned) and scale misaligned (odd)
    bad_roffs_wire = [8, *roffs[1:]]
    with pytest.raises(ValueError, match="region_offset"):
        kq.sdpa_decode_gqa_pool(
            q,
            kq.KVPoolRef(slabs, [2], bad_roffs_wire, table, P, streams, params, 0, 1),
            scale,
        )
    bad_roffs_sc = [roffs[0], roffs[1] + 1, *roffs[2:]]
    with pytest.raises(ValueError, match="region_offset"):
        kq.sdpa_decode_gqa_pool(
            q,
            kq.KVPoolRef(slabs, [2], bad_roffs_sc, table, P, streams, params, 0, 1),
            scale,
        )

    # Slab offset misaligned (<16 bytes, e.g. 8 bytes) rejected eager and lazy
    big_slab = mx.zeros((slabs[0].nbytes + 16,), dtype=mx.uint8)
    mx.eval(big_slab)
    mis_slab = big_slab[8 : 8 + slabs[0].nbytes]
    mx.eval(mis_slab)
    with pytest.raises(ValueError, match="16 bytes"):
        kq.sdpa_decode_gqa_pool(
            q,
            kq.KVPoolRef([mis_slab], [2], roffs, table, P, streams, params, 0, 1),
            scale,
        )
    lazy_mis = (big_slab + mx.array(0, dtype=mx.uint8))[8 : 8 + slabs[0].nbytes]
    out_mis = kq.sdpa_decode_gqa_pool(
        q,
        kq.KVPoolRef([lazy_mis], [2], roffs, table, P, streams, params, 0, 1),
        scale,
    )
    with pytest.raises(ValueError, match="16 bytes"):
        mx.eval(out_mis)


# ---------------------------------------------------------------------------
# M5: 4-stream KVarN pool SDPA (sdpa_decode_gqa_kvarn_pool,
# sdpa_fa_verify_kvarn_pool) tests
# ---------------------------------------------------------------------------


def _make_kvarn_pool(
    *,
    extent_pages: list[int],
    pool_page_rows: int,
    n_kv_heads: int,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    table_rows: int,
    table_cols: int,
    region_pad: int = 0,
):
    """Allocate a multi-extent 4-stream KVarN pool."""
    assert pool_page_rows % 128 == 0
    sl = head_dim // 128
    rec_per_page = pool_page_rows // 128
    streams = [
        kq.KVStream(n_kv_heads, sl * 512 * k_bits, 128, mx.uint32),
        kq.KVStream(n_kv_heads, sl * 384, 128, mx.float16),
        kq.KVStream(n_kv_heads, sl * 512 * v_bits, 128, mx.uint32),
        kq.KVStream(n_kv_heads, sl * 384, 128, mx.float16),
    ]
    slabs: list[mx.array] = []
    region_offsets: list[int] = []
    for ep in extent_pages:
        recs = ep * rec_per_page
        cur = _align_up_bytes(region_pad, 16)
        for st in streams:
            align = 16 if st.dtype == mx.uint32 else 2
            cur = _align_up_bytes(cur, align)
            region_offsets.append(cur)
            cur += n_kv_heads * recs * st.width * st.dtype.size + region_pad
        slabs.append(mx.zeros((cur,), dtype=mx.uint8))
    table = mx.full((table_rows, table_cols), -1, dtype=mx.int32)
    mx.eval(*slabs, table)
    return slabs, region_offsets, streams, table


def _synth_kvarn_row(
    rng: np.random.Generator,
    n_kv_heads: int,
    row_len: int,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    sink_cap: int,
    target_dtype: mx.Dtype,
):
    """Synthesize one KVarN row (4 record arrays, fp16 stage_k/stage_v, and
    exact materialized float32 K/V [1, H, row_len, D]) in pure numpy so tests
    run identically on CPU and GPU."""
    sl = head_dim // 128
    sink_rows = min(row_len, sink_cap)
    n_recs = max(0, (row_len - sink_cap) // 128)
    rec_end = sink_rows + n_recs * 128
    live_len = row_len - rec_end

    stage_k = np.zeros((1, n_kv_heads, sink_cap + 128, head_dim), dtype=np.float16)
    stage_v = np.zeros((1, n_kv_heads, sink_cap + 128, head_dim), dtype=np.float16)
    if sink_rows > 0:
        stage_k[0, :, :sink_rows] = (
            rng.standard_normal((n_kv_heads, sink_rows, head_dim)) * 0.2
        ).astype(np.float16)
        stage_v[0, :, :sink_rows] = (
            rng.standard_normal((n_kv_heads, sink_rows, head_dim)) * 0.2
        ).astype(np.float16)
    if live_len > 0:
        stage_k[0, :, sink_cap : sink_cap + live_len] = (
            rng.standard_normal((n_kv_heads, live_len, head_dim)) * 0.2
        ).astype(np.float16)
        stage_v[0, :, sink_cap : sink_cap + live_len] = (
            rng.standard_normal((n_kv_heads, live_len, head_dim)) * 0.2
        ).astype(np.float16)

    ck = np.zeros((1, n_kv_heads, n_recs, sl * 512 * k_bits), dtype=np.uint32)
    ak = np.zeros((1, n_kv_heads, n_recs, sl * 384), dtype=np.float16)
    cv = np.zeros((1, n_kv_heads, n_recs, sl * 512 * v_bits), dtype=np.uint32)
    av = np.zeros((1, n_kv_heads, n_recs, sl * 384), dtype=np.float16)
    mat_k = np.zeros((1, n_kv_heads, row_len, head_dim), dtype=np.float32)
    mat_v = np.zeros((1, n_kv_heads, row_len, head_dim), dtype=np.float32)

    if sink_rows > 0:
        mat_k[0, :, :sink_rows] = stage_k[0, :, :sink_rows].astype(np.float32)
        mat_v[0, :, :sink_rows] = stage_v[0, :, :sink_rows].astype(np.float32)

    k_qmax = (1 << k_bits) - 1
    v_qmax = (1 << v_bits) - 1
    for h in range(n_kv_heads):
        for r in range(n_recs):
            for s in range(sl):
                kc = rng.integers(0, k_qmax + 1, size=(128, 128), dtype=np.uint8)
                ksc = rng.uniform(0.01, 0.05, size=(128,)).astype(np.float16)
                kzp = rng.uniform(-0.3, 0.1, size=(128,)).astype(np.float16)
                kot = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float16)
                kw_s = kref.codes_words(kref.pack_codes(kc, k_bits))
                ck[0, h, r, s * 512 * k_bits : (s + 1) * 512 * k_bits] = kw_s
                ak[0, h, r, s * 384 : (s + 1) * 384] = np.concatenate([ksc, kzp, kot])
                k_deq = kref.dequant_tile(
                    {"codes": kc, "scale_axis": ksc, "zp_axis": kzp, "other_axis": kot},
                    "k",
                )
                mat_k[
                    0,
                    h,
                    sink_rows + r * 128 : sink_rows + (r + 1) * 128,
                    s * 128 : (s + 1) * 128,
                ] = k_deq

                vc = rng.integers(0, v_qmax + 1, size=(128, 128), dtype=np.uint8)
                vsc = rng.uniform(0.01, 0.05, size=(128,)).astype(np.float16)
                vzp = rng.uniform(-0.3, 0.1, size=(128,)).astype(np.float16)
                vot = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float16)
                vw_s = kref.codes_words(kref.pack_codes(vc, v_bits))
                cv[0, h, r, s * 512 * v_bits : (s + 1) * 512 * v_bits] = vw_s
                av[0, h, r, s * 384 : (s + 1) * 384] = np.concatenate([vsc, vzp, vot])
                v_deq = kref.dequant_tile(
                    {"codes": vc, "scale_axis": vsc, "zp_axis": vzp, "other_axis": vot},
                    "v",
                )
                mat_v[
                    0,
                    h,
                    sink_rows + r * 128 : sink_rows + (r + 1) * 128,
                    s * 128 : (s + 1) * 128,
                ] = v_deq

    if live_len > 0:
        mat_k[0, :, rec_end:row_len] = stage_k[
            0, :, sink_cap : sink_cap + live_len
        ].astype(np.float32)
        mat_v[0, :, rec_end:row_len] = stage_v[
            0, :, sink_cap : sink_cap + live_len
        ].astype(np.float32)

    # Round materialized reference through target_dtype to match kernel staging.
    mk = mx.array(mat_k, dtype=target_dtype).astype(mx.float32)
    mv = mx.array(mat_v, dtype=target_dtype).astype(mx.float32)
    mx.eval(mk, mv)
    return (
        (mx.array(ck), mx.array(ak), mx.array(cv), mx.array(av)),
        mx.array(stage_k),
        mx.array(stage_v),
        np.array(mk),
        np.array(mv),
    )


def _scatter_kvarn_rows(
    slabs, extent_pages, roffs, streams, table, pool_page_rows, rows_4tuple, trows
):
    cur_slabs = slabs
    for four, trow in zip(rows_4tuple, trows, strict=True):
        if four[0].shape[2] == 0:
            continue
        p = mx.array([trow], dtype=mx.int32)
        mx.eval(p)
        ref = kq.KVPoolRef(
            cur_slabs,
            extent_pages,
            roffs,
            table,
            pool_page_rows,
            streams,
            p,
            0,
            -1,
        )
        cur_slabs = kq.kv_pool_scatter(ref, list(four), 0)
    mx.eval(*cur_slabs)
    return cur_slabs


def _ref_kvarn_decode_np(
    q_np,
    k_np,
    v_np,
    scale,
    *,
    sinks_np=None,
    starts=None,
    ends=None,
    tail_rows=0,
    full_visibility=False,
):
    B, n_q_heads, qL, D = q_np.shape
    n_kv_heads = k_np.shape[1]
    gqa = n_q_heads // n_kv_heads
    out = np.zeros((B, n_q_heads, qL, D), dtype=np.float32)
    lse = np.full((B, n_q_heads, qL), -np.inf, dtype=np.float32)
    for b in range(B):
        end = ends[b] if ends is not None else k_np.shape[2]
        body_end = max(0, end - tail_rows)
        start = max(0, starts[b]) if starts is not None else 0
        for qh in range(n_q_heads):
            kvh = qh // gqa
            for qi in range(qL):
                lim = (end - 1) if full_visibility else (end - qL + qi)
                hi = min(lim, body_end - 1)
                ks = list(range(start, hi + 1)) if hi >= start else []
                qv = q_np[b, qh, qi].astype(np.float32)
                scores = [
                    float(np.dot(qv, k_np[b, kvh, kg].astype(np.float32))) * scale
                    for kg in ks
                ]
                vals = [v_np[b, kvh, kg].astype(np.float32) for kg in ks]
                m = max(scores) if scores else -np.inf
                if sinks_np is not None:
                    m = max(m, float(sinks_np[qh]))
                if not np.isfinite(m):
                    continue
                ws = [math.exp(s - m) for s in scores]
                denom = sum(ws)
                if sinks_np is not None:
                    denom += math.exp(float(sinks_np[qh]) - m)
                acc = np.zeros((D,), dtype=np.float32)
                for w, vv in zip(ws, vals, strict=True):
                    acc += w * vv
                out[b, qh, qi] = acc / denom if denom > 0 else 0.0
                lse[b, qh, qi] = math.log(denom) + m if denom > 0 else -np.inf
    return out, lse


def _ref_kvarn_verify_np(
    q_np,
    k_np,
    v_np,
    scale,
    q_len,
    *,
    starts=None,
    ends=None,
    window=0,
    tail_rows=0,
    full_visibility=False,
):
    B, n_q_groups, n_rows, D = q_np.shape
    n_kv_heads = k_np.shape[1]
    q_chunks = n_q_groups // n_kv_heads
    out = np.zeros((B, n_q_groups, n_rows, D), dtype=np.float32)
    lse = np.full((B, n_q_groups, n_rows), -np.inf, dtype=np.float32)
    for b in range(B):
        Ne = ends[b] if ends is not None else k_np.shape[2]
        body_end = max(0, Ne - tail_rows)
        k_lo_base = max(0, starts[b]) if starts is not None else 0
        for qg in range(n_q_groups):
            kvh = qg // q_chunks
            for r in range(n_rows):
                q_pos = Ne - q_len + (r % q_len)
                lim = (Ne - 1) if full_visibility else q_pos
                lim_lo = max(k_lo_base, q_pos - window + 1) if window > 0 else k_lo_base
                hi = min(lim, body_end - 1)
                if hi < lim_lo:
                    continue
                qv = q_np[b, qg, r].astype(np.float32)
                scores = [
                    float(np.dot(qv, k_np[b, kvh, kg].astype(np.float32))) * scale
                    for kg in range(lim_lo, hi + 1)
                ]
                m = max(scores)
                ws = [math.exp(s - m) for s in scores]
                denom = sum(ws)
                acc = np.zeros((D,), dtype=np.float32)
                for w, kg in zip(ws, range(lim_lo, hi + 1), strict=True):
                    acc += w * v_np[b, kvh, kg].astype(np.float32)
                out[b, qg, r] = acc / denom
                lse[b, qg, r] = math.log(denom) + m
    return out, lse


@pytest.mark.parametrize(
    "head_dim,dtype,k_bits,v_bits,P,extent_pages,qL,tail_rows,full_vis,window",
    [
        # D=128, P=128, ext_class=1, asymmetric (2, 3), decode qL=1 + verify
        (128, mx.float16, 2, 3, 128, [6], 1, 0, False, 0),
        # D=128, P=256 (2 records/page), ext_class=4, (4, 5), qL=4, tail+full_vis
        (128, mx.bfloat16, 4, 5, 256, [2, 2, 2, 2], 4, 19, True, 0),
        # D=256, P=128, ext_class=16, asymmetric (6, 8), window + unaligned starts
        (256, mx.float16, 6, 8, 128, [1] * 10, 1, 0, False, 190),
        # D=512 (dsplit verify), P=128, ext_class=4, (8, 2), tail+full_vis
        (512, mx.float16, 8, 2, 128, [3, 3, 3], 1, 11, True, 160),
    ],
)
def test_sdpa_kvarn_pool_decode_and_verify_parity(
    head_dim, dtype, k_bits, v_bits, P, extent_pages, qL, tail_rows, full_vis, window
):
    """4-stream KVarN pool decode & verify parity across D=128/256/512,
    f16/bf16, all 6 bit widths, P=128/256, ragged sink-only / sink+live /
    sink+records+live batches, ext classes 1/4/16, starts (unaligned to BK),
    ends, sinks, window, tail_rows, full_visibility, and strided stage views."""
    rng = np.random.default_rng(
        11000 + head_dim + k_bits * 31 + v_bits * 7 + P + len(extent_pages)
    )
    B = 3
    n_kv_heads = 2
    gqa = 2
    sink_cap = 128
    # Row 0: sink-only (85 < 128, 0 pages)
    # Row 1: sink + live only (173, 0 sealed pages)
    # Row 2: sink + 3 sealed records + live (128 + 384 + 37 = 549)
    row_lens = [85, 173, 549]
    starts_list = [19, 13, 147]  # 147 is unaligned to BK=16/32 inside sealed record 0!
    pages_needed = [
        (max(0, (r - sink_cap) // 128) * 128 + P - 1) // P for r in row_lens
    ]
    table_cols = max(pages_needed) + 1
    scale = 1.0 / math.sqrt(head_dim)

    slabs, roffs, streams, _ = _make_kvarn_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=B,
        table_cols=table_cols,
        region_pad=16,
    )
    table = _assign_scattered_pages(
        rng, extent_pages, B, table_cols, pages_needed, sentinel_after_end=-1
    )

    rows_4 = []
    sk_list, sv_list = [], []
    mk_list, mv_list = [], []
    max_l = max(row_lens)
    for r in row_lens:
        four, sk, sv, mk, mv = _synth_kvarn_row(
            rng, n_kv_heads, r, head_dim, k_bits, v_bits, sink_cap, dtype
        )
        rows_4.append(four)
        sk_list.append(sk)
        sv_list.append(sv)
        pad = max_l - r
        if pad > 0:
            mk = np.pad(mk, ((0, 0), (0, 0), (0, pad), (0, 0)))
            mv = np.pad(mv, ((0, 0), (0, 0), (0, pad), (0, 0)))
        mk_list.append(mk[0])
        mv_list.append(mv[0])

    slabs = _scatter_kvarn_rows(
        slabs, extent_pages, roffs, streams, table, P, rows_4, [0, 1, 2]
    )
    stage_k = mx.concatenate(sk_list, axis=0)
    stage_v = mx.concatenate(sv_list, axis=0)
    # Also create a strided stage view (sliced from a wider row buffer) to test
    # zero-copy strided stage reads on GPU and strided indexing on CPU.
    stage_k_wide = mx.concatenate([stage_k, mx.zeros_like(stage_k)], axis=2)
    stage_v_wide = mx.concatenate([stage_v, mx.zeros_like(stage_v)], axis=2)
    stage_k_view = stage_k_wide[:, :, : sink_cap + 128, :]
    stage_v_view = stage_v_wide[:, :, : sink_cap + 128, :]

    k_np = np.stack(mk_list, axis=0)
    v_np = np.stack(mv_list, axis=0)

    q_dec = mx.array(
        rng.standard_normal((B, n_kv_heads * gqa, qL, head_dim)) * 0.2, dtype=dtype
    )
    q_len_ver = 4
    q_chunks = 2
    q_ver = mx.array(
        rng.standard_normal((B, n_kv_heads * q_chunks, gqa * q_len_ver, head_dim))
        * 0.2,
        dtype=dtype,
    )
    sinks = mx.array(rng.standard_normal((n_kv_heads * gqa,)) * 0.3, dtype=mx.float32)
    starts = mx.array(starts_list, dtype=mx.int32)
    ends = mx.array(row_lens, dtype=mx.int32)
    params = mx.array([0, 1, 2] + row_lens, dtype=mx.int32)
    mx.eval(
        stage_k,
        stage_v,
        stage_k_view,
        stage_v_view,
        q_dec,
        q_ver,
        sinks,
        starts,
        ends,
        params,
    )

    pool_p = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    pool_e = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, -1)

    # Decode (params lengths + strided stage view, and ends + contiguous stage)
    od_p, ld_p = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        pool_p,
        stage_k_view,
        stage_v_view,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=4,
        starts=starts,
        tail_rows=tail_rows,
        full_visibility=full_vis,
        return_lse=True,
    )
    od_e, ld_e = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        pool_e,
        stage_k,
        stage_v,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=4,
        starts=starts,
        ends=ends,
        tail_rows=tail_rows,
        full_visibility=full_vis,
        return_lse=True,
    )
    # Verify (params lengths + strided stage view, and ends + contiguous stage)
    ov_p, lv_p = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool_p,
        stage_k_view,
        stage_v_view,
        scale,
        q_len_ver,
        k_bits,
        v_bits,
        splits=4,
        starts=starts,
        window=window,
        tail_rows=tail_rows,
        full_visibility=full_vis,
        return_lse=True,
    )
    ov_e, lv_e = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool_e,
        stage_k,
        stage_v,
        scale,
        q_len_ver,
        k_bits,
        v_bits,
        splits=4,
        starts=starts,
        ends=ends,
        window=window,
        tail_rows=tail_rows,
        full_visibility=full_vis,
        return_lse=True,
    )
    mx.eval(od_p, ld_p, od_e, ld_e, ov_p, lv_p, ov_e, lv_e)

    ref_do, ref_dl = _ref_kvarn_decode_np(
        np.array(q_dec.astype(mx.float32)),
        k_np,
        v_np,
        scale,
        sinks_np=np.array(sinks),
        starts=starts_list,
        ends=row_lens,
        tail_rows=tail_rows,
        full_visibility=full_vis,
    )
    ref_vo, ref_vl = _ref_kvarn_verify_np(
        np.array(q_ver.astype(mx.float32)),
        k_np,
        v_np,
        scale,
        q_len_ver,
        starts=starts_list,
        ends=row_lens,
        window=window,
        tail_rows=tail_rows,
        full_visibility=full_vis,
    )
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert np.allclose(np.array(od_p.astype(mx.float32)), ref_do, atol=tol, rtol=tol)
    assert np.allclose(np.array(ld_p), ref_dl, atol=tol, rtol=tol)
    assert mx.array_equal(od_p, od_e)
    assert mx.array_equal(ld_p, ld_e)
    assert np.allclose(np.array(ov_p.astype(mx.float32)), ref_vo, atol=tol, rtol=tol)
    assert np.allclose(np.array(lv_p), ref_vl, atol=tol, rtol=tol)
    assert mx.array_equal(ov_p, ov_e)
    assert mx.array_equal(lv_p, lv_e)


@_REQUIRES_METAL
@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_sdpa_kvarn_pool_bit_exact_vs_non_pool_and_cpu_parity(head_dim):
    """On GPU, sdpa_decode_gqa_kvarn_pool and sdpa_fa_verify_kvarn_pool match
    non-pool sdpa_decode_gqa_kvarn / sdpa_fa_verify_kvarn bit-for-bit at the
    same splits/tile_c, and match stream=mx.cpu within float16 rounding."""
    rng = np.random.default_rng(11500 + head_dim)
    H = 2
    gqa = 2
    sl = head_dim // 128
    k_bits, v_bits = 6, 4
    sink_cap = 128
    N = sink_cap + 2 * 128 + 43  # 427 tokens (2 sealed records)
    P = 128
    extent_pages = [3, 3]
    scale = 1.0 / math.sqrt(head_dim)

    slabs, roffs, streams, _ = _make_kvarn_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=head_dim,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=1,
        table_cols=3,
    )
    table = mx.array([[_page_id(1, 2), _page_id(0, 1), -1]], dtype=mx.int32)
    params = mx.array([0, N], dtype=mx.int32)
    four, sk, sv, _, _ = _synth_kvarn_row(
        rng, H, N, head_dim, k_bits, v_bits, sink_cap, mx.float16
    )
    mx.eval(table, params, *four, sk, sv)
    slabs = _scatter_kvarn_rows(
        slabs, extent_pages, roffs, streams, table, P, [four], [0]
    )

    q_dec = mx.array(rng.standard_normal((1, H * gqa, 1, head_dim)) * 0.2, mx.float16)
    q_ver = mx.array(rng.standard_normal((1, H, gqa * 4, head_dim)) * 0.2, mx.float16)
    sinks = mx.array(rng.standard_normal((H * gqa,)) * 0.3, mx.float32)
    mx.eval(q_dec, q_ver, sinks)

    ck, ak_flat, cv, av_flat = four
    ak = ak_flat.reshape(1, H, 2, 3 * sl, 128)
    av = av_flat.reshape(1, H, 2, 3 * sl, 128)
    mx.eval(ak, av)

    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, 1)
    od_pool, ld_pool = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        pool,
        sk,
        sv,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=4,
        return_lse=True,
    )
    od_ref, ld_ref = kq.sdpa_decode_gqa_kvarn(
        q_dec,
        ck,
        ak,
        cv,
        av,
        sk,
        sv,
        N,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=4,
        return_lse=True,
    )
    od_cpu, ld_cpu = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        pool,
        sk,
        sv,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=4,
        return_lse=True,
        stream=mx.cpu,
    )

    ov_pool, lv_pool = kq.sdpa_fa_verify_kvarn_pool(
        q_ver, pool, sk, sv, scale, 4, k_bits, v_bits, splits=4, return_lse=True
    )
    ov_ref, lv_ref = kq.sdpa_fa_verify_kvarn(
        q_ver,
        ck,
        ak,
        cv,
        av,
        sk,
        sv,
        N,
        scale,
        k_bits,
        v_bits,
        4,
        splits=4,
        return_lse=True,
    )
    ov_cpu, lv_cpu = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool,
        sk,
        sv,
        scale,
        4,
        k_bits,
        v_bits,
        splits=4,
        return_lse=True,
        stream=mx.cpu,
    )
    mx.eval(
        od_pool,
        ld_pool,
        od_ref,
        ld_ref,
        od_cpu,
        ld_cpu,
        ov_pool,
        lv_pool,
        ov_ref,
        lv_ref,
        ov_cpu,
        lv_cpu,
    )
    # Bit-exact parity with non-pool KVarN kernels
    assert mx.array_equal(od_pool, od_ref)
    assert mx.array_equal(ld_pool, ld_ref)
    assert mx.array_equal(ov_pool, ov_ref)
    assert mx.array_equal(lv_pool, lv_ref)
    # GPU vs CPU parity
    assert np.allclose(
        np.array(od_pool.astype(mx.float32)),
        np.array(od_cpu.astype(mx.float32)),
        atol=3e-3,
        rtol=3e-3,
    )
    assert np.allclose(np.array(ld_pool), np.array(ld_cpu), atol=3e-3, rtol=3e-3)
    assert np.allclose(
        np.array(ov_pool.astype(mx.float32)),
        np.array(ov_cpu.astype(mx.float32)),
        atol=3e-3,
        rtol=3e-3,
    )
    assert np.allclose(np.array(lv_pool), np.array(lv_cpu), atol=3e-3, rtol=3e-3)


def test_sdpa_kvarn_pool_cap_boundary_max_kv_len_and_unmapped_nan():
    """Verify KVarN pool exact capacity boundary (sink_cap + C*P + 127 valid vs
    + 128 rejected/NaN), max_kv_len hard bound, unmapped record page NaN, and
    evicted prefix page skipped safely by starts/window."""
    rng = np.random.default_rng(11700)
    P = 128
    D = 128
    H = 2
    gqa = 2
    k_bits, v_bits = 4, 4
    sink_cap = 128
    # table_cols = 2 -> max sealed tokens = 256 -> cap_tok = 128 + 256 + 127 = 511
    C = 2
    cap_tok = sink_cap + C * P + 127
    scale = 1.0 / math.sqrt(D)

    slabs, roffs, streams, _ = _make_kvarn_pool(
        extent_pages=[4],
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=D,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=2,
        table_cols=C,
    )
    table = mx.array([[0, 1], [2, -1]], dtype=mx.int32)
    four0, sk0, sv0, mk0, mv0 = _synth_kvarn_row(
        rng, H, cap_tok, D, k_bits, v_bits, sink_cap, mx.float16
    )
    four1, sk1, sv1, mk1, mv1 = _synth_kvarn_row(
        rng, H, 260, D, k_bits, v_bits, sink_cap, mx.float16
    )
    mx.eval(table, *four0, *four1, sk0, sv0, sk1, sv1)
    slabs = _scatter_kvarn_rows(
        slabs, [4], roffs, streams, table, P, [four0, four1], [0, 1]
    )
    stage_k = mx.concatenate([sk0, sk1], axis=0)
    stage_v = mx.concatenate([sv0, sv1], axis=0)
    q_dec = mx.array(rng.standard_normal((2, H * gqa, 1, D)) * 0.2, mx.float16)
    q_ver = mx.array(rng.standard_normal((2, H, gqa * 4, D)) * 0.2, mx.float16)
    sinks = mx.array([0.2, -0.3, 0.1, 0.4], dtype=mx.float32)
    mx.eval(stage_k, stage_v, q_dec, q_ver, sinks)

    # 1) Exact cap_tok = 511 succeeds; cap_tok + 1 = 512 raises ValueError eagerly
    p_cap = mx.array([0, 1, cap_tok, 260], dtype=mx.int32)
    p_over_cap = mx.array([0, 1, cap_tok + 1, 260], dtype=mx.int32)
    mx.eval(p_cap, p_over_cap)
    od_cap, ld_cap = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        kq.KVPoolRef(slabs, [4], roffs, table, P, streams, p_cap, 0, 2),
        stage_k,
        stage_v,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=2,
        return_lse=True,
    )
    ov_cap, lv_cap = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        kq.KVPoolRef(slabs, [4], roffs, table, P, streams, p_cap, 0, 2),
        stage_k,
        stage_v,
        scale,
        4,
        k_bits,
        v_bits,
        splits=2,
        return_lse=True,
    )
    mx.eval(od_cap, ld_cap, ov_cap, lv_cap)
    assert np.all(np.isfinite(np.array(od_cap.astype(mx.float32))))
    assert np.all(np.isfinite(np.array(ov_cap.astype(mx.float32))))

    with pytest.raises(ValueError, match="capacity"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef(slabs, [4], roffs, table, P, streams, p_over_cap, 0, 2),
            stage_k,
            stage_v,
            scale,
            k_bits,
            v_bits,
        )
    with pytest.raises(ValueError, match="max_kv_len"):
        kq.sdpa_fa_verify_kvarn_pool(
            q_ver,
            kq.KVPoolRef(slabs, [4], roffs, table, P, streams, p_cap, 0, 2),
            stage_k,
            stage_v,
            scale,
            4,
            k_bits,
            v_bits,
            max_kv_len=cap_tok + 1,
        )

    # 2) Eager length > max_kv_len raises; lazy > max_kv_len -> NaN on that row only
    with pytest.raises(ValueError, match="exceeds max_kv_len"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef(slabs, [4], roffs, table, P, streams, p_cap, 0, 2),
            stage_k,
            stage_v,
            scale,
            k_bits,
            v_bits,
            max_kv_len=400,
        )
    lazy_oob = mx.array([0, 1, 401, 260], dtype=mx.int32) + mx.array(0, dtype=mx.int32)
    od_oob, ld_oob = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        kq.KVPoolRef(slabs, [4], roffs, table, P, streams, lazy_oob, 0, 2),
        stage_k,
        stage_v,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=2,
        return_lse=True,
        max_kv_len=400,
    )
    ov_oob, lv_oob = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        kq.KVPoolRef(slabs, [4], roffs, table, P, streams, lazy_oob, 0, 2),
        stage_k,
        stage_v,
        scale,
        4,
        k_bits,
        v_bits,
        splits=2,
        return_lse=True,
        max_kv_len=400,
    )
    mx.eval(od_oob, ld_oob, ov_oob, lv_oob)
    assert np.all(np.isnan(np.array(od_oob[0].astype(mx.float32))))
    assert np.all(np.isnan(np.array(ld_oob[0])))
    assert np.all(np.isfinite(np.array(od_oob[1].astype(mx.float32))))
    assert np.all(np.isnan(np.array(ov_oob[0].astype(mx.float32))))
    assert np.all(np.isnan(np.array(lv_oob[0])))
    assert np.all(np.isfinite(np.array(ov_oob[1].astype(mx.float32))))

    # 3) Unmapped record page on row 1 (len=390 -> 2 sealed records, col 1 == -1)
    #    Eager raises; lazy returns NaN on row 1 while row 0 stays exact.
    p_um = mx.array([0, 1, cap_tok, 390], dtype=mx.int32)
    mx.eval(p_um)
    with pytest.raises(ValueError, match="must be mapped"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef(slabs, [4], roffs, table, P, streams, p_um, 0, 2),
            stage_k,
            stage_v,
            scale,
            k_bits,
            v_bits,
        )
    lazy_tab = table + mx.array(0, dtype=mx.int32)
    od_um, ld_um = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        kq.KVPoolRef(slabs, [4], roffs, lazy_tab, P, streams, p_um, 0, 2),
        stage_k,
        stage_v,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=2,
        return_lse=True,
        max_kv_len=cap_tok,
    )
    ov_um, lv_um = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        kq.KVPoolRef(slabs, [4], roffs, lazy_tab, P, streams, p_um, 0, 2),
        stage_k,
        stage_v,
        scale,
        4,
        k_bits,
        v_bits,
        splits=2,
        return_lse=True,
        max_kv_len=cap_tok,
    )
    mx.eval(od_um, ld_um, ov_um, lv_um)
    assert mx.array_equal(od_um[0], od_cap[0])
    assert mx.array_equal(ld_um[0], ld_cap[0])
    assert np.all(np.isnan(np.array(od_um[1].astype(mx.float32))))
    assert np.all(np.isnan(np.array(ld_um[1])))
    assert mx.array_equal(ov_um[0], ov_cap[0])
    assert mx.array_equal(lv_um[0], lv_cap[0])
    assert np.all(np.isnan(np.array(ov_um[1].astype(mx.float32))))
    assert np.all(np.isnan(np.array(lv_um[1])))

    # 4) Evicted record page 0 skipped by starts=256 passes eager validation and
    #    matches reference without NaN.
    evict_tab = mx.array([[-1, 1], [2, -1]], dtype=mx.int32)
    starts_ev = mx.array([256, 0], dtype=mx.int32)
    mx.eval(evict_tab, starts_ev)
    od_ev, ld_ev = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        kq.KVPoolRef(slabs, [4], roffs, evict_tab, P, streams, p_cap, 0, 2),
        stage_k,
        stage_v,
        scale,
        k_bits,
        v_bits,
        sinks=sinks,
        splits=2,
        starts=starts_ev,
        return_lse=True,
    )
    mx.eval(od_ev, ld_ev)
    assert np.all(np.isfinite(np.array(od_ev.astype(mx.float32))))
    ref_ev_o, ref_ev_l = _ref_kvarn_decode_np(
        np.array(q_dec[:1].astype(mx.float32)),
        mk0,
        mv0,
        scale,
        sinks_np=np.array(sinks),
        starts=[256],
        ends=[cap_tok],
    )
    assert np.allclose(
        np.array(od_ev[:1].astype(mx.float32)), ref_ev_o, atol=4e-3, rtol=4e-3
    )
    assert np.allclose(np.array(ld_ev[:1]), ref_ev_l, atol=4e-3, rtol=4e-3)


@_REQUIRES_METAL
def test_sdpa_kvarn_pool_direct_replay():
    """Direct replay of sdpa_decode_gqa_kvarn_pool and sdpa_fa_verify_kvarn_pool
    across changing params lengths and table updates."""
    rng = np.random.default_rng(11800)
    P = 128
    D = 128
    H = 2
    gqa = 2
    k_bits, v_bits = 6, 4
    sink_cap = 128
    B = 2
    scale = 1.0 / math.sqrt(D)
    extent_pages = [4, 4]
    slabs, roffs, streams, _ = _make_kvarn_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=D,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=B,
        table_cols=3,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, 3, [3, 3])
    rows_4, sk_l, sv_l = [], [], []
    for _ in range(B):
        four, sk, sv, _, _ = _synth_kvarn_row(
            rng, H, 512, D, k_bits, v_bits, sink_cap, mx.float16
        )
        rows_4.append(four)
        sk_l.append(sk)
        sv_l.append(sv)
    slabs = _scatter_kvarn_rows(
        slabs, extent_pages, roffs, streams, table, P, rows_4, [0, 1]
    )
    sk = mx.concatenate(sk_l, axis=0)
    sv = mx.concatenate(sv_l, axis=0)
    q_dec = mx.array(rng.standard_normal((B, H * gqa, 1, D)) * 0.2, mx.float16)
    q_ver = mx.array(rng.standard_normal((B, H, gqa * 4, D)) * 0.2, mx.float16)
    params0 = mx.array([0, 1, 260, 390], dtype=mx.int32)
    mx.eval(sk, sv, q_dec, q_ver, params0)

    def g_dec(q_i, s0, s1, tab, p_i, stk, stv):
        pool = kq.KVPoolRef([s0, s1], extent_pages, roffs, tab, P, streams, p_i, 0, B)
        return [
            kq.sdpa_decode_gqa_kvarn_pool(
                q_i, pool, stk, stv, scale, k_bits, v_bits, splits=4, max_kv_len=520
            )
        ]

    def g_ver(q_i, s0, s1, tab, p_i, stk, stv):
        pool = kq.KVPoolRef([s0, s1], extent_pages, roffs, tab, P, streams, p_i, 0, B)
        return [
            kq.sdpa_fa_verify_kvarn_pool(
                q_i, pool, stk, stv, scale, 4, k_bits, v_bits, splits=4, max_kv_len=520
            )
        ]

    was = kq.env_cache(True)
    h_dec = h_ver = None
    try:
        ins_d = [q_dec, slabs[0], slabs[1], table, params0, sk, sv]
        ins_v = [q_ver, slabs[0], slabs[1], table, params0, sk, sv]
        h_dec = kq.fuse_graph(ins_d, g_dec(*ins_d), direct=True)
        h_ver = kq.fuse_graph(ins_v, g_ver(*ins_v), direct=True)

        lens_seq = [(260, 390), (275, 405), (384, 510), (140, 420), (500, 310)]
        for l0, l1 in lens_seq:
            p_step = mx.array([0, 1, l0, l1], dtype=mx.int32)
            mx.eval(p_step)
            yd = kq.fused_call(
                h_dec, [q_dec, slabs[0], slabs[1], table, p_step, sk, sv]
            )[0]
            yv = kq.fused_call(
                h_ver, [q_ver, slabs[0], slabs[1], table, p_step, sk, sv]
            )[0]
            rd = g_dec(q_dec, slabs[0], slabs[1], table, p_step, sk, sv)[0]
            rv = g_ver(q_ver, slabs[0], slabs[1], table, p_step, sk, sv)[0]
            mx.eval(yd, yv, rd, rv)
            assert mx.array_equal(yd, rd)
            assert mx.array_equal(yv, rv)

        info_d = kq.fused_direct_info(h_dec)
        info_v = kq.fused_direct_info(h_ver)
        assert info_d["state"] == "replay" and info_d["plain_runs"] == 0, info_d
        assert info_d["replays"] >= 3, info_d
        assert info_v["state"] == "replay" and info_v["plain_runs"] == 0, info_v
        assert info_v["replays"] >= 3, info_v
    finally:
        if h_dec is not None:
            kq.fuse_release(h_dec)
        if h_ver is not None:
            kq.fuse_release(h_ver)
        kq.env_cache(was)


def test_sdpa_kv8_and_kvarn_pool_cache_limit_zero():
    """Repeated kv8 and kvarn pool SDPA calls under mx.set_cache_limit(0)."""
    rng = np.random.default_rng(11900)
    old_limit = mx.set_cache_limit(0)
    try:
        # kv8
        P8, D, H = 32, 128, 2
        s8, r8, st8, _ = _make_kv8_pool(
            extent_pages=[2],
            pool_page_rows=P8,
            n_kv_heads=H,
            head_dim=D,
            dtype=mx.float16,
            table_rows=1,
            table_cols=2,
        )
        t8 = mx.array([[0, 1]], dtype=mx.int32)
        p8 = mx.array([0, 48], dtype=mx.int32)
        kf = mx.array(rng.standard_normal((1, H, 48, D)) * 0.2, mx.float16)
        vf = mx.array(rng.standard_normal((1, H, 48, D)) * 0.2, mx.float16)
        six = (
            *mx.quantize(kf, group_size=64, bits=8),
            *mx.quantize(vf, group_size=64, bits=8),
        )
        mx.eval(t8, p8, *six)
        s8 = _scatter_kv8_rows(s8, [2], r8, st8, t8, P8, [six], [0])
        q8 = mx.array(rng.standard_normal((1, H * 2, 1, D)) * 0.2, mx.float16)
        mx.eval(q8)
        pool8 = kq.KVPoolRef(s8, [2], r8, t8, P8, st8, p8, 0, 1)
        ref8 = kq.sdpa_decode_gqa_pool(q8, pool8, D**-0.5, splits=2)
        mx.eval(ref8)
        for _ in range(4):
            y8 = kq.sdpa_decode_gqa_pool(q8, pool8, D**-0.5, splits=2)
            mx.eval(y8)
            assert mx.array_equal(y8, ref8)

        # kvarn
        Pkv = 128
        skv, rkv, stkv, _ = _make_kvarn_pool(
            extent_pages=[2],
            pool_page_rows=Pkv,
            n_kv_heads=H,
            head_dim=D,
            k_bits=6,
            v_bits=4,
            table_rows=1,
            table_cols=2,
        )
        tkv = mx.array([[0, 1]], dtype=mx.int32)
        pkv = mx.array([0, 300], dtype=mx.int32)
        four, sk, sv, _, _ = _synth_kvarn_row(rng, H, 300, D, 6, 4, 128, mx.float16)
        mx.eval(tkv, pkv, *four, sk, sv)
        skv = _scatter_kvarn_rows(skv, [2], rkv, stkv, tkv, Pkv, [four], [0])
        qver = mx.array(rng.standard_normal((1, H, 8, D)) * 0.2, mx.float16)
        mx.eval(qver)
        poolkv = kq.KVPoolRef(skv, [2], rkv, tkv, Pkv, stkv, pkv, 0, 1)
        refd = kq.sdpa_decode_gqa_kvarn_pool(
            q8, poolkv, sk, sv, D**-0.5, 6, 4, splits=2
        )
        refv = kq.sdpa_fa_verify_kvarn_pool(
            qver, poolkv, sk, sv, D**-0.5, 4, 6, 4, splits=2
        )
        mx.eval(refd, refv)
        for _ in range(4):
            yd = kq.sdpa_decode_gqa_kvarn_pool(
                q8, poolkv, sk, sv, D**-0.5, 6, 4, splits=2
            )
            yv = kq.sdpa_fa_verify_kvarn_pool(
                qver, poolkv, sk, sv, D**-0.5, 4, 6, 4, splits=2
            )
            mx.eval(yd, yv)
            assert mx.array_equal(yd, refd)
            assert mx.array_equal(yv, refv)
    finally:
        mx.set_cache_limit(old_limit)


def test_sdpa_kvarn_pool_host_guards():
    """Every host guard on sdpa_decode_gqa_kvarn_pool and sdpa_fa_verify_kvarn_pool."""
    P = 128
    D = 128
    H = 2
    scale = 1.0 / math.sqrt(D)
    slabs, roffs, streams, _ = _make_kvarn_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=D,
        k_bits=6,
        v_bits=4,
        table_rows=1,
        table_cols=2,
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 260], dtype=mx.int32)
    sk = mx.zeros((1, H, 256, D), dtype=mx.float16)
    sv = mx.zeros((1, H, 256, D), dtype=mx.float16)
    q_dec = mx.zeros((1, 4, 1, D), dtype=mx.float16)
    q_ver = mx.zeros((1, H, 4, D), dtype=mx.float16)
    mx.eval(table, params, sk, sv, q_dec, q_ver)
    pool_ok = kq.KVPoolRef(slabs, [2], roffs, table, P, streams, params, 0, 1)

    # 1. Invalid k_bits / v_bits
    for kb, vb in [(1, 4), (7, 4), (6, 9)]:
        with pytest.raises(ValueError, match="k_bits/v_bits"):
            kq.sdpa_decode_gqa_kvarn_pool(q_dec, pool_ok, sk, sv, scale, kb, vb)
        with pytest.raises(ValueError, match="k_bits/v_bits"):
            kq.sdpa_fa_verify_kvarn_pool(q_ver, pool_ok, sk, sv, scale, 2, kb, vb)

    # 2. Unsupported head_dim=64 / bad q dtype / bad qL / bad n_rows
    with pytest.raises(ValueError, match="128, 256 or 512"):
        kq.sdpa_decode_gqa_kvarn_pool(
            mx.zeros((1, 4, 1, 64), mx.float16), pool_ok, sk, sv, scale, 6, 4
        )
    with pytest.raises(ValueError, match="128, 256 or 512"):
        kq.sdpa_fa_verify_kvarn_pool(
            mx.zeros((1, H, 4, 64), mx.float16), pool_ok, sk, sv, scale, 2, 6, 4
        )
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        kq.sdpa_decode_gqa_kvarn_pool(
            mx.zeros((1, 4, 1, D), mx.float32), pool_ok, sk, sv, scale, 6, 4
        )
    with pytest.raises(ValueError, match="query length"):
        kq.sdpa_decode_gqa_kvarn_pool(
            mx.zeros((1, 4, 5, D), mx.float16), pool_ok, sk, sv, scale, 6, 4
        )
    with pytest.raises(ValueError, match="folded rows"):
        kq.sdpa_fa_verify_kvarn_pool(
            mx.zeros((1, H, 5, D), mx.float16), pool_ok, sk, sv, scale, 2, 6, 4
        )

    # 3. Bad stage dtype / shape / rows (<256, not %128, K/V mismatch, wrong kv heads)
    with pytest.raises(ValueError, match="stage"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec, pool_ok, sk.astype(mx.bfloat16), sv, scale, 6, 4
        )
    with pytest.raises(ValueError, match="stage rows"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            pool_ok,
            mx.zeros((1, H, 128, D), mx.float16),
            mx.zeros((1, H, 128, D), mx.float16),
            scale,
            6,
            4,
        )
    with pytest.raises(ValueError, match="stage rows"):
        kq.sdpa_fa_verify_kvarn_pool(
            q_ver,
            pool_ok,
            mx.zeros((1, H, 300, D), mx.float16),
            mx.zeros((1, H, 300, D), mx.float16),
            scale,
            2,
            6,
            4,
        )
    with pytest.raises(ValueError, match="stage rows"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec, pool_ok, sk, mx.zeros((1, H, 384, D), mx.float16), scale, 6, 4
        )
    with pytest.raises(ValueError, match="stage kv heads"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            pool_ok,
            mx.zeros((1, H + 1, 256, D), mx.float16),
            mx.zeros((1, H + 1, 256, D), mx.float16),
            scale,
            6,
            4,
        )

    # 4. pool_page_rows not % 128 / wrong stream count / wrong stream width / tpr
    with pytest.raises(ValueError, match="multiple of 128"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef(slabs, [2], roffs, table, 64, streams, params, 0, 1),
            sk,
            sv,
            scale,
            6,
            4,
        )
    with pytest.raises(ValueError, match="exactly 4 streams"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef(slabs, [2], roffs[:2], table, P, streams[:2], params, 0, 1),
            sk,
            sv,
            scale,
            6,
            4,
        )
    bad_streams = [kq.KVStream(H, 512 * 4, 128, mx.uint32), *streams[1:]]
    with pytest.raises(ValueError, match="kvarn streams"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef(slabs, [2], roffs, table, P, bad_streams, params, 0, 1),
            sk,
            sv,
            scale,
            6,
            4,
        )

    # 5. tail_rows < 0 and full_visibility with tail_rows < q_len - 1
    with pytest.raises(ValueError, match="tail_rows"):
        kq.sdpa_decode_gqa_kvarn_pool(q_dec, pool_ok, sk, sv, scale, 6, 4, tail_rows=-1)
    with pytest.raises(ValueError, match="full_visibility"):
        kq.sdpa_decode_gqa_kvarn_pool(
            mx.zeros((1, 4, 4, D), mx.float16),
            pool_ok,
            sk,
            sv,
            scale,
            6,
            4,
            tail_rows=2,
            full_visibility=True,
        )
    with pytest.raises(ValueError, match="full_visibility"):
        kq.sdpa_fa_verify_kvarn_pool(
            q_ver, pool_ok, sk, sv, scale, 4, 6, 4, tail_rows=2, full_visibility=True
        )

    # 6. tile_c == 4 rejected at D=256 for kvarn (unlike dense/kv8)
    s256, r256, st256, _ = _make_kvarn_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=256,
        k_bits=6,
        v_bits=4,
        table_rows=1,
        table_cols=2,
    )
    with pytest.raises(ValueError, match="tile_c"):
        kq.sdpa_decode_gqa_kvarn_pool(
            mx.zeros((1, 4, 1, 256), mx.float16),
            kq.KVPoolRef(s256, [2], r256, table, P, st256, params, 0, 1),
            mx.zeros((1, H, 256, 256), mx.float16),
            mx.zeros((1, H, 256, 256), mx.float16),
            256**-0.5,
            6,
            4,
            tile_c=4,
        )

    # 7. Lazy lengths require max_kv_len > 0
    lazy_p = params + mx.array(0, dtype=mx.int32)
    with pytest.raises(ValueError, match="max_kv_len"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef(slabs, [2], roffs, table, P, streams, lazy_p, 0, 1),
            sk,
            sv,
            scale,
            6,
            4,
        )

    # 8. Misaligned slab (8 bytes, needs 16), eager and lazy, plus misaligned
    #    code/axes region offsets.
    big = mx.zeros((slabs[0].nbytes + 16,), dtype=mx.uint8)
    mx.eval(big)
    mis = big[8 : 8 + slabs[0].nbytes]
    mx.eval(mis)
    with pytest.raises(ValueError, match="16 bytes"):
        kq.sdpa_decode_gqa_kvarn_pool(
            q_dec,
            kq.KVPoolRef([mis], [2], roffs, table, P, streams, params, 0, 1),
            sk,
            sv,
            scale,
            6,
            4,
        )
    lazy_mis = (big + mx.array(0, dtype=mx.uint8))[8 : 8 + slabs[0].nbytes]
    out_mis_d = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        kq.KVPoolRef([lazy_mis], [2], roffs, table, P, streams, params, 0, 1),
        sk,
        sv,
        scale,
        6,
        4,
    )
    with pytest.raises(ValueError, match="16 bytes"):
        mx.eval(out_mis_d)
    lazy_mis_v = (big + mx.array(0, dtype=mx.uint8))[8 : 8 + slabs[0].nbytes]
    out_mis_v = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        kq.KVPoolRef([lazy_mis_v], [2], roffs, table, P, streams, params, 0, 1),
        sk,
        sv,
        scale,
        2,
        6,
        4,
    )
    with pytest.raises(ValueError, match="16 bytes"):
        mx.eval(out_mis_v)
    with pytest.raises(ValueError, match="region_offset"):
        kq.sdpa_fa_verify_kvarn_pool(
            q_ver,
            kq.KVPoolRef(slabs, [2], [8, *roffs[1:]], table, P, streams, params, 0, 1),
            sk,
            sv,
            scale,
            2,
            6,
            4,
        )
    with pytest.raises(ValueError, match="region_offset"):
        kq.sdpa_fa_verify_kvarn_pool(
            q_ver,
            kq.KVPoolRef(
                slabs,
                [2],
                [roffs[0], roffs[1] + 1, *roffs[2:]],
                table,
                P,
                streams,
                params,
                0,
                1,
            ),
            sk,
            sv,
            scale,
            2,
            6,
            4,
        )

    # 9. Empty page table [[-1, -1]] is ALLOWED when row_len < sink_cap + 128
    #    (no sealed records exist yet).
    empty_tab = mx.array([[-1, -1]], dtype=mx.int32)
    p_short = mx.array([0, 200], dtype=mx.int32)  # 128 sink + 72 live, 0 records
    mx.eval(empty_tab, p_short)
    out_s = kq.sdpa_decode_gqa_kvarn_pool(
        q_dec,
        kq.KVPoolRef(slabs, [2], roffs, empty_tab, P, streams, p_short, 0, 1),
        sk,
        sv,
        scale,
        6,
        4,
    )
    mx.eval(out_s)
    assert np.all(np.isfinite(np.array(out_s.astype(mx.float32))))


@pytest.mark.parametrize(
    "head_dim,q_len,n_rows",
    [
        (128, 8, 48),  # BQ = 48 (6 simdgroups / 192 threads)
        (128, 8, 64),  # BQ = 64 (8 simdgroups / 256 threads)
        (256, 16, 48),  # BQ = 48 at D = 256
        (256, 16, 64),  # BQ = 64 at D = 256
        (512, 32, 32),  # max q_len = 32 at D = 512 (dsplit)
    ],
)
def test_sdpa_fa_verify_kvarn_pool_bq48_bq64_and_large_qlen(head_dim, q_len, n_rows):
    """Exercise BQ=48, BQ=64, and D=512 max q_len=32 instantiations of
    sdpa_fa_verify_kvarn_pool, plus non-batch-contiguous stage views."""
    rng = np.random.default_rng(12100 + head_dim + q_len * 3 + n_rows)
    P = 128
    H = 2
    B = 2
    k_bits, v_bits = 4, 5
    sink_cap = 128
    row_lens = [310, 420]
    scale = 1.0 / math.sqrt(head_dim)
    extent_pages = [3, 3]
    slabs, roffs, streams, _ = _make_kvarn_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=head_dim,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=B,
        table_cols=3,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, 3, [2, 3])
    rows_4, sk_l, sv_l, mk_l, mv_l = [], [], [], [], []
    max_l = max(row_lens)
    for r in row_lens:
        four, sk, sv, mk, mv = _synth_kvarn_row(
            rng, H, r, head_dim, k_bits, v_bits, sink_cap, mx.float16
        )
        rows_4.append(four)
        sk_l.append(sk)
        sv_l.append(sv)
        if r < max_l:
            mk = np.pad(mk, ((0, 0), (0, 0), (0, max_l - r), (0, 0)))
            mv = np.pad(mv, ((0, 0), (0, 0), (0, max_l - r), (0, 0)))
        mk_l.append(mk[0])
        mv_l.append(mv[0])
    slabs = _scatter_kvarn_rows(
        slabs, extent_pages, roffs, streams, table, P, rows_4, [0, 1]
    )
    sk_c = mx.concatenate(sk_l, axis=0)
    sv_c = mx.concatenate(sv_l, axis=0)
    # Non-batch-contiguous stage (extra padded head along axis 1)
    sk_nb = mx.concatenate([sk_c, sk_c[:, :1]], axis=1)[:, :H]
    sv_nb = mx.concatenate([sv_c, sv_c[:, :1]], axis=1)[:, :H]
    q_ver = mx.array(
        rng.standard_normal((B, H, n_rows, head_dim)) * 0.2, dtype=mx.float16
    )
    params = mx.array([0, 1] + row_lens, dtype=mx.int32)
    mx.eval(sk_c, sv_c, sk_nb, sv_nb, q_ver, params)

    pool = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0, B)
    ov, lv = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool,
        sk_nb,
        sv_nb,
        scale,
        q_len,
        k_bits,
        v_bits,
        splits=4,
        return_lse=True,
    )
    mx.eval(ov, lv)
    ref_vo, ref_vl = _ref_kvarn_verify_np(
        np.array(q_ver.astype(mx.float32)),
        np.stack(mk_l, axis=0),
        np.stack(mv_l, axis=0),
        scale,
        q_len,
        ends=row_lens,
    )
    assert np.allclose(np.array(ov.astype(mx.float32)), ref_vo, atol=4e-3, rtol=4e-3)
    assert np.allclose(np.array(lv), ref_vl, atol=4e-3, rtol=4e-3)


def test_sdpa_kv8_and_kvarn_pool_zero_and_window_evict_boundaries():
    """Boundary cases for kv8 and kvarn pool SDPA: row_end == 0 / max_kv_len == 0
    (with and without sinks), starts >= body_end, row_end <= tail_rows, and
    evicted record page skipped by window in sdpa_fa_verify_kvarn_pool."""
    rng = np.random.default_rng(12200)
    D, H, gqa = 128, 2, 2
    scale = 1.0 / math.sqrt(D)
    sinks = mx.array([0.4, -0.5, 0.2, -0.1], dtype=mx.float32)

    # 1) kv8 row_end == 0 (max_kv_len == 0), with and without sinks
    P8 = 32
    s8, r8, st8, _ = _make_kv8_pool(
        extent_pages=[1],
        pool_page_rows=P8,
        n_kv_heads=H,
        head_dim=D,
        dtype=mx.float16,
        table_rows=1,
        table_cols=1,
    )
    t8 = mx.array([[-1]], dtype=mx.int32)
    p8 = mx.array([0, 0], dtype=mx.int32)
    q1 = mx.array(rng.standard_normal((1, H * gqa, 1, D)) * 0.2, mx.float16)
    mx.eval(t8, p8, q1, sinks)
    pool8_z = kq.KVPoolRef(s8, [1], r8, t8, P8, st8, p8, 0, 1)
    o8_ns, l8_ns = kq.sdpa_decode_gqa_pool(q1, pool8_z, scale, return_lse=True)
    o8_ws, l8_ws = kq.sdpa_decode_gqa_pool(
        q1, pool8_z, scale, sinks=sinks, return_lse=True
    )
    mx.eval(o8_ns, l8_ns, o8_ws, l8_ws)
    assert np.all(np.array(o8_ns.astype(mx.float32)) == 0.0)
    assert np.all(np.isneginf(np.array(l8_ns)))
    assert np.all(np.array(o8_ws.astype(mx.float32)) == 0.0)
    assert np.allclose(np.array(l8_ws).reshape(-1), np.array(sinks), atol=1e-4)

    # 2) kvarn row_end == 0, starts >= body_end, row_end <= tail_rows,
    #    and evicted record page skipped by window in sdpa_fa_verify_kvarn_pool.
    Pk = 128
    sink_cap = 128
    skv, rkv, stkv, _ = _make_kvarn_pool(
        extent_pages=[2],
        pool_page_rows=Pk,
        n_kv_heads=H,
        head_dim=D,
        k_bits=4,
        v_bits=4,
        table_rows=2,
        table_cols=2,
    )
    # Row 0: len=400 (sink 128 + rec0 evicted=-1 + rec1 mapped=0 + live 16)
    # Row 1: len=0
    t_seed = mx.array([[1, 0], [-1, -1]], dtype=mx.int32)
    four0, sk0, sv0, mk0, mv0 = _synth_kvarn_row(
        rng, H, 400, D, 4, 4, sink_cap, mx.float16
    )
    sk1 = mx.zeros_like(sk0)
    sv1 = mx.zeros_like(sv0)
    mx.eval(t_seed, *four0, sk0, sv0, sk1, sv1)
    skv = _scatter_kvarn_rows(skv, [2], rkv, stkv, t_seed, Pk, [four0], [0])
    stage_k = mx.concatenate([sk0, sk1], axis=0)
    stage_v = mx.concatenate([sv0, sv1], axis=0)

    # 2a) max_kv_len == 0 (all rows empty) with and without sinks
    t_empty = mx.array([[-1, -1], [-1, -1]], dtype=mx.int32)
    p_zero = mx.array([0, 1, 0, 0], dtype=mx.int32)
    q2_d = mx.array(rng.standard_normal((2, H * gqa, 1, D)) * 0.2, mx.float16)
    q2_v = mx.array(rng.standard_normal((2, H, gqa * 4, D)) * 0.2, mx.float16)
    mx.eval(t_empty, p_zero, stage_k, stage_v, q2_d, q2_v)
    pool_z = kq.KVPoolRef(skv, [2], rkv, t_empty, Pk, stkv, p_zero, 0, 2)
    od_z, ld_z = kq.sdpa_decode_gqa_kvarn_pool(
        q2_d, pool_z, stage_k, stage_v, scale, 4, 4, sinks=sinks, return_lse=True
    )
    ov_z, lv_z = kq.sdpa_fa_verify_kvarn_pool(
        q2_v, pool_z, stage_k, stage_v, scale, 4, 4, 4, return_lse=True
    )
    mx.eval(od_z, ld_z, ov_z, lv_z)
    assert np.all(np.array(od_z.astype(mx.float32)) == 0.0)
    assert np.allclose(np.array(ld_z)[0].reshape(-1), np.array(sinks), atol=1e-4)
    assert np.all(np.array(ov_z.astype(mx.float32)) == 0.0)
    assert np.all(np.isneginf(np.array(lv_z)))

    # 2b) Evicted rec 0 (-1) skipped by window=120 at len=400, q_len=4
    #     (k_win_min = 400 - 4 - 120 + 1 = 277 >= 256 -> only rec 1 mapped=0 active!)
    t_ev = mx.array([[-1, 0], [-1, -1]], dtype=mx.int32)
    p_ev = mx.array([0, 1, 400, 0], dtype=mx.int32)
    mx.eval(t_ev, p_ev)
    pool_ev = kq.KVPoolRef(skv, [2], rkv, t_ev, Pk, stkv, p_ev, 0, 2)
    ov_w, lv_w = kq.sdpa_fa_verify_kvarn_pool(
        q2_v,
        pool_ev,
        stage_k,
        stage_v,
        scale,
        4,
        4,
        4,
        splits=2,
        window=120,
        return_lse=True,
    )
    mx.eval(ov_w, lv_w)
    ref_w_o, ref_w_l = _ref_kvarn_verify_np(
        np.array(q2_v[:1].astype(mx.float32)),
        mk0,
        mv0,
        scale,
        4,
        ends=[400],
        window=120,
    )
    assert np.allclose(np.array(ov_w[:1].astype(mx.float32)), ref_w_o, atol=4e-3)
    assert np.allclose(np.array(lv_w[:1]), ref_w_l, atol=4e-3)
    assert np.all(np.array(ov_w[1].astype(mx.float32)) == 0.0)
    assert np.all(np.isneginf(np.array(lv_w[1])))

    # 2c) starts >= body_end (starts=[400, 0]) and row_end <= tail_rows (tail_rows=400)
    st_past = mx.array([400, 0], dtype=mx.int32)
    mx.eval(st_past)
    od_sp, ld_sp = kq.sdpa_decode_gqa_kvarn_pool(
        q2_d,
        pool_ev,
        stage_k,
        stage_v,
        scale,
        4,
        4,
        splits=2,
        starts=st_past,
        return_lse=True,
    )
    od_tl, ld_tl = kq.sdpa_decode_gqa_kvarn_pool(
        q2_d,
        pool_ev,
        stage_k,
        stage_v,
        scale,
        4,
        4,
        splits=2,
        tail_rows=400,
        return_lse=True,
    )
    ov_sp, lv_sp = kq.sdpa_fa_verify_kvarn_pool(
        q2_v,
        pool_ev,
        stage_k,
        stage_v,
        scale,
        4,
        4,
        4,
        splits=2,
        starts=st_past,
        return_lse=True,
    )
    ov_tl, lv_tl = kq.sdpa_fa_verify_kvarn_pool(
        q2_v,
        pool_ev,
        stage_k,
        stage_v,
        scale,
        4,
        4,
        4,
        splits=2,
        tail_rows=400,
        return_lse=True,
    )
    mx.eval(od_sp, ld_sp, od_tl, ld_tl, ov_sp, lv_sp, ov_tl, lv_tl)
    for o_arr, l_arr in [
        (od_sp, ld_sp),
        (od_tl, ld_tl),
        (ov_sp, lv_sp),
        (ov_tl, lv_tl),
    ]:
        assert np.all(np.array(o_arr.astype(mx.float32)) == 0.0)
        assert np.all(np.isneginf(np.array(l_arr)))


@_REQUIRES_METAL
def test_sdpa_pool_m5_direct_check_subprocess():
    """Run KQ_FUSED_DIRECT_CHECK=1 over 6-stream kv8 single-run moved-base
    replay, 6-stream kv8 pool replay, and 4-stream kvarn pool decode + verify
    replay in a child process (kq reads KQ_FUSED_DIRECT_CHECK once per process)."""
    script = """
import math, numpy as np, mlx.core as mx, mlx_kquant as kq
kq.env_cache(True)
# 1) 6-stream kv8 moved-base direct replay
H, GQA, D, P, L, cap, ep = 4, 2, 128, 32, 64, 128, 8
specs = [
    kq.KVStream(H, D // 4, 1, mx.uint32),
    kq.KVStream(H, D // 64, 1, mx.float16),
    kq.KVStream(H, D // 64, 1, mx.float16),
    kq.KVStream(H, D // 4, 1, mx.uint32),
    kq.KVStream(H, D // 64, 1, mx.float16),
    kq.KVStream(H, D // 64, 1, mx.float16),
]
roffs, cur = [], 0
for st in specs:
    cur = ((cur + 15) // 16) * 16
    roffs.append(cur)
    cur += H * ep * P * st.width * st.dtype.size
s0 = mx.zeros((cur,), dtype=mx.uint8)
s1 = mx.zeros((cur,), dtype=mx.uint8)
q = mx.ones((1, H * GQA, 1, D), dtype=mx.float16) * 0.1
p = mx.array([L], dtype=mx.int32)
xs = [mx.zeros((1, H, 1, st.width), st.dtype) for st in specs]
mx.eval(s0, s1, q, p, *xs)
def mk_views(s, bp):
    vs = [
        kq.kv_pool_view(s, ep, P, st, ro, bp * P, cap)
        for st, ro in zip(specs, roffs)
    ]
    mx.eval(*vs)
    return vs
def g6(v0, v1, v2, v3, v4, v5, x0, x1, x2, x3, x4, x5, p_i):
    o0 = kq.kv_append_strided(v0, x0, L, params=p_i, offset_slot=0)
    o1 = kq.kv_append_strided(v1, x1, L, params=p_i, offset_slot=0)
    o2 = kq.kv_append_strided(v2, x2, L, params=p_i, offset_slot=0)
    o3 = kq.kv_append_strided(v3, x3, L, params=p_i, offset_slot=0)
    o4 = kq.kv_append_strided(v4, x4, L, params=p_i, offset_slot=0)
    o5 = kq.kv_append_strided(v5, x5, L, params=p_i, offset_slot=0)
    y = kq.sdpa_decode_gqa(
        q,
        o0[:, :, :L+1, :],
        o3[:, :, :L+1, :],
        D**-0.5,
        k_scales=o1[:, :, :L+1, :],
        k_biases=o2[:, :, :L+1, :],
        v_scales=o4[:, :, :L+1, :],
        v_biases=o5[:, :, :L+1, :],
    )
    return [y, o0, o1, o2, o3, o4, o5]
vs0 = mk_views(s0, 0)
h6 = kq.fuse_graph(
    [*vs0, *xs, p],
    g6(*vs0, *xs, p),
    direct=True,
    params=12,
    param_ranges=[(0, 0, cap - 1)],
)
for _ in range(3):
    mx.eval(*kq.fused_call(h6, [*vs0, *xs, p]))
for s_i, bp in [(s0, 4), (s1, 0), (s1, 4)]:
    vs = mk_views(s_i, bp)
    mx.eval(*kq.fused_call(h6, [*vs, *xs, p]))
info6 = kq.fused_direct_info(h6)
assert info6["state"] == "replay" and info6["plain_runs"] == 0, info6
kq.fuse_release(h6)

# 2) 6-stream kv8 pool kv_pool_append + sdpa_decode_gqa_pool direct replay
tab8 = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
p8_0 = mx.array([0, 40, 41], dtype=mx.int32)
mx.eval(tab8, p8_0)
def gp8(qi, sl, tb, pi, x0, x1, x2, x3, x4, x5):
    ra = kq.KVPoolRef([sl], [ep], roffs, tb, P, specs, pi, 0, 1)
    so = kq.kv_pool_append(ra, [x0, x1, x2, x3, x4, x5])
    rs = kq.KVPoolRef(so, [ep], roffs, tb, P, specs, pi, 0, 2)
    y = kq.sdpa_decode_gqa_pool(qi, rs, D**-0.5, splits=2, max_kv_len=128)
    return [y, so[0]]
hp8 = kq.fuse_graph(
    [q, s0, tab8, p8_0, *xs],
    gp8(q, s0, tab8, p8_0, *xs),
    direct=True,
)
for ln in (40, 41, 42, 43, 44):
    pi = mx.array([0, ln, ln + 1], dtype=mx.int32)
    mx.eval(pi)
    mx.eval(*kq.fused_call(hp8, [q, s0, tab8, pi, *xs]))
infop8 = kq.fused_direct_info(hp8)
assert infop8["state"] == "replay" and infop8["plain_runs"] == 0, infop8
kq.fuse_release(hp8)

# 3) 4-stream kvarn pool decode + verify direct replay
Pk = 128
st_k = [
    kq.KVStream(H, 512 * 6, 128, mx.uint32),
    kq.KVStream(H, 384, 128, mx.float16),
    kq.KVStream(H, 512 * 4, 128, mx.uint32),
    kq.KVStream(H, 384, 128, mx.float16),
]
rk, ck = [], 0
for st in st_k:
    ck = ((ck + 15) // 16) * 16
    rk.append(ck)
    ck += H * 2 * st.width * st.dtype.size
sk0 = mx.zeros((ck,), dtype=mx.uint8)
tab = mx.array([[0, 1]], dtype=mx.int32)
pk = mx.array([0, 300], dtype=mx.int32)
stgk = mx.zeros((1, H, 256, D), dtype=mx.float16)
stgv = mx.zeros((1, H, 256, D), dtype=mx.float16)
qv = mx.ones((1, H, GQA * 4, D), dtype=mx.float16) * 0.1
mx.eval(sk0, tab, pk, stgk, stgv, qv)
def gk(qi, s, t, p_i, a, b):
    ref = kq.KVPoolRef([s], [2], rk, t, Pk, st_k, p_i, 0, 1)
    return [
        kq.sdpa_decode_gqa_kvarn_pool(
            qi, ref, a, b, D**-0.5, 6, 4, splits=2, max_kv_len=400
        )
    ]
def gkv(qi, s, t, p_i, a, b):
    ref = kq.KVPoolRef([s], [2], rk, t, Pk, st_k, p_i, 0, 1)
    return [
        kq.sdpa_fa_verify_kvarn_pool(
            qi, ref, a, b, D**-0.5, 4, 6, 4, splits=2, max_kv_len=400
        )
    ]
hk = kq.fuse_graph(
    [q, sk0, tab, pk, stgk, stgv],
    gk(q, sk0, tab, pk, stgk, stgv),
    direct=True,
)
hkv = kq.fuse_graph(
    [qv, sk0, tab, pk, stgk, stgv],
    gkv(qv, sk0, tab, pk, stgk, stgv),
    direct=True,
)
for l in (300, 300, 300, 350, 390):
    pl = mx.array([0, l], dtype=mx.int32)
    mx.eval(pl)
    mx.eval(*kq.fused_call(hk, [q, sk0, tab, pl, stgk, stgv]))
    mx.eval(*kq.fused_call(hkv, [qv, sk0, tab, pl, stgk, stgv]))
infok = kq.fused_direct_info(hk)
infokv = kq.fused_direct_info(hkv)
assert infok["state"] == "replay" and infok["plain_runs"] == 0, infok
assert infokv["state"] == "replay" and infokv["plain_runs"] == 0, infokv
kq.fuse_release(hk)
kq.fuse_release(hkv)
"""
    env = dict(os.environ, KQ_FUSED_DIRECT_CHECK="1")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@pytest.mark.parametrize("head_dim", [128, 512])
def test_sdpa_kvarn_pool_nan_poisoned_prefix_and_window(head_dim):
    """NaN (0xFFFF) in masked prefix/window slots of KVarN stage or sealed
    records must not poison attended output via 0.0f * NaN in decode, verify
    (standard and D=512 dsplit), or non-pool sdpa_decode_gqa_kvarn."""
    rng = np.random.default_rng(12300 + head_dim)
    P = 128
    H = 2
    gqa = 2
    sl = head_dim // 128
    k_bits, v_bits = 6, 4
    sink_cap = 128
    scale = 1.0 / math.sqrt(head_dim)
    extent_pages = [4, 4]
    # Row 0: sink-only (85), start=19 inside sink tile [0..32)
    # Row 1: sink+live (173), start=147 inside live tile [128..160)
    # Row 2: sink+3 recs+live (549), start=147 inside record 0 [128..256)
    row_lens = [85, 173, 549]
    starts_list = [19, 147, 147]
    pages_needed = [0, 0, 3]
    table_cols = 4

    slabs_clean, roffs, streams, _ = _make_kvarn_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=head_dim,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=3,
        table_cols=table_cols,
    )
    slabs_pois, _, _, _ = _make_kvarn_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=head_dim,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=3,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(rng, extent_pages, 3, table_cols, pages_needed)

    nan_h = np.uint16(0xFFFF).view(np.float16)
    rows_clean, rows_pois = [], []
    sk_clean_l, sv_clean_l, sk_pois_l, sv_pois_l = [], [], [], []
    for b, (rlen, st) in enumerate(zip(row_lens, starts_list, strict=True)):
        four, sk, sv, _, _ = _synth_kvarn_row(
            rng, H, rlen, head_dim, k_bits, v_bits, sink_cap, mx.float16
        )
        rows_clean.append(four)
        sk_clean_l.append(sk)
        sv_clean_l.append(sv)

        sk_np = np.array(sk).copy()
        sv_np = np.array(sv).copy()
        # Poison all stage tokens strictly below start[b].
        sink_poison = min(st, sink_cap)
        if sink_poison > 0:
            sk_np[0, :, :sink_poison, :] = nan_h
            sv_np[0, :, :sink_poison, :] = nan_h
        if b == 1:
            # Row 1 has no sealed records; tokens [128, st) sit at stage [128, st).
            live_poison = st - sink_cap
            sk_np[0, :, sink_cap : sink_cap + live_poison, :] = nan_h
            sv_np[0, :, sink_cap : sink_cap + live_poison, :] = nan_h
        sk_pois_l.append(mx.array(sk_np))
        sv_pois_l.append(mx.array(sv_np))

        if b == 2:
            # Poison record 0's per-token axes for tokens [128, 147) (indices 0..18).
            ck, ak, cv, av = four
            ak_np = np.array(ak).copy()
            av_np = np.array(av).copy()
            n_tok_p = st - sink_cap  # 19
            for s_i in range(sl):
                base = s_i * 384
                # K other_axis (+256) and V scale/zp (0, +128) are per-token.
                ak_np[0, :, 0, base + 256 : base + 256 + n_tok_p] = nan_h
                av_np[0, :, 0, base : base + n_tok_p] = nan_h
                av_np[0, :, 0, base + 128 : base + 128 + n_tok_p] = nan_h
            rows_pois.append((ck, mx.array(ak_np), cv, mx.array(av_np)))
        else:
            rows_pois.append(four)

    slabs_clean = _scatter_kvarn_rows(
        slabs_clean, extent_pages, roffs, streams, table, P, rows_clean, [0, 1, 2]
    )
    slabs_pois = _scatter_kvarn_rows(
        slabs_pois, extent_pages, roffs, streams, table, P, rows_pois, [0, 1, 2]
    )
    sk_clean = mx.concatenate(sk_clean_l, axis=0)
    sv_clean = mx.concatenate(sv_clean_l, axis=0)
    sk_pois = mx.concatenate(sk_pois_l, axis=0)
    sv_pois = mx.concatenate(sv_pois_l, axis=0)

    q_dec1 = mx.array(rng.standard_normal((3, H * gqa, 1, head_dim)) * 0.2, mx.float16)
    q_dec4 = mx.array(rng.standard_normal((3, H * gqa, 4, head_dim)) * 0.2, mx.float16)
    q_ver = mx.array(rng.standard_normal((3, H, gqa * 4, head_dim)) * 0.2, mx.float16)
    sinks = mx.array(rng.standard_normal((H * gqa,)) * 0.3, mx.float32)
    starts = mx.array(starts_list, dtype=mx.int32)
    params = mx.array([0, 1, 2] + row_lens, dtype=mx.int32)
    mx.eval(
        sk_clean,
        sv_clean,
        sk_pois,
        sv_pois,
        q_dec1,
        q_dec4,
        q_ver,
        sinks,
        starts,
        params,
    )

    pool_c = kq.KVPoolRef(
        slabs_clean, extent_pages, roffs, table, P, streams, params, 0, 3
    )
    pool_p = kq.KVPoolRef(
        slabs_pois, extent_pages, roffs, table, P, streams, params, 0, 3
    )

    # 1) Decode qL=1 and qL=4 with NaN-poisoned prefix before starts
    for q_d in (q_dec1, q_dec4):
        oc, lc = kq.sdpa_decode_gqa_kvarn_pool(
            q_d,
            pool_c,
            sk_clean,
            sv_clean,
            scale,
            k_bits,
            v_bits,
            sinks=sinks,
            splits=4,
            starts=starts,
            return_lse=True,
        )
        op, lp = kq.sdpa_decode_gqa_kvarn_pool(
            q_d,
            pool_p,
            sk_pois,
            sv_pois,
            scale,
            k_bits,
            v_bits,
            sinks=sinks,
            splits=4,
            starts=starts,
            return_lse=True,
        )
        mx.eval(oc, lc, op, lp)
        assert np.all(np.isfinite(np.array(op.astype(mx.float32))))
        assert np.all(np.isfinite(np.array(lp)))
        assert mx.array_equal(op, oc)
        assert mx.array_equal(lp, lc)

    # 2) Verify (standard D=128 and dsplit D=512) with NaN-poisoned prefix before starts
    vc, vlc = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool_c,
        sk_clean,
        sv_clean,
        scale,
        4,
        k_bits,
        v_bits,
        splits=4,
        starts=starts,
        return_lse=True,
    )
    vp, vlp = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool_p,
        sk_pois,
        sv_pois,
        scale,
        4,
        k_bits,
        v_bits,
        splits=4,
        starts=starts,
        return_lse=True,
    )
    mx.eval(vc, vlc, vp, vlp)
    assert np.all(np.isfinite(np.array(vp.astype(mx.float32))))
    assert np.all(np.isfinite(np.array(vlp)))
    assert mx.array_equal(vp, vc)
    assert mx.array_equal(vlp, vlc)

    # 3) Verify with sliding window=190 on row 2 (len=549, q_len=4 ->
    #    k_win_min = 549 - 4 - 190 + 1 = 356, unaligned inside record 1 [256..384)):
    #    poison all of record 0 AND tokens [256..355] (0..99) of record 1 with NaN.
    ck2, ak2, cv2, av2 = rows_clean[2]
    ak2_w = np.array(ak2).copy()
    av2_w = np.array(av2).copy()
    ak2_w[0, :, 0, :] = nan_h
    av2_w[0, :, 0, :] = nan_h
    for s_i in range(sl):
        base = s_i * 384
        ak2_w[0, :, 1, base + 256 : base + 256 + 100] = nan_h
        av2_w[0, :, 1, base : base + 100] = nan_h
        av2_w[0, :, 1, base + 128 : base + 128 + 100] = nan_h
    slabs_win, _, _, _ = _make_kvarn_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        n_kv_heads=H,
        head_dim=head_dim,
        k_bits=k_bits,
        v_bits=v_bits,
        table_rows=3,
        table_cols=table_cols,
    )
    slabs_win = _scatter_kvarn_rows(
        slabs_win,
        extent_pages,
        roffs,
        streams,
        table,
        P,
        [rows_clean[0], rows_clean[1], (ck2, mx.array(ak2_w), cv2, mx.array(av2_w))],
        [0, 1, 2],
    )
    pool_w = kq.KVPoolRef(
        slabs_win, extent_pages, roffs, table, P, streams, params, 0, 3
    )
    vw_c, vwl_c = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool_c,
        sk_clean,
        sv_clean,
        scale,
        4,
        k_bits,
        v_bits,
        splits=4,
        window=190,
        return_lse=True,
    )
    vw_p, vwl_p = kq.sdpa_fa_verify_kvarn_pool(
        q_ver,
        pool_w,
        sk_pois,
        sv_pois,
        scale,
        4,
        k_bits,
        v_bits,
        splits=4,
        window=190,
        return_lse=True,
    )
    mx.eval(vw_c, vwl_c, vw_p, vwl_p)
    assert np.all(np.isfinite(np.array(vw_p[2].astype(mx.float32))))
    assert np.all(np.isfinite(np.array(vwl_p[2])))
    assert mx.array_equal(vw_p[2], vw_c[2])
    assert mx.array_equal(vwl_p[2], vwl_c[2])

    # 4) Non-pool sdpa_decode_gqa_kvarn (Metal-only) with NaN-poisoned prefix
    if _HAS_METAL:
        ck2_c, ak2_c, cv2_c, av2_c = rows_clean[2]
        ck2_p, ak2_p, cv2_p, av2_p = rows_pois[2]
        st_np = mx.array([147], dtype=mx.int32)
        mx.eval(st_np)
        yn_c, ln_c = kq.sdpa_decode_gqa_kvarn(
            q_dec1[2:3],
            ck2_c,
            ak2_c.reshape(1, H, 3, 3 * sl, 128),
            cv2_c,
            av2_c.reshape(1, H, 3, 3 * sl, 128),
            sk_clean[2:3],
            sv_clean[2:3],
            549,
            scale,
            k_bits,
            v_bits,
            sinks=sinks,
            splits=4,
            starts=st_np,
            return_lse=True,
        )
        yn_p, ln_p = kq.sdpa_decode_gqa_kvarn(
            q_dec1[2:3],
            ck2_p,
            ak2_p.reshape(1, H, 3, 3 * sl, 128),
            cv2_p,
            av2_p.reshape(1, H, 3, 3 * sl, 128),
            sk_pois[2:3],
            sv_pois[2:3],
            549,
            scale,
            k_bits,
            v_bits,
            sinks=sinks,
            splits=4,
            starts=st_np,
            return_lse=True,
        )
        mx.eval(yn_c, ln_c, yn_p, ln_p)
        assert np.all(np.isfinite(np.array(yn_p.astype(mx.float32))))
        assert mx.array_equal(yn_p, yn_c)
        assert mx.array_equal(ln_p, ln_c)


def test_sdpa_m5_edge_cases_and_extra_guards():
    """Additional M5 edge cases and host guards:
    - kv8 row_end == 0 at qL=4, starts >= row_end, lazy raw_end < 0
    - kvarn lazy raw_end < 0, D=512 dsplit row_len_oob, qL=4 at D=256 and D=512
    - full_visibility=True exact boundary tail_rows == q_len - 1
    - remaining sdpa_fa_verify_kvarn_pool host guards
    """
    rng = np.random.default_rng(12400)
    H, gqa = 2, 2

    # 1) kv8: row_end == 0 at qL=4, starts >= row_end, lazy raw_end < 0
    P8, D8 = 32, 128
    scale8 = D8**-0.5
    s8, r8, st8, _ = _make_kv8_pool(
        extent_pages=[2],
        pool_page_rows=P8,
        n_kv_heads=H,
        head_dim=D8,
        dtype=mx.float16,
        table_rows=2,
        table_cols=2,
    )
    t8 = mx.array([[0, 1], [-1, -1]], dtype=mx.int32)
    kf8 = mx.array(rng.standard_normal((1, H, 48, D8)) * 0.2, mx.float16)
    vf8 = mx.array(rng.standard_normal((1, H, 48, D8)) * 0.2, mx.float16)
    six8 = (
        *mx.quantize(kf8, group_size=64, bits=8),
        *mx.quantize(vf8, group_size=64, bits=8),
    )
    mx.eval(t8, *six8)
    s8 = _scatter_kv8_rows(s8, [2], r8, st8, t8, P8, [six8], [0])
    q8_4 = mx.array(rng.standard_normal((2, H * gqa, 4, D8)) * 0.2, mx.float16)
    sinks8 = mx.array([0.3, -0.2, 0.1, -0.4], dtype=mx.float32)
    p8_0 = mx.array([0, 1, 0, 0], dtype=mx.int32)
    p8_ok = mx.array([0, 1, 48, 0], dtype=mx.int32)
    st_ge = mx.array([48, 60], dtype=mx.int32)
    mx.eval(q8_4, sinks8, p8_0, p8_ok, st_ge)

    # kv8 row_end == 0 at qL=4 (without and with sinks)
    pool8_0 = kq.KVPoolRef(s8, [2], r8, t8, P8, st8, p8_0, 0, 2)
    o_ns, l_ns = kq.sdpa_decode_gqa_pool(q8_4, pool8_0, scale8, return_lse=True)
    o_ws, l_ws = kq.sdpa_decode_gqa_pool(
        q8_4, pool8_0, scale8, sinks=sinks8, return_lse=True
    )
    mx.eval(o_ns, l_ns, o_ws, l_ws)
    assert np.all(np.array(o_ns.astype(mx.float32)) == 0.0)
    assert np.all(np.isneginf(np.array(l_ns)))
    assert np.all(np.array(o_ws.astype(mx.float32)) == 0.0)
    assert np.allclose(
        np.array(l_ws),
        np.broadcast_to(np.array(sinks8)[None, :, None], (2, H * gqa, 4)),
        atol=1e-4,
    )

    # kv8 starts >= row_end (equal and strictly greater)
    pool8_ok = kq.KVPoolRef(s8, [2], r8, t8, P8, st8, p8_ok, 0, 2)
    o_ge, l_ge = kq.sdpa_decode_gqa_pool(
        q8_4, pool8_ok, scale8, splits=2, starts=st_ge, return_lse=True
    )
    mx.eval(o_ge, l_ge)
    assert np.all(np.array(o_ge.astype(mx.float32)) == 0.0)
    assert np.all(np.isneginf(np.array(l_ge)))

    # kv8 lazy negative raw_end < 0 -> NaN on row 1, finite on row 0
    lazy_neg8 = mx.array([0, 1, 48, -5], dtype=mx.int32) + mx.array(0, dtype=mx.int32)
    o_neg8, l_neg8 = kq.sdpa_decode_gqa_pool(
        q8_4[:, :, :1, :],
        kq.KVPoolRef(s8, [2], r8, t8, P8, st8, lazy_neg8, 0, 2),
        scale8,
        sinks=sinks8,
        splits=2,
        return_lse=True,
        max_kv_len=64,
    )
    mx.eval(o_neg8, l_neg8)
    assert np.all(np.isfinite(np.array(o_neg8[0].astype(mx.float32))))
    assert np.all(np.isnan(np.array(o_neg8[1].astype(mx.float32))))
    assert np.all(np.isnan(np.array(l_neg8[1])))

    # 2) kvarn qL=4 at D=256 and D=512 + exact full_visibility boundary
    #    (tail_rows == q_len - 1) + D=512 dsplit lazy row_len_oob & raw_end < 0
    Pk = 128
    sink_cap = 128
    for D in (256, 512):
        sc = D**-0.5
        skv, rkv, stkv, _ = _make_kvarn_pool(
            extent_pages=[3],
            pool_page_rows=Pk,
            n_kv_heads=H,
            head_dim=D,
            k_bits=4,
            v_bits=4,
            table_rows=2,
            table_cols=2,
        )
        tkv = mx.array([[0, 1], [2, -1]], dtype=mx.int32)
        four0, sk0, sv0, mk0, mv0 = _synth_kvarn_row(
            rng, H, 300, D, 4, 4, sink_cap, mx.float16
        )
        four1, sk1, sv1, mk1, mv1 = _synth_kvarn_row(
            rng, H, 260, D, 4, 4, sink_cap, mx.float16
        )
        mx.eval(tkv, *four0, *four1, sk0, sv0, sk1, sv1)
        skv = _scatter_kvarn_rows(skv, [3], rkv, stkv, tkv, Pk, [four0, four1], [0, 1])
        stk = mx.concatenate([sk0, sk1], axis=0)
        stv = mx.concatenate([sv0, sv1], axis=0)
        qd4 = mx.array(rng.standard_normal((2, H * gqa, 4, D)) * 0.2, mx.float16)
        qv4 = mx.array(rng.standard_normal((2, H, gqa * 4, D)) * 0.2, mx.float16)
        pkv = mx.array([0, 1, 300, 260], dtype=mx.int32)
        mx.eval(stk, stv, qd4, qv4, pkv)
        poolkv = kq.KVPoolRef(skv, [3], rkv, tkv, Pk, stkv, pkv, 0, 2)

        # Decode qL=4 with exact full_visibility boundary tail_rows == qL - 1 == 3
        od4, ld4 = kq.sdpa_decode_gqa_kvarn_pool(
            qd4,
            poolkv,
            stk,
            stv,
            sc,
            4,
            4,
            splits=2,
            tail_rows=3,
            full_visibility=True,
            return_lse=True,
        )
        # Verify q_len=4 with exact full_visibility boundary tail_rows == 3
        ov4, lv4 = kq.sdpa_fa_verify_kvarn_pool(
            qv4,
            poolkv,
            stk,
            stv,
            sc,
            4,
            4,
            4,
            splits=2,
            tail_rows=3,
            full_visibility=True,
            return_lse=True,
        )
        mx.eval(od4, ld4, ov4, lv4)
        mk1_p = np.pad(mk1, ((0, 0), (0, 0), (0, 40), (0, 0)))
        mv1_p = np.pad(mv1, ((0, 0), (0, 0), (0, 40), (0, 0)))
        k_np = np.concatenate([mk0, mk1_p], axis=0)
        v_np = np.concatenate([mv0, mv1_p], axis=0)
        rdo, rdl = _ref_kvarn_decode_np(
            np.array(qd4.astype(mx.float32)),
            k_np,
            v_np,
            sc,
            ends=[300, 260],
            tail_rows=3,
            full_visibility=True,
        )
        rvo, rvl = _ref_kvarn_verify_np(
            np.array(qv4.astype(mx.float32)),
            k_np,
            v_np,
            sc,
            4,
            ends=[300, 260],
            tail_rows=3,
            full_visibility=True,
        )
        assert np.allclose(np.array(od4.astype(mx.float32)), rdo, atol=4e-3, rtol=4e-3)
        assert np.allclose(np.array(ld4), rdl, atol=4e-3, rtol=4e-3)
        assert np.allclose(np.array(ov4.astype(mx.float32)), rvo, atol=4e-3, rtol=4e-3)
        assert np.allclose(np.array(lv4), rvl, atol=4e-3, rtol=4e-3)

        if D == 512:
            # D=512 dsplit lazy row_len_oob (raw_end > max_kv_len) and raw_end < 0
            for bad_row1 in (301, -7):
                lazy_p = mx.array([0, 1, 300, bad_row1], dtype=mx.int32) + mx.array(
                    0, dtype=mx.int32
                )
                pool_bad = kq.KVPoolRef(skv, [3], rkv, tkv, Pk, stkv, lazy_p, 0, 2)
                od_b, ld_b = kq.sdpa_decode_gqa_kvarn_pool(
                    qd4[:, :, :1, :],
                    pool_bad,
                    stk,
                    stv,
                    sc,
                    4,
                    4,
                    splits=2,
                    return_lse=True,
                    max_kv_len=300,
                )
                ov_b, lv_b = kq.sdpa_fa_verify_kvarn_pool(
                    qv4,
                    pool_bad,
                    stk,
                    stv,
                    sc,
                    4,
                    4,
                    4,
                    splits=2,
                    return_lse=True,
                    max_kv_len=300,
                )
                mx.eval(od_b, ld_b, ov_b, lv_b)
                assert np.all(np.isfinite(np.array(od_b[0].astype(mx.float32))))
                assert np.all(np.isnan(np.array(od_b[1].astype(mx.float32))))
                assert np.all(np.isnan(np.array(ld_b[1])))
                assert np.all(np.isfinite(np.array(ov_b[0].astype(mx.float32))))
                assert np.all(np.isnan(np.array(ov_b[1].astype(mx.float32))))
                assert np.all(np.isnan(np.array(lv_b[1])))

            # q_len > 32 rejected at D=512
            with pytest.raises(ValueError, match="q_len"):
                kq.sdpa_fa_verify_kvarn_pool(
                    mx.zeros((2, H, 33, 512), mx.float16),
                    poolkv,
                    stk,
                    stv,
                    sc,
                    33,
                    4,
                    4,
                )

    # 3) Remaining sdpa_fa_verify_kvarn_pool host guards (D=128)
    s128, r128, st128, _ = _make_kvarn_pool(
        extent_pages=[2],
        pool_page_rows=Pk,
        n_kv_heads=H,
        head_dim=128,
        k_bits=6,
        v_bits=4,
        table_rows=1,
        table_cols=2,
    )
    t128 = mx.array([[0, 1]], dtype=mx.int32)
    p128 = mx.array([0, 260], dtype=mx.int32)
    sk128 = mx.zeros((1, H, 256, 128), mx.float16)
    sv128 = mx.zeros((1, H, 256, 128), mx.float16)
    qv128 = mx.zeros((1, H, 4, 128), mx.float16)
    mx.eval(t128, p128, sk128, sv128, qv128)
    pool128 = kq.KVPoolRef(s128, [2], r128, t128, Pk, st128, p128, 0, 1)

    with pytest.raises(ValueError, match="window"):
        kq.sdpa_fa_verify_kvarn_pool(
            qv128, pool128, sk128, sv128, 128**-0.5, 2, 6, 4, window=-1
        )
    with pytest.raises(ValueError, match="q_len"):
        kq.sdpa_fa_verify_kvarn_pool(
            mx.zeros((1, H, 65, 128), mx.float16),
            pool128,
            sk128,
            sv128,
            128**-0.5,
            65,
            6,
            4,
        )
    for bad_bound in [
        mx.zeros((1,), mx.float32),
        mx.zeros((1, 1), mx.int32),
        mx.zeros((2,), mx.int32),
    ]:
        with pytest.raises(ValueError, match="starts and ends"):
            kq.sdpa_fa_verify_kvarn_pool(
                qv128, pool128, sk128, sv128, 128**-0.5, 2, 6, 4, starts=bad_bound
            )
        with pytest.raises(ValueError, match="starts and ends"):
            kq.sdpa_fa_verify_kvarn_pool(
                qv128, pool128, sk128, sv128, 128**-0.5, 2, 6, 4, ends=bad_bound
            )
    with pytest.raises(ValueError, match="stage"):
        kq.sdpa_fa_verify_kvarn_pool(
            qv128,
            pool128,
            mx.zeros((2, H, 256, 128), mx.float16),
            mx.zeros((2, H, 256, 128), mx.float16),
            128**-0.5,
            2,
            6,
            4,
        )
    bad_tpr_streams = [
        kq.KVStream(H, 512 * 6, 64, mx.uint32),
        *st128[1:],
    ]
    with pytest.raises(ValueError, match="kvarn streams"):
        kq.sdpa_fa_verify_kvarn_pool(
            qv128,
            kq.KVPoolRef(s128, [2], r128, t128, Pk, bad_tpr_streams, p128, 0, 1),
            sk128,
            sv128,
            128**-0.5,
            2,
            6,
            4,
        )
    # Misaligned codes_v (stream 2, needs 16B) and axes_v (stream 3, needs 2B)
    with pytest.raises(ValueError, match="region_offset"):
        kq.sdpa_fa_verify_kvarn_pool(
            qv128,
            kq.KVPoolRef(
                s128,
                [2],
                [r128[0], r128[1], r128[2] + 8, r128[3]],
                t128,
                Pk,
                st128,
                p128,
                0,
                1,
            ),
            sk128,
            sv128,
            128**-0.5,
            2,
            6,
            4,
        )
    with pytest.raises(ValueError, match="region_offset"):
        kq.sdpa_fa_verify_kvarn_pool(
            qv128,
            kq.KVPoolRef(
                s128,
                [2],
                [r128[0], r128[1], r128[2], r128[3] + 1],
                t128,
                Pk,
                st128,
                p128,
                0,
                1,
            ),
            sk128,
            sv128,
            128**-0.5,
            2,
            6,
            4,
        )


def test_sdpa_pool_zero_q_heads_guard():
    """n_q_heads == 0 must raise ValueError on sdpa_decode_gqa_pool and
    sdpa_decode_gqa_kvarn_pool instead of dividing by zero or dispatching empty."""
    dtype = mx.float16
    D = 128
    P = 64
    slabs, roffs, streams, table = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=2,
        head_dim=D,
        dtype=dtype,
        table_rows=1,
        table_cols=2,
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 32], dtype=mx.int32)
    q0 = mx.zeros((1, 0, 1, D), dtype=dtype)
    mx.eval(table, params, q0)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, P, streams, params, 0, 1)
    with pytest.raises(ValueError, match="n_q_heads"):
        kq.sdpa_decode_gqa_pool(q0, pool, 1.0 / math.sqrt(D))

    # KVarN decode pool n_q_heads == 0 guard (valid D=128 k4/v4 stream widths).
    Pk = 128
    st_k = [
        kq.KVStream(2, 512 * 4, 128, mx.uint32),
        kq.KVStream(2, 384, 128, mx.float16),
        kq.KVStream(2, 512 * 4, 128, mx.uint32),
        kq.KVStream(2, 384, 128, mx.float16),
    ]
    rbytes = [2 * 2 * (Pk // s.tokens_per_row) * s.width * s.dtype.size for s in st_k]
    off = 0
    roffs_k = []
    for rb in rbytes:
        roffs_k.append(off)
        off += ((rb + 15) // 16) * 16
    slab_k = mx.zeros((off,), dtype=mx.uint8)
    sk = mx.zeros((1, 2, 256, D), dtype=mx.float16)
    sv = mx.zeros((1, 2, 256, D), dtype=mx.float16)
    pk = mx.array([0, 128], dtype=mx.int32)
    mx.eval(slab_k, sk, sv, pk)
    pool_k = kq.KVPoolRef([slab_k], [2], roffs_k, table, Pk, st_k, pk, 0, 1)
    with pytest.raises(ValueError, match="n_q_heads"):
        kq.sdpa_decode_gqa_kvarn_pool(q0, pool_k, sk, sv, 1.0 / math.sqrt(D), 4, 4)


def test_sdpa_decode_gqa_pool_6stream_dense_with_u32_stream3():
    """A 6-stream dense pool whose stream 3 is uint32 (e.g. auxiliary metadata)
    must NOT be misclassified as a 6-stream KvQ8 pool when streams 0 and 1
    already match a valid dense (K, V) pair for (D, dt)."""
    rng = np.random.default_rng(7412)
    dtype = mx.float16
    B, Hq, Hkv, D = 1, 4, 2, 128
    P = 32
    L_kv = 48
    streams = [
        kq.KVStream(Hkv, D, 1, dtype),  # 0: dense K
        kq.KVStream(Hkv, D, 1, dtype),  # 1: dense V
        kq.KVStream(1, 32, 1, dtype),  # 2: extra float16 stream
        kq.KVStream(1, 16, 1, mx.uint32),  # 3: uint32 aux stream
        kq.KVStream(1, 32, 1, dtype),  # 4: extra float16 stream
        kq.KVStream(1, 16, 1, mx.uint32),  # 5: uint32 aux stream
    ]
    ep = 2
    off = 0
    roffs = []
    for st in streams:
        roffs.append(off)
        rb = st.heads * ep * (P // st.tokens_per_row) * st.width * st.dtype.size
        off += ((rb + 15) // 16) * 16
    slab = mx.zeros((off,), dtype=mx.uint8)
    table = mx.array([[0, 1]], dtype=mx.int32)
    k_src = mx.array(
        rng.standard_normal((1, Hkv, L_kv, D)).astype(np.float32) * 0.25
    ).astype(dtype)
    v_src = mx.array(
        rng.standard_normal((1, Hkv, L_kv, D)).astype(np.float32) * 0.25
    ).astype(dtype)
    p0 = mx.array([0], dtype=mx.int32)
    mx.eval(slab, table, k_src, v_src, p0)
    # Scatter K and V into streams 0 and 1.
    slabs = kq.kv_pool_scatter(
        kq.KVPoolRef([slab], [ep], roffs[:2], table, P, streams[:2], p0, 0),
        [k_src, v_src],
        0,
    )
    params = mx.array([0, L_kv], dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, Hq, 1, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    mx.eval(*slabs, params, q)
    pool6 = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 0, 1)
    pool2 = kq.KVPoolRef(slabs, [ep], roffs[:2], table, P, streams[:2], params, 0, 1)
    scale = 1.0 / math.sqrt(D)
    out6 = kq.sdpa_decode_gqa_pool(q, pool6, scale, max_kv_len=64)
    out2 = kq.sdpa_decode_gqa_pool(q, pool2, scale, max_kv_len=64)
    mx.eval(out6, out2)
    assert mx.array_equal(out6, out2).item()

    # A malformed 6-stream dense fp16 pool (wrong K width) must report the
    # dense K/V stream error rather than misclassifying as kv8.
    bad_streams = [kq.KVStream(Hkv, D // 2, 1, dtype), *streams[1:]]
    bad_pool6 = kq.KVPoolRef(slabs, [ep], roffs, table, P, bad_streams, params, 0, 1)
    with pytest.raises(ValueError, match="K and V streams must"):
        kq.sdpa_decode_gqa_pool(q, bad_pool6, scale, max_kv_len=64)


@pytest.mark.parametrize("bad_trow", [-1, 2], ids=["trow_neg", "trow_oob"])
def test_sdpa_pool_cross_op_invalid_trow_zero_len_nan_parity(bad_trow):
    """All pooled attention ops must consistently return NaN (and NaN LSE where
    returned) when trow is out of range (< 0 or >= table_rows) even when len == 0."""
    dtype = mx.float16
    D = 128
    P = 32
    Hkv = 2
    Hq = 4
    scale = 1.0 / math.sqrt(D)
    slabs, roffs, streams, _ = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=Hkv,
        head_dim=D,
        dtype=dtype,
        table_rows=2,
        table_cols=2,
    )
    table = mx.array([[0, 1], [0, 1]], dtype=mx.int32)

    # Fresh lazy params per eval group so host validation defers to runtime NaN.
    def make_lazy_p():
        return mx.array([bad_trow, 0], dtype=mx.int32) + mx.zeros((2,), dtype=mx.int32)

    q1 = mx.ones((1, Hq, 1, D), dtype=dtype) * 0.1
    qf = mx.ones((1, Hkv, 2, D), dtype=dtype) * 0.1
    pages_pr = mx.zeros((1, 1, 2), dtype=mx.int32)
    mx.eval(table, q1, qf, pages_pr)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, P, streams, make_lazy_p(), 0, 1)

    o_gqa, lse_gqa = kq.sdpa_decode_gqa_pool(
        q1, pool, scale, max_kv_len=64, return_lse=True
    )
    o_fav, lse_fav = kq.sdpa_fa_verify_pool(
        qf, pool, scale, 1, max_kv_len=64, return_lse=True
    )
    o_pr = kq.sdpa_paged_rows_pool(q1, pool, scale, pages_pr, max_kv_len=64)
    o_qd = kq.qsa_batch_dense_attend_pool(q1, pool, scale, max_kv_len=64)
    o_qs = kq.qsa_batch_sparse_attend_pool(
        q1, pool, pages_pr, scale, page_rows=4, max_kv_len=64
    )
    mx.eval(o_gqa, lse_gqa, o_fav, lse_fav, o_pr, o_qd, o_qs)
    for name, arr in [
        ("sdpa_decode_gqa_pool.out", o_gqa),
        ("sdpa_decode_gqa_pool.lse", lse_gqa),
        ("sdpa_fa_verify_pool.out", o_fav),
        ("sdpa_fa_verify_pool.lse", lse_fav),
        ("sdpa_paged_rows_pool", o_pr),
        ("qsa_batch_dense_attend_pool", o_qd),
        ("qsa_batch_sparse_attend_pool", o_qs),
    ]:
        assert np.all(np.isnan(np.array(arr.astype(mx.float32)))), name

    # 1-head D=512 sdpa_fa_indexed_pool.
    slabs512, roffs512, st512, _ = _make_dense_pool(
        extent_pages=[2],
        pool_page_rows=P,
        n_kv_heads=1,
        head_dim=512,
        dtype=dtype,
        table_rows=2,
        table_cols=2,
    )
    q512 = mx.ones((1, 8, 1, 512), dtype=dtype) * 0.1
    idx512 = mx.zeros((1, 4), dtype=mx.int32)
    mx.eval(q512, idx512)
    pool512 = kq.KVPoolRef(
        slabs512, [2], roffs512, table, P, st512, make_lazy_p(), 0, 1
    )
    o_idx = kq.sdpa_fa_indexed_pool(
        q512, pool512, idx512, 512**-0.5, kv_stream_idx=0, max_kv_len=64
    )
    mx.eval(o_idx)
    assert np.all(np.isnan(np.array(o_idx.astype(mx.float32))))

    # D=128 NAX-sized shape (B=1, Hkv=2, max_kv_len=4096) on sdpa_decode_gqa_pool
    # and sdpa_fa_verify_pool with trow invalid and len == 0.
    slabs_big, roffs_big, st_big, _ = _make_dense_pool(
        extent_pages=[1],
        pool_page_rows=P,
        n_kv_heads=Hkv,
        head_dim=D,
        dtype=dtype,
        table_rows=2,
        table_cols=128,
    )
    tab_big = mx.zeros((2, 128), dtype=mx.int32)
    mx.eval(tab_big)
    pool_big = kq.KVPoolRef(
        slabs_big, [1], roffs_big, tab_big, P, st_big, make_lazy_p(), 0, 1
    )
    o_gqa_nax, lse_gqa_nax = kq.sdpa_decode_gqa_pool(
        q1, pool_big, scale, max_kv_len=4096, return_lse=True
    )
    o_fav_nax, lse_fav_nax = kq.sdpa_fa_verify_pool(
        qf, pool_big, scale, 1, max_kv_len=4096, return_lse=True
    )
    mx.eval(o_gqa_nax, lse_gqa_nax, o_fav_nax, lse_fav_nax)
    for name, arr in [
        ("sdpa_decode_gqa_pool_nax.out", o_gqa_nax),
        ("sdpa_decode_gqa_pool_nax.lse", lse_gqa_nax),
        ("sdpa_fa_verify_pool_nax.out", o_fav_nax),
        ("sdpa_fa_verify_pool_nax.lse", lse_fav_nax),
    ]:
        assert np.all(np.isnan(np.array(arr.astype(mx.float32)))), name


def test_sdpa_pool_max_kv_len_int32_max_no_overflow(monkeypatch):
    """max_kv_len = INT32_MAX with a small live length in lazy params must not
    overflow 32-bit NP or chunk/k0/k1/t1/kt on GPU (NAX and ALU) or CPU."""
    rng = np.random.default_rng(7719)
    int32_max = (1 << 31) - 1
    P = 65536
    table_cols = 32768  # 32768 * 65536 = 2^31 > INT32_MAX
    live_len = 48
    dtype = mx.float16

    table_np = np.full((1, table_cols), -1, dtype=np.int32)
    table_np[0, 0] = 0
    table = mx.array(table_np)
    # Single 64 MB slab (1 page x 65536 rows x D=512 x 2B) reused across D=128/256/512.
    slab = mx.zeros((P * 512 * dtype.size,), dtype=mx.uint8)
    mx.eval(table, slab)

    def make_lazy_p():
        return mx.array([0, live_len], dtype=mx.int32) + mx.zeros((2,), dtype=mx.int32)

    modes = ["0", "1"] if _HAS_METAL else [None]

    # 1. D=128: sdpa_decode_gqa_pool (NAX fa_verify_nax & ALU gqa_2pass_1),
    #    sdpa_fa_verify_pool (NAX & ALU), and sdpa_paged_rows_pool (qL=1).
    D128 = 128
    st128 = [kq.KVStream(1, D128, 1, dtype)]
    kv128 = mx.array(
        rng.standard_normal((1, 1, live_len, D128)).astype(np.float32) * 0.25
    ).astype(dtype)
    p_sc = mx.array([0], dtype=mx.int32)
    mx.eval(kv128, p_sc)
    slabs128 = kq.kv_pool_scatter(
        kq.KVPoolRef([slab], [1], [0], table, P, st128, p_sc, 0), [kv128], 0
    )
    q_gqa128 = mx.array(
        rng.standard_normal((1, 4, 1, D128)).astype(np.float32) * 0.25
    ).astype(dtype)
    q_fav128 = mx.array(
        rng.standard_normal((1, 1, 8, D128)).astype(np.float32) * 0.25
    ).astype(dtype)
    pages_pr1 = mx.array([[[0, 1, 2, 3, 4]]], dtype=mx.int32)
    mx.eval(*slabs128, q_gqa128, q_fav128, pages_pr1)
    s128 = 1.0 / math.sqrt(D128)

    pool128_cpu = kq.KVPoolRef(slabs128, [1], [0], table, P, st128, make_lazy_p(), 0, 1)
    ref_gqa128 = kq.sdpa_decode_gqa_pool(
        q_gqa128,
        pool128_cpu,
        s128,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=int32_max,
        stream=mx.cpu,
    )
    ref_fav128 = kq.sdpa_fa_verify_pool(
        q_fav128,
        kq.KVPoolRef(slabs128, [1], [0], table, P, st128, make_lazy_p(), 0, 1),
        s128,
        4,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=int32_max,
        stream=mx.cpu,
    )
    ref_pr1 = kq.sdpa_paged_rows_pool(
        q_gqa128,
        kq.KVPoolRef(slabs128, [1], [0], table, P, st128, make_lazy_p(), 0, 1),
        s128,
        pages_pr1,
        page_rows=0,
        tail_page=True,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=int32_max,
        stream=mx.cpu,
    )
    mx.eval(ref_gqa128, ref_fav128, ref_pr1)
    for r in (ref_gqa128, ref_fav128, ref_pr1):
        assert np.all(np.isfinite(np.array(r.astype(mx.float32))))

    for dis_nax in modes:
        if dis_nax is not None:
            monkeypatch.setenv("KQ_DISABLE_NAX", dis_nax)
        got_gqa128 = kq.sdpa_decode_gqa_pool(
            q_gqa128,
            kq.KVPoolRef(slabs128, [1], [0], table, P, st128, make_lazy_p(), 0, 1),
            s128,
            k_stream_idx=0,
            v_stream_idx=0,
            max_kv_len=int32_max,
        )
        got_fav128 = kq.sdpa_fa_verify_pool(
            q_fav128,
            kq.KVPoolRef(slabs128, [1], [0], table, P, st128, make_lazy_p(), 0, 1),
            s128,
            4,
            k_stream_idx=0,
            v_stream_idx=0,
            max_kv_len=int32_max,
        )
        got_pr1 = kq.sdpa_paged_rows_pool(
            q_gqa128,
            kq.KVPoolRef(slabs128, [1], [0], table, P, st128, make_lazy_p(), 0, 1),
            s128,
            pages_pr1,
            page_rows=0,
            tail_page=True,
            k_stream_idx=0,
            v_stream_idx=0,
            max_kv_len=int32_max,
        )
        mx.eval(got_gqa128, got_fav128, got_pr1)
        for got, ref in (
            (got_gqa128, ref_gqa128),
            (got_fav128, ref_fav128),
            (got_pr1, ref_pr1),
        ):
            g_np = np.array(got.astype(mx.float32))
            r_np = np.array(ref.astype(mx.float32))
            assert np.all(np.isfinite(g_np))
            np.testing.assert_allclose(g_np, r_np, atol=2e-2, rtol=2e-2)

    # 2. D=256: sdpa_paged_rows_pool (qL=4, page_rows=4 -> hits host NP check,
    #    NAX u_nax, and ALU paged_rows_u).
    D256 = 256
    st256 = [kq.KVStream(1, D256, 1, dtype)]
    kv256 = mx.array(
        rng.standard_normal((1, 1, live_len, D256)).astype(np.float32) * 0.25
    ).astype(dtype)
    q_pr4 = mx.array(
        rng.standard_normal((1, 4, 4, D256)).astype(np.float32) * 0.25
    ).astype(dtype)
    pages_pr4 = mx.array(
        [[[0, 2, 5, 9], [1, 3, 6, 10], [0, 4, 7, 11], [2, 5, 8, 10]]], dtype=mx.int32
    )
    mx.eval(kv256, q_pr4, pages_pr4)
    slabs256 = kq.kv_pool_scatter(
        kq.KVPoolRef([slab], [1], [0], table, P, st256, p_sc, 0), [kv256], 0
    )
    mx.eval(*slabs256)
    s256 = 1.0 / math.sqrt(D256)

    ref_pr4 = kq.sdpa_paged_rows_pool(
        q_pr4,
        kq.KVPoolRef(slabs256, [1], [0], table, P, st256, make_lazy_p(), 0, 1),
        s256,
        pages_pr4,
        page_rows=4,
        tail_page=True,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=int32_max,
        stream=mx.cpu,
    )
    mx.eval(ref_pr4)
    assert np.all(np.isfinite(np.array(ref_pr4.astype(mx.float32))))

    for dis_nax in modes:
        if dis_nax is not None:
            monkeypatch.setenv("KQ_DISABLE_NAX", dis_nax)
        got_pr4 = kq.sdpa_paged_rows_pool(
            q_pr4,
            kq.KVPoolRef(slabs256, [1], [0], table, P, st256, make_lazy_p(), 0, 1),
            s256,
            pages_pr4,
            page_rows=4,
            tail_page=True,
            k_stream_idx=0,
            v_stream_idx=0,
            max_kv_len=int32_max,
        )
        mx.eval(got_pr4)
        g_np = np.array(got_pr4.astype(mx.float32))
        r_np = np.array(ref_pr4.astype(mx.float32))
        assert np.all(np.isfinite(g_np))
        np.testing.assert_allclose(g_np, r_np, atol=2e-2, rtol=2e-2)

    # 3. D=512: sdpa_decode_gqa_pool (NAX kq_sdpa_gqa_nax_2pass_1 & ALU)
    #    and sdpa_fa_verify_pool (kq_sdpa_fa_verify_512_2pass_1).
    D512 = 512
    st512 = [kq.KVStream(1, D512, 1, dtype)]
    kv512 = mx.array(
        rng.standard_normal((1, 1, live_len, D512)).astype(np.float32) * 0.25
    ).astype(dtype)
    q_gqa512 = mx.array(
        rng.standard_normal((1, 4, 1, D512)).astype(np.float32) * 0.25
    ).astype(dtype)
    q_fav512 = mx.array(
        rng.standard_normal((1, 1, 8, D512)).astype(np.float32) * 0.25
    ).astype(dtype)
    mx.eval(kv512, q_gqa512, q_fav512)
    slabs512 = kq.kv_pool_scatter(
        kq.KVPoolRef([slab], [1], [0], table, P, st512, p_sc, 0), [kv512], 0
    )
    mx.eval(*slabs512)
    s512 = 1.0 / math.sqrt(D512)

    ref_gqa512 = kq.sdpa_decode_gqa_pool(
        q_gqa512,
        kq.KVPoolRef(slabs512, [1], [0], table, P, st512, make_lazy_p(), 0, 1),
        s512,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=int32_max,
        stream=mx.cpu,
    )
    ref_fav512 = kq.sdpa_fa_verify_pool(
        q_fav512,
        kq.KVPoolRef(slabs512, [1], [0], table, P, st512, make_lazy_p(), 0, 1),
        s512,
        4,
        k_stream_idx=0,
        v_stream_idx=0,
        max_kv_len=int32_max,
        stream=mx.cpu,
    )
    mx.eval(ref_gqa512, ref_fav512)
    for r in (ref_gqa512, ref_fav512):
        assert np.all(np.isfinite(np.array(r.astype(mx.float32))))

    for dis_nax in modes:
        if dis_nax is not None:
            monkeypatch.setenv("KQ_DISABLE_NAX", dis_nax)
        got_gqa512 = kq.sdpa_decode_gqa_pool(
            q_gqa512,
            kq.KVPoolRef(slabs512, [1], [0], table, P, st512, make_lazy_p(), 0, 1),
            s512,
            k_stream_idx=0,
            v_stream_idx=0,
            max_kv_len=int32_max,
        )
        got_fav512 = kq.sdpa_fa_verify_pool(
            q_fav512,
            kq.KVPoolRef(slabs512, [1], [0], table, P, st512, make_lazy_p(), 0, 1),
            s512,
            4,
            k_stream_idx=0,
            v_stream_idx=0,
            max_kv_len=int32_max,
        )
        mx.eval(got_gqa512, got_fav512)
        for got, ref in ((got_gqa512, ref_gqa512), (got_fav512, ref_fav512)):
            g_np = np.array(got.astype(mx.float32))
            r_np = np.array(ref.astype(mx.float32))
            assert np.all(np.isfinite(g_np))
            np.testing.assert_allclose(g_np, r_np, atol=2e-2, rtol=2e-2)
