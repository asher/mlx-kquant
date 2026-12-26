"""Tests for M3 paged KV pool ops: kv_pool_append, sdpa_decode_gqa_pool,
and sdpa_fa_verify_pool (GPU + CPU paths, extent classes 1/4/16, bounds-checked
table reads, direct replay, cache_limit(0), and host input guards).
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

_HAS_METAL = mx.metal.is_available() and os.environ.get("KQUANT_FORCE_CPU") != "1"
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

    # negative start_tok
    p_neg = mx.array([0, 1, -1, 0], dtype=mx.int32)
    mx.eval(p_neg)
    with pytest.raises(ValueError, match="exceeds table capacity"):
        kq.kv_pool_append(
            kq.KVPoolRef(slabs, [2], roffs, table_ok, P, streams, p_neg, 0, 2),
            [xk, xv],
        )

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
    if head_dim == 128 and kq.nax_available():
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

    # 1. Wrong stream count (not 2)
    with pytest.raises(ValueError, match="exactly 2 streams"):
        kq.sdpa_decode_gqa_pool(
            q_gqa,
            kq.KVPoolRef(slabs, [2], [roffs[0]], table, P, [streams[0]], params, 0, 2),
            scale,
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
