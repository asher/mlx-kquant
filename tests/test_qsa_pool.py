"""Tests for pooled QSA attend ops:
- qsa_batch_dense_attend_pool (qwen4_exp fp32 Q + same-dtype Q, G=1 per-head
  and G>=2 GQA split+merge, 1/4/16 extents, 8B-aligned fallback, runtime NaN,
  cache_limit(0), direct replay, CPU + host guards).
- qsa_batch_sparse_attend_pool (nemochonk NAX MQA G=16 D=256 + KQ_QSA_MQA_NAX=0,
  qwen4_exp fp32 Q GQA G=12 D=256, per-head G=1/2, int32 & uint32 pages,
  tail_page, causal, total_slots==0 vs row_len_oob, 1/4/16 extents, runtime NaN,
  cache_limit(0), direct replay, CPU + host guards).

All tests run on the default device so KQUANT_FORCE_CPU=1 covers eval_cpu.
"""

from __future__ import annotations

import math
import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

_HAS_METAL = mx.metal.is_available() and not os.environ.get("KQUANT_FORCE_CPU")
_REQUIRES_METAL = pytest.mark.skipif(
    not _HAS_METAL,
    reason="Metal GPU path disabled (KQUANT_FORCE_CPU or no Metal device).",
)

_REL_TOL = {mx.float16: 3e-3, mx.bfloat16: 2e-2, mx.float32: 5e-3}


def _page_id(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _eval_or_skip(*arrays):
    try:
        mx.eval(*arrays)
    except RuntimeError as exc:
        if "pipeline limit" in str(exc):
            pytest.skip(str(exc))
        raise


def _rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-6))


def _make_qsa_pool(
    *,
    extent_pages: list[int],
    pool_page_rows: int,
    streams: list[kq.KVStream],
    table_rows: int,
    table_cols: int,
    slab_byte_offset: int = 0,
):
    slabs: list[mx.array] = []
    region_offsets: list[int] = []
    for ep in extent_pages:
        cursor = 0
        for st in streams:
            spr = pool_page_rows // st.tokens_per_row
            rbytes = st.heads * ep * spr * st.width * st.dtype.size
            region_offsets.append(cursor)
            cursor += rbytes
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


def _scatter_kv_into_streams(
    slabs: list[mx.array],
    extent_pages: list[int],
    region_offsets: list[int],
    streams: list[kq.KVStream],
    k_idx: int,
    v_idx: int,
    table: mx.array,
    pool_page_rows: int,
    k_list: list[mx.array],
    v_list: list[mx.array],
    trows: list[int],
):
    n_streams = len(streams)
    sub_roffs = [
        region_offsets[e * n_streams + si]
        for e in range(len(extent_pages))
        for si in (k_idx, v_idx)
    ]
    sub_streams = [streams[k_idx], streams[v_idx]]
    cur = slabs
    for k_row, v_row, trow in zip(k_list, v_list, trows, strict=True):
        if k_row.shape[2] == 0:
            continue
        params = mx.array([trow], dtype=mx.int32)
        mx.eval(params)
        ref = kq.KVPoolRef(
            cur,
            extent_pages,
            sub_roffs,
            table,
            pool_page_rows,
            sub_streams,
            params,
            0,
            -1,
        )
        cur = kq.kv_pool_scatter(ref, [k_row, v_row], 0)
    mx.eval(*cur)
    return cur


def _ref_dense_np(
    q_np: np.ndarray,
    k_list: list[np.ndarray],
    v_list: list[np.ndarray],
    scale: float,
    causal: bool,
):
    B, H, L, D = q_np.shape
    Hkv = k_list[0].shape[1]
    G = H // Hkv
    out = np.zeros((B, H, L, D), dtype=np.float32)
    for b in range(B):
        ln = k_list[b].shape[2]
        if ln == 0:
            continue
        for h in range(H):
            kvh = h // G
            for l in range(L):
                key_end = (ln - L + l + 1) if causal else ln
                if key_end <= 0:
                    continue
                kk = k_list[b][0, kvh, :key_end].astype(np.float32)
                vv = v_list[b][0, kvh, :key_end].astype(np.float32)
                s = (kk @ q_np[b, h, l].astype(np.float32)) * scale
                w = np.exp(s - float(np.max(s)))
                out[b, h, l] = (w / float(np.sum(w))) @ vv
    return out


def _ref_sparse_np(
    q_np: np.ndarray,
    k_list: list[np.ndarray],
    v_list: list[np.ndarray],
    pages_np: np.ndarray,
    scale: float,
    page_rows: int,
    tail_page: bool,
    causal: bool,
):
    B, H, L, D = q_np.shape
    Hkv = k_list[0].shape[1]
    G = H // Hkv
    out = np.zeros((B, H, L, D), dtype=np.float32)
    for b in range(B):
        ln = k_list[b].shape[2]
        for h in range(H):
            kvh = h // G
            for l in range(L):
                key_end = (ln - L + l + 1) if causal else ln
                if key_end <= 0:
                    continue
                pgs = [int(p) for p in pages_np[b, l] if int(p) >= 0]
                if tail_page and key_end > 0 and (key_end % page_rows != 0):
                    pgs.append(key_end // page_rows)
                rows = []
                for pg in pgs:
                    for r in range(page_rows):
                        row = pg * page_rows + r
                        if row >= key_end:
                            break
                        rows.append(row)
                if not rows:
                    continue
                kk = k_list[b][0, kvh, rows].astype(np.float32)
                vv = v_list[b][0, kvh, rows].astype(np.float32)
                s = (kk @ q_np[b, h, l].astype(np.float32)) * scale
                w = np.exp(s - float(np.max(s)))
                out[b, h, l] = (w / float(np.sum(w))) @ vv
    return out


# ============================================================================
# qsa_batch_dense_attend_pool
# ============================================================================


@pytest.mark.parametrize("kv_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("q_f32", [False, True], ids=["same_dt", "q_f32"])
@pytest.mark.parametrize(
    "B,H,Hkv,L,D,causal,gqa_min_len",
    [
        # qwen4_exp geometry (G=12, D=256) with GQA split+merge forced on.
        (3, 24, 2, 2, 256, True, "0"),
        # Per-head path (G=1) at D=128.
        (2, 2, 2, 3, 128, False, "0"),
        # Small D=32 and D=64 with GQA disabled (per-head path).
        (2, 8, 2, 2, 64, True, "99999"),
        (2, 4, 2, 1, 32, False, "99999"),
    ],
)
def test_qsa_batch_dense_attend_pool_parity(
    kv_dtype, q_f32, B, H, Hkv, L, D, causal, gqa_min_len, monkeypatch
):
    rng = np.random.default_rng(B * 41 + H * 13 + D + int(q_f32))
    q_dtype = mx.float32 if q_f32 else kv_dtype
    pool_page_rows = 32
    lens = [48 + 19 * b for b in range(B)]
    if not causal and B >= 2:
        lens[0] = 0  # exercise empty row
    max_len = max(lens)
    pages_needed = [(ln + pool_page_rows - 1) // pool_page_rows for ln in lens]
    extent_pages = [max(2, sum(pages_needed)), max(2, sum(pages_needed))]
    table_cols = max(1, max(pages_needed))

    # 4-stream pool (2 extra streams + K at 1, V at 3).
    streams = [
        kq.KVStream(1, 32, 1, mx.uint8),
        kq.KVStream(Hkv, D, 1, kv_dtype),
        kq.KVStream(Hkv, D, 4, kv_dtype),
        kq.KVStream(Hkv, D, 1, kv_dtype),
    ]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, pages_needed)
    k_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            kv_dtype
        )
        for ln in lens
    ]
    v_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            kv_dtype
        )
        for ln in lens
    ]
    slabs = _scatter_kv_into_streams(
        slabs,
        extent_pages,
        roffs,
        streams,
        1,
        3,
        table,
        pool_page_rows,
        k_list,
        v_list,
        list(range(B)),
    )

    q_base = mx.array(
        rng.standard_normal((B, L, H, D)).astype(np.float32) * 0.3
    ).astype(q_dtype)
    # Pass a strided (transposed) q to exercise alignment copy on GPU & strides on CPU.
    q = q_base.transpose(0, 2, 1, 3)
    params = mx.array(list(range(B)) + lens, dtype=mx.int32)
    mx.eval(q, params)
    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, B
    )
    scale = 1.0 / math.sqrt(D)
    monkeypatch.setenv("KQ_QSA_DENSE_GQA_MIN_LEN", gqa_min_len)
    got = kq.qsa_batch_dense_attend_pool(
        q,
        pool,
        scale,
        causal=causal,
        k_stream_idx=1,
        v_stream_idx=3,
        max_kv_len=max_len,
    )
    _eval_or_skip(got)
    assert got.dtype == q_dtype

    ref = _ref_dense_np(
        np.array(q.astype(mx.float32)),
        [np.array(k.astype(mx.float32)) for k in k_list],
        [np.array(v.astype(mx.float32)) for v in v_list],
        scale,
        causal,
    )
    tol = _REL_TOL[kv_dtype] if q_dtype == mx.float32 else _REL_TOL[q_dtype]
    assert _rel_err(np.array(got.astype(mx.float32)), ref) < tol


@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize("slab_byte_offset", [0, 8])
def test_qsa_batch_dense_attend_pool_extents_and_8b_align(
    n_extents, slab_byte_offset, monkeypatch
):
    rng = np.random.default_rng(808 + n_extents + slab_byte_offset)
    kv_dtype = mx.bfloat16
    B, H, Hkv, L, D = 1, 8, 2, 2, 256
    pool_page_rows = 32
    extent_pages = [1] * n_extents if n_extents > 1 else [4]
    total_pages = sum(extent_pages)
    ln = total_pages * pool_page_rows - 3
    streams = [kq.KVStream(Hkv, D, 1, kv_dtype), kq.KVStream(Hkv, D, 1, kv_dtype)]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=1,
        table_cols=total_pages,
        slab_byte_offset=slab_byte_offset,
    )
    table = _assign_scattered_pages(rng, extent_pages, 1, total_pages, [total_pages])
    k_row = mx.array(
        rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.25
    ).astype(kv_dtype)
    v_row = mx.array(
        rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.25
    ).astype(kv_dtype)
    slabs = _scatter_kv_into_streams(
        slabs,
        extent_pages,
        roffs,
        streams,
        0,
        1,
        table,
        pool_page_rows,
        [k_row],
        [v_row],
        [0],
    )
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        mx.float32
    )
    params = mx.array([0, ln], dtype=mx.int32)
    mx.eval(q, params)
    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, 1
    )
    monkeypatch.setenv("KQ_QSA_DENSE_GQA_MIN_LEN", "0")
    got = kq.qsa_batch_dense_attend_pool(
        q, pool, 1.0 / math.sqrt(D), causal=True, max_kv_len=ln
    )
    _eval_or_skip(got)
    ref = _ref_dense_np(
        np.array(q.astype(mx.float32)),
        [np.array(k_row.astype(mx.float32))],
        [np.array(v_row.astype(mx.float32))],
        1.0 / math.sqrt(D),
        True,
    )
    assert _rel_err(np.array(got.astype(mx.float32)), ref) < _REL_TOL[kv_dtype]


@pytest.mark.parametrize("gqa_min_len", ["0", "99999"])
def test_qsa_batch_dense_attend_pool_runtime_nan_and_cache0(gqa_min_len, monkeypatch):
    rng = np.random.default_rng(809)
    kv_dtype = mx.float16
    B, H, Hkv, L, D = 2, 16, 2, 1, 256
    pool_page_rows = 32
    streams = [kq.KVStream(Hkv, D, 1, kv_dtype), kq.KVStream(Hkv, D, 1, kv_dtype)]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=[8],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=2,
        table_cols=8,
    )
    # Row 0 has an unmapped page mid-way (so split+merge NaN is tested too).
    t_np = np.arange(8, dtype=np.int32)
    t_bad = t_np.copy()
    t_bad[5] = -1
    table = mx.array(np.stack([t_bad, t_np], axis=0), dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.2).astype(
        kv_dtype
    )
    mx.eval(table, q)
    monkeypatch.setenv("KQ_QSA_DENSE_GQA_MIN_LEN", gqa_min_len)

    # Unmapped page in active range -> NaN for row 0, finite for row 1.
    lazy_p = mx.array([0, 1, 220, 220], dtype=mx.int32) + mx.zeros((4,), dtype=mx.int32)
    pool = kq.KVPoolRef(slabs, [8], roffs, table, pool_page_rows, streams, lazy_p, 0, 2)
    out = kq.qsa_batch_dense_attend_pool(q, pool, 1.0 / math.sqrt(D), max_kv_len=256)
    _eval_or_skip(out)
    out_np = np.array(out.astype(mx.float32))
    assert np.all(np.isnan(out_np[0]))
    assert np.all(np.isfinite(out_np[1]))

    # Runtime OOB trow and OOB len -> NaN.
    bad_p = mx.array([-1, 1, 16, 300], dtype=mx.int32) + mx.zeros((4,), dtype=mx.int32)
    pool_bad = kq.KVPoolRef(
        slabs, [8], roffs, table, pool_page_rows, streams, bad_p, 0, 2
    )
    out_bad = kq.qsa_batch_dense_attend_pool(
        q, pool_bad, 1.0 / math.sqrt(D), max_kv_len=256
    )
    _eval_or_skip(out_bad)
    assert np.all(np.isnan(np.array(out_bad.astype(mx.float32))))

    # Cache limit 0 + mx.compile.
    old_limit = mx.set_cache_limit(0)
    try:
        ok_p = mx.array([1, 1, 128, 128], dtype=mx.int32)
        mx.eval(ok_p)

        def run_once(q_in, p_in):
            pref = kq.KVPoolRef(
                slabs, [8], roffs, table, pool_page_rows, streams, p_in, 0, 2
            )
            return kq.qsa_batch_dense_attend_pool(
                q_in, pref, 1.0 / math.sqrt(D), max_kv_len=256
            )

        r1 = run_once(q, ok_p)
        r2 = mx.compile(run_once)(q, ok_p)
        _eval_or_skip(r1, r2)
        np.testing.assert_allclose(
            np.array(r1.astype(mx.float32)), np.array(r2.astype(mx.float32)), atol=1e-3
        )
    finally:
        mx.set_cache_limit(old_limit)


# ============================================================================
# qsa_batch_sparse_attend_pool
# ============================================================================


@pytest.mark.parametrize("kv_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("pages_u32", [False, True], ids=["i32", "u32"])
@pytest.mark.parametrize("disable_nax", ["0", "1"], ids=["nax_on", "nax_off"])
def test_qsa_batch_sparse_attend_pool_nemochonk_mqa_nax(
    kv_dtype, pages_u32, disable_nax, monkeypatch
):
    if not _HAS_METAL and disable_nax == "1":
        pytest.skip("redundant on CPU")
    # nemochonk geometry: G=16, D=256, B*(H/16)*L >= 32 triggers NAX MQA.
    rng = np.random.default_rng(909 + int(pages_u32))
    B, H, Hkv, L, D = 8, 32, 2, 2, 256
    pr = 4
    pool_page_rows = 32
    lens = [64 + 7 * (b % 4) for b in range(B)]
    max_len = max(lens)
    pages_needed = [(ln + pool_page_rows - 1) // pool_page_rows for ln in lens]
    extent_pages = [8, 8, 8, 8]  # 4-extent class
    table_cols = max(pages_needed)

    streams = [kq.KVStream(Hkv, D, 1, kv_dtype), kq.KVStream(Hkv, D, 1, kv_dtype)]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, pages_needed)
    k_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.25).astype(
            kv_dtype
        )
        for ln in lens
    ]
    v_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.25).astype(
            kv_dtype
        )
        for ln in lens
    ]
    slabs = _scatter_kv_into_streams(
        slabs,
        extent_pages,
        roffs,
        streams,
        0,
        1,
        table,
        pool_page_rows,
        k_list,
        v_list,
        list(range(B)),
    )

    n_sel = 10
    p_dt = np.uint32 if pages_u32 else np.int32
    pages_np = np.zeros((B, L, n_sel), dtype=p_dt)
    for b in range(B):
        for l in range(L):
            key_end = lens[b] - L + l + 1
            n_complete = max(1, key_end // pr)
            chosen = rng.choice(
                n_complete, size=min(n_sel, n_complete), replace=False
            ).astype(p_dt)
            pages_np[b, l, : len(chosen)] = chosen
            if not pages_u32 and len(chosen) < n_sel:
                pages_np[b, l, len(chosen) :] = -1
            elif pages_u32 and len(chosen) < n_sel:
                pages_np[b, l, len(chosen) :] = np.uint32(max_len + 10)

    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        kv_dtype
    )
    params = mx.array(list(range(B)) + lens, dtype=mx.int32)
    pages_mx = mx.array(pages_np)
    mx.eval(q, params, pages_mx)
    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, B
    )
    scale = 1.0 / math.sqrt(D)
    monkeypatch.setenv("KQ_DISABLE_NAX", disable_nax)
    got = kq.qsa_batch_sparse_attend_pool(
        q,
        pool,
        pages_mx,
        scale,
        page_rows=pr,
        tail_page=True,
        causal=True,
        max_kv_len=max_len,
    )
    _eval_or_skip(got)

    ref = _ref_sparse_np(
        np.array(q.astype(mx.float32)),
        [np.array(k.astype(mx.float32)) for k in k_list],
        [np.array(v.astype(mx.float32)) for v in v_list],
        pages_np.astype(np.int64),
        scale,
        pr,
        True,
        True,
    )
    assert _rel_err(np.array(got.astype(mx.float32)), ref) < _REL_TOL[kv_dtype]


@pytest.mark.parametrize(
    "B,H,Hkv,L,D,pr,tail_page,causal,q_f32,n_extents",
    [
        # qwen4_exp fp32 Q GQA G=12 D=256 (split+merge path, 16 extents).
        (2, 24, 2, 2, 256, 4, True, True, True, 16),
        # Per-head G=2 at D=128 with page_rows=1 and no tail_page.
        (3, 4, 2, 2, 128, 1, False, False, False, 1),
        # Per-head G=1 at D=64 with page_rows=16, tail_page=True.
        (2, 2, 2, 1, 64, 16, True, False, True, 4),
    ],
)
def test_qsa_batch_sparse_attend_pool_variants(
    B, H, Hkv, L, D, pr, tail_page, causal, q_f32, n_extents
):
    rng = np.random.default_rng(1010 + B * 17 + H + D + pr + n_extents)
    kv_dtype = mx.bfloat16
    q_dtype = mx.float32 if q_f32 else kv_dtype
    pool_page_rows = 32
    extent_pages = [1] * n_extents if n_extents > 1 else [4]
    lens = [
        min(sum(extent_pages) * pool_page_rows // B - 3, 64 + 11 * b) for b in range(B)
    ]
    if not causal and B >= 3:
        lens[0] = 0  # total_slots == 0 valid row -> zeros
    max_len = max(1, max(lens))
    pages_needed = [(ln + pool_page_rows - 1) // pool_page_rows for ln in lens]
    table_cols = max(1, max(pages_needed))

    streams = [kq.KVStream(Hkv, D, 1, kv_dtype), kq.KVStream(Hkv, D, 1, kv_dtype)]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, pages_needed)
    k_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            kv_dtype
        )
        for ln in lens
    ]
    v_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.3).astype(
            kv_dtype
        )
        for ln in lens
    ]
    slabs = _scatter_kv_into_streams(
        slabs,
        extent_pages,
        roffs,
        streams,
        0,
        1,
        table,
        pool_page_rows,
        k_list,
        v_list,
        list(range(B)),
    )

    n_sel = 18 if H // Hkv >= 4 else 6
    pages_np = np.full((B, L, n_sel), -1, dtype=np.int32)
    for b in range(B):
        for l in range(L):
            key_end = (lens[b] - L + l + 1) if causal else lens[b]
            n_comp = key_end // pr
            if n_comp > 0:
                k_pick = min(n_sel - 1, n_comp)
                pages_np[b, l, :k_pick] = rng.choice(
                    n_comp, size=k_pick, replace=False
                ).astype(np.int32)
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.3).astype(
        q_dtype
    )
    params = mx.array(list(range(B)) + lens, dtype=mx.int32)
    pages_mx = mx.array(pages_np)
    mx.eval(q, params, pages_mx)
    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, B
    )
    scale = 1.0 / math.sqrt(D)
    got = kq.qsa_batch_sparse_attend_pool(
        q,
        pool,
        pages_mx,
        scale,
        page_rows=pr,
        tail_page=tail_page,
        causal=causal,
        max_kv_len=max_len,
    )
    _eval_or_skip(got)
    ref = _ref_sparse_np(
        np.array(q.astype(mx.float32)),
        [np.array(k.astype(mx.float32)) for k in k_list],
        [np.array(v.astype(mx.float32)) for v in v_list],
        pages_np,
        scale,
        pr,
        tail_page,
        causal,
    )
    assert _rel_err(np.array(got.astype(mx.float32)), ref) < _REL_TOL[kv_dtype]


@pytest.mark.parametrize("path", ["nax_mqa", "gqa_split", "per_head"])
def test_qsa_batch_sparse_attend_pool_runtime_nan(path, monkeypatch):
    rng = np.random.default_rng(1111)
    kv_dtype = mx.float16
    if path == "nax_mqa":
        B, H, Hkv, L, D, n_sel = 8, 32, 2, 2, 256, 8
        monkeypatch.setenv("KQ_QSA_MQA_NAX", "1")
    elif path == "gqa_split":
        B, H, Hkv, L, D, n_sel = 2, 16, 2, 1, 256, 36
        monkeypatch.setenv("KQ_QSA_MQA_NAX", "0")
    else:
        B, H, Hkv, L, D, n_sel = 2, 4, 2, 1, 128, 8

    pool_page_rows = 32
    streams = [kq.KVStream(Hkv, D, 1, kv_dtype), kq.KVStream(Hkv, D, 1, kv_dtype)]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=2,
    )
    # Row 0 has page 1 unmapped (-1); other rows have pages 0..1 mapped.
    t_np = np.tile(np.arange(2, dtype=np.int32), (B, 1))
    t_np[0, 1] = -1
    table = mx.array(t_np, dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.2).astype(
        kv_dtype
    )
    # Page 8 * 4 = row 32 -> physical page 1 (unmapped for row 0).
    pages_np = np.zeros((B, L, n_sel), dtype=np.int32)
    pages_np[:, :, 0] = 0
    pages_np[:, :, -1] = 8
    pages_mx = mx.array(pages_np)
    mx.eval(table, q, pages_mx)

    # Unmapped page in active range -> NaN for row 0, finite for row 1.
    lazy_p = mx.array(list(range(B)) + [48] * B, dtype=mx.int32) + mx.zeros(
        (2 * B,), dtype=mx.int32
    )
    pool = kq.KVPoolRef(slabs, [2], roffs, table, pool_page_rows, streams, lazy_p, 0, B)
    out = kq.qsa_batch_sparse_attend_pool(
        q, pool, pages_mx, 1.0 / math.sqrt(D), page_rows=4, max_kv_len=64
    )
    _eval_or_skip(out)
    out_np = np.array(out.astype(mx.float32))
    assert np.all(np.isnan(out_np[0]))
    assert np.all(np.isfinite(out_np[1]))

    # OOB length (> max_kv_len) and OOB trow -> NaN even with total_slots==0.
    bad_vals = list(range(B)) + [32] * B
    bad_vals[0] = -1  # row 0 trow OOB
    bad_vals[B + 1] = 99  # row 1 len > max_kv_len
    lazy_bad = mx.array(bad_vals, dtype=mx.int32) + mx.zeros((2 * B,), dtype=mx.int32)
    pool_bad = kq.KVPoolRef(
        slabs, [2], roffs, table, pool_page_rows, streams, lazy_bad, 0, B
    )
    out_bad = kq.qsa_batch_sparse_attend_pool(
        q, pool_bad, pages_mx, 1.0 / math.sqrt(D), page_rows=4, max_kv_len=64
    )
    _eval_or_skip(out_bad)
    bad_np = np.array(out_bad.astype(mx.float32))
    assert np.all(np.isnan(bad_np[0]))
    assert np.all(np.isnan(bad_np[1]))


@_REQUIRES_METAL
def test_qsa_pool_direct_replay():
    rng = np.random.default_rng(1212)
    kv_dtype = mx.float16
    B, H, Hkv, L, D = 2, 16, 2, 1, 256
    pool_page_rows = 32
    streams = [kq.KVStream(Hkv, D, 1, kv_dtype), kq.KVStream(Hkv, D, 1, kv_dtype)]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=2,
    )
    table = mx.array([[0, 1], [0, 1]], dtype=mx.int32)
    k_list = [
        mx.array(rng.standard_normal((1, Hkv, 64, D)).astype(np.float32) * 0.2).astype(
            kv_dtype
        )
        for _ in range(B)
    ]
    v_list = [
        mx.array(rng.standard_normal((1, Hkv, 64, D)).astype(np.float32) * 0.2).astype(
            kv_dtype
        )
        for _ in range(B)
    ]
    slabs = _scatter_kv_into_streams(
        slabs, [2], roffs, streams, 0, 1, table, pool_page_rows, k_list, v_list, [0, 1]
    )
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.2).astype(
        kv_dtype
    )
    pages_mx = mx.array(rng.integers(0, 8, size=(B, L, 4), dtype=np.int32))
    params_arr, params_mv = kq.arena_alloc([4], 4)
    params_i32 = params_arr.view(mx.int32)
    params_np = np.frombuffer(params_mv, dtype=np.int32)
    params_np[:] = [0, 1, 24, 32]
    mx.eval(q, pages_mx, params_i32)

    def build_dense(s0, tab, prm, q_in):
        pref = kq.KVPoolRef([s0], [2], roffs, tab, pool_page_rows, streams, prm, 0, B)
        return [
            kq.qsa_batch_dense_attend_pool(
                q_in, pref, 1.0 / math.sqrt(D), max_kv_len=64
            )
        ]

    def build_sparse(s0, tab, prm, q_in, pg_in):
        pref = kq.KVPoolRef([s0], [2], roffs, tab, pool_page_rows, streams, prm, 0, B)
        return [
            kq.qsa_batch_sparse_attend_pool(
                q_in, pref, pg_in, 1.0 / math.sqrt(D), page_rows=4, max_kv_len=64
            )
        ]

    was_env = kq.env_cache(True)
    handles: list = []
    try:
        ins_d = [slabs[0], table, params_i32, q]
        hd = kq.fuse_graph(ins_d, build_dense(*ins_d), direct=True)
        handles.append(hd)
        assert "KQuantQSABatchDenseAttendPool" in kq.fused_info(hd)[0]

        ins_s = [slabs[0], table, params_i32, q, pages_mx]
        hs = kq.fuse_graph(ins_s, build_sparse(*ins_s), direct=True)
        handles.append(hs)
        assert "KQuantQSABatchSparseAttendPool" in kq.fused_info(hs)[0]

        pad = mx.zeros((64,), dtype=mx.uint8)
        moved_buf = mx.concatenate([pad, slabs[0], pad])
        mx.eval(moved_buf)
        moved_slab = moved_buf[64 : 64 + slabs[0].nbytes]

        for s_in, l0, l1 in (
            (slabs[0], 24, 32),
            (slabs[0], 40, 48),
            (moved_slab, 48, 56),
            (moved_slab, 32, 40),
            (slabs[0], 48, 40),
        ):
            params_np[:] = [0, 1, l0, l1]
            (yd,) = kq.fused_call(hd, [s_in, table, params_i32, q])
            (ys,) = kq.fused_call(hs, [s_in, table, params_i32, q, pages_mx])
            p_chk = mx.array([0, 1, l0, l1], dtype=mx.int32)
            mx.eval(yd, ys, p_chk)
            (ed,) = build_dense(s_in, table, p_chk, q)
            (es,) = build_sparse(s_in, table, p_chk, q, pages_mx)
            _eval_or_skip(ed, es)
            assert mx.array_equal(yd, ed)
            assert mx.array_equal(ys, es)

        for h in handles:
            info = kq.fused_direct_info(h)
            assert info["state"] == "replay", info
            assert info["plain_runs"] == 0, info
            assert info["replays"] >= 3, info
    finally:
        for h in handles:
            kq.fuse_release(h)
        kq.env_cache(was_env)


def test_qsa_pool_guards():
    kv_dtype = mx.bfloat16
    D = 128
    streams = [
        kq.KVStream(2, D, 1, kv_dtype),
        kq.KVStream(2, D, 1, kv_dtype),
        kq.KVStream(4, D, 1, kv_dtype),
        kq.KVStream(2, D, 2, kv_dtype),
        kq.KVStream(2, D, 1, mx.float32),
    ]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=[2], pool_page_rows=32, streams=streams, table_rows=1, table_cols=2
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 32], dtype=mx.int32)
    q = mx.zeros((1, 4, 1, D), dtype=kv_dtype)
    pages = mx.zeros((1, 1, 4), dtype=mx.int32)
    mx.eval(table, params, q, pages)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, params, 0, 1)

    # Dense guards.
    with pytest.raises(ValueError, match="\\[B, H, L, D\\]"):
        kq.qsa_batch_dense_attend_pool(mx.zeros((4, 1, D), dtype=kv_dtype), pool, 0.1)
    with pytest.raises(ValueError, match="multiple of 32"):
        kq.qsa_batch_dense_attend_pool(
            mx.zeros((1, 4, 1, 48), dtype=kv_dtype), pool, 0.1
        )
    with pytest.raises(ValueError, match="256"):
        kq.qsa_batch_dense_attend_pool(
            mx.zeros((1, 4, 1, 512), dtype=kv_dtype), pool, 0.1
        )
    with pytest.raises(ValueError, match="k_stream_idx"):
        kq.qsa_batch_dense_attend_pool(q, pool, 0.1, k_stream_idx=-1, v_stream_idx=1)
    with pytest.raises(ValueError, match="k_stream_idx"):
        kq.qsa_batch_dense_attend_pool(q, pool, 0.1, k_stream_idx=0, v_stream_idx=9)
    with pytest.raises(ValueError, match="share heads"):
        kq.qsa_batch_dense_attend_pool(q, pool, 0.1, k_stream_idx=0, v_stream_idx=2)
    with pytest.raises(ValueError, match="tokens_per_row"):
        kq.qsa_batch_dense_attend_pool(q, pool, 0.1, k_stream_idx=3, v_stream_idx=3)
    with pytest.raises(ValueError, match="bfloat16 or float16"):
        kq.qsa_batch_dense_attend_pool(q, pool, 0.1, k_stream_idx=4, v_stream_idx=4)
    with pytest.raises(ValueError, match="dtype"):
        kq.qsa_batch_dense_attend_pool(
            mx.zeros((1, 4, 1, D), dtype=mx.float16), pool, 0.1
        )
    with pytest.raises(ValueError, match="positive multiple of Hkv"):
        kq.qsa_batch_dense_attend_pool(
            mx.zeros((1, 3, 1, D), dtype=kv_dtype), pool, 0.1
        )
    with pytest.raises(ValueError, match="multiple of 32"):
        p_bad_pr = kq.KVPoolRef(slabs, [2], roffs, table, 16, streams, params, 0, 1)
        kq.qsa_batch_dense_attend_pool(q, p_bad_pr, 0.1, max_kv_len=32)
    with pytest.raises(ValueError, match="max_kv_len"):
        lazy_p = mx.array([0, 32], dtype=mx.int32) + mx.zeros((2,), dtype=mx.int32)
        p_lazy = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, lazy_p, 0, 1)
        kq.qsa_batch_dense_attend_pool(q, p_lazy, 0.1, max_kv_len=0)
    with pytest.raises(ValueError, match="aligned"):
        bad_slab = mx.zeros((slabs[0].size + 2,), dtype=mx.uint8)[2:]
        mx.eval(bad_slab)
        p_bad = kq.KVPoolRef([bad_slab], [2], roffs, table, 32, streams, params, 0, 1)
        kq.qsa_batch_dense_attend_pool(q, p_bad, 0.1, max_kv_len=64)

    # Sparse guards.
    with pytest.raises(ValueError, match="page_rows"):
        kq.qsa_batch_sparse_attend_pool(q, pool, pages, 0.1, page_rows=0)
    with pytest.raises(ValueError, match="pages"):
        kq.qsa_batch_sparse_attend_pool(
            q, pool, mx.zeros((1, 1, 4), dtype=mx.float32), 0.1
        )
    with pytest.raises(ValueError, match="pages"):
        kq.qsa_batch_sparse_attend_pool(
            q, pool, mx.zeros((1, 2, 4), dtype=mx.int32), 0.1
        )
    with pytest.raises(ValueError, match="max_kv_len"):
        kq.qsa_batch_sparse_attend_pool(q, pool, pages, 0.1, max_kv_len=999)


def test_qsa_batch_sparse_attend_pool_nax_total_slots_i64(monkeypatch):
    """total_pages * page_rows > INT32_MAX (e.g. n_pages=4, page_rows=600_000_000)
    must not overflow signed 32-bit total_slots in kq_qsa_sparse_mqa_nax; NAX
    must match ALU and CPU and return non-zero attention over page 0."""
    rng = np.random.default_rng(1414)
    kv_dtype = mx.float16
    # B * (H / 16) * L = 2 * 2 * 8 = 32 >= 32, G=16, D=256 -> NAX MQA path.
    B, H, Hkv, L, D = 2, 32, 2, 8, 256
    pool_page_rows = 32
    lens = [48, 64]
    streams = [kq.KVStream(Hkv, D, 1, kv_dtype), kq.KVStream(Hkv, D, 1, kv_dtype)]
    slabs, roffs, _ = _make_qsa_pool(
        extent_pages=[4],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=2,
    )
    table = mx.array([[0, 1], [2, 3]], dtype=mx.int32)
    k_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.25).astype(
            kv_dtype
        )
        for ln in lens
    ]
    v_list = [
        mx.array(rng.standard_normal((1, Hkv, ln, D)).astype(np.float32) * 0.25).astype(
            kv_dtype
        )
        for ln in lens
    ]
    slabs = _scatter_kv_into_streams(
        slabs, [4], roffs, streams, 0, 1, table, pool_page_rows, k_list, v_list, [0, 1]
    )
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        kv_dtype
    )
    # 4 pages * 600_000_000 = 2_400_000_000 > INT32_MAX (2_147_483_647).
    # Page 0 covers rows [0, key_end); pages 1..3 are out of range and skipped.
    pages_mx = mx.array(
        np.broadcast_to(np.array([0, 1, 2, 3], dtype=np.int32), (B, L, 4))
    )
    params = mx.array([0, 1, lens[0], lens[1]], dtype=mx.int32)
    mx.eval(q, pages_mx, params)
    pool = kq.KVPoolRef(slabs, [4], roffs, table, pool_page_rows, streams, params, 0, B)
    scale = 1.0 / math.sqrt(D)
    huge_pr = 600_000_000

    out_cpu = kq.qsa_batch_sparse_attend_pool(
        q,
        pool,
        pages_mx,
        scale,
        page_rows=huge_pr,
        tail_page=False,
        max_kv_len=64,
        stream=mx.cpu,
    )
    mx.eval(out_cpu)
    ref_np = np.array(out_cpu.astype(mx.float32))
    assert np.linalg.norm(ref_np) > 1.0

    for dis_nax in ["0", "1"] if _HAS_METAL else ["0"]:
        monkeypatch.setenv("KQ_DISABLE_NAX", dis_nax)
        got = kq.qsa_batch_sparse_attend_pool(
            q,
            pool,
            pages_mx,
            scale,
            page_rows=huge_pr,
            tail_page=False,
            max_kv_len=64,
        )
        _eval_or_skip(got)
        assert _rel_err(np.array(got.astype(mx.float32)), ref_np) < _REL_TOL[kv_dtype]
