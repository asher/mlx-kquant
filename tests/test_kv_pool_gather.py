"""Tests for kv_pool_gather_rows and kv_pool_append negative-row no-ops.

Runs on the default device so KQUANT_FORCE_CPU=1 covers the CPU path in CI.
GPU-only tests (direct replay and explicit GPU vs CPU parity) skip when Metal
is unavailable or KQUANT_FORCE_CPU=1 is set.
"""

from __future__ import annotations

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


def _pid(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _bits(a: mx.array) -> np.ndarray:
    mx.eval(a)
    if a.dtype == mx.uint8:
        return np.array(a)
    if a.dtype in (mx.float16, mx.bfloat16, mx.uint16, mx.int16):
        return np.array(a.view(mx.uint16))
    return np.array(a.view(mx.uint32))


def _rand_tensor(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: mx.Dtype
) -> mx.array:
    if dtype == mx.uint8:
        return mx.array(rng.integers(0, 256, size=shape, dtype=np.uint8))
    if dtype == mx.uint32:
        return mx.array(rng.integers(0, 1 << 31, size=shape, dtype=np.uint32))
    if dtype == mx.int32:
        return mx.array(rng.integers(-1000, 1000, size=shape, dtype=np.int32))
    return mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)


def _build_pool(
    *,
    extent_pages: list[int],
    pool_page_rows: int,
    streams: list[kq.KVStream],
    table_rows: int,
    table_cols: int,
    region_pad: int = 16,
):
    slabs: list[mx.array] = []
    roffs: list[int] = []
    for ep in extent_pages:
        off = region_pad
        for st in streams:
            spr = pool_page_rows // st.tokens_per_row
            rbytes = st.heads * ep * spr * st.width * st.dtype.size
            roffs.append(off)
            off += ((rbytes + 15) // 16) * 16 + region_pad
        slabs.append(mx.zeros((off,), dtype=mx.uint8))
    table = mx.full((table_rows, table_cols), -1, dtype=mx.int32)
    mx.eval(*slabs, table)
    return slabs, roffs, table


def _assign_pages(
    rng: np.random.Generator,
    extent_pages: list[int],
    table_rows: int,
    table_cols: int,
    pages_per_row: list[int],
    *,
    sentinel_after_end: int = -1,
) -> mx.array:
    all_pids = [_pid(e, s) for e, ep in enumerate(extent_pages) for s in range(ep)]
    rng.shuffle(all_pids)
    table_np = np.full((table_rows, table_cols), -1, dtype=np.int32)
    cur = 0
    for r, n_p in enumerate(pages_per_row):
        assert cur + n_p <= len(all_pids)
        for p in range(n_p):
            table_np[r, p] = all_pids[cur]
            cur += 1
        if n_p < table_cols:
            table_np[r, n_p] = sentinel_after_end
    table = mx.array(table_np, dtype=mx.int32)
    mx.eval(table)
    return table


# ---------------------------------------------------------------------------
# kv_pool_gather_rows correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize(
    "dtype", [mx.uint8, mx.float16, mx.bfloat16, mx.float32, mx.uint32]
)
def test_kv_pool_gather_rows_1d_and_2d_multistream(n_extents, dtype):
    rng = np.random.default_rng(700 + n_extents * 13 + dtype.size)
    P = 32
    B = 3
    streams = [
        kq.KVStream(2, 16, 1, dtype),
        kq.KVStream(1, 24, 1, mx.uint8),
    ]
    min_pages = 12
    ep_each = max(1, (min_pages + n_extents - 1) // n_extents)
    extent_pages = [ep_each for _ in range(n_extents)]
    slabs, roffs, _ = _build_pool(
        extent_pages=extent_pages,
        pool_page_rows=P,
        streams=streams,
        table_rows=4,
        table_cols=5,
    )
    row_lens = [70, 35, 96]
    pages_needed = [(ln + P - 1) // P for ln in row_lens]
    table = _assign_pages(rng, extent_pages, 4, 5, pages_needed)

    ref_s0 = []
    ref_s1 = []
    for b, ln in enumerate(row_lens):
        x0 = _rand_tensor(rng, (1, 2, ln, 16), dtype)
        x1 = _rand_tensor(rng, (1, 1, ln, 24), mx.uint8)
        p_sc = mx.array([b], dtype=mx.int32)
        mx.eval(x0, x1, p_sc)
        pool_sc = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, p_sc, 0)
        slabs = kq.kv_pool_scatter(pool_sc, [x0, x1], 0)
        ref_s0.append(_bits(x0))
        ref_s1.append(_bits(x1))
    mx.eval(*slabs)

    # 1-D gather (DFly2 split-row style) on row 0, with duplicates and -1 sentinel.
    idx_1d_np = np.array([0, 31, 32, 69, -1, 15, 69, -5], dtype=np.int32)
    idx_1d = mx.array(idx_1d_np, dtype=mx.int32)
    params_1d = mx.array([0, row_lens[0]], dtype=mx.int32)
    mx.eval(idx_1d, params_1d)
    pool_1d = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, params_1d, 0, 1
    )
    g0, g1 = kq.kv_pool_gather_rows(pool_1d, idx_1d)
    mx.eval(g0, g1)
    assert g0.shape == (1, 2, len(idx_1d_np), 16) and g0.dtype == dtype
    assert g1.shape == (1, 1, len(idx_1d_np), 24) and g1.dtype == mx.uint8
    for pos, r in enumerate(idx_1d_np):
        if r < 0:
            assert np.all(_bits(g0)[:, :, pos, :] == 0)
            assert np.all(_bits(g1)[:, :, pos, :] == 0)
        else:
            np.testing.assert_array_equal(
                _bits(g0)[:, :, pos, :], ref_s0[0][:, :, r, :]
            )
            np.testing.assert_array_equal(
                _bits(g1)[:, :, pos, :], ref_s1[0][:, :, r, :]
            )

    # 2-D batched gather across B=3 ragged rows (uint32 indices, no sentinel).
    idx_2d_np = np.stack(
        [rng.integers(0, ln, size=(12,), dtype=np.uint32) for ln in row_lens], axis=0
    )
    idx_2d = mx.array(idx_2d_np, dtype=mx.uint32)
    params_2d = mx.array([0, 1, 2, *row_lens], dtype=mx.int32)
    mx.eval(idx_2d, params_2d)
    pool_2d = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, params_2d, 0, 3
    )
    bg0, bg1 = kq.kv_pool_gather_rows(pool_2d, idx_2d)
    mx.eval(bg0, bg1)
    assert bg0.shape == (B, 2, 12, 16)
    assert bg1.shape == (B, 1, 12, 24)
    for b in range(B):
        for pos, r in enumerate(idx_2d_np[b]):
            np.testing.assert_array_equal(
                _bits(bg0)[b, :, pos, :], ref_s0[b][0, :, int(r), :]
            )
            np.testing.assert_array_equal(
                _bits(bg1)[b, :, pos, :], ref_s1[b][0, :, int(r), :]
            )


@pytest.mark.parametrize("ratio", [1, 4, 128])
def test_kv_pool_gather_rows_ds4_pooling_fp4_and_affine(ratio):
    """Covers DS4PoolingCache.gather_pooled shapes for both FP4 (uint8 codes,
    uint8 scales) and affine (uint32 pk, f16 sc, f16 bi) at tpr in {1, 4, 128}.
    """
    rng = np.random.default_rng(810 + ratio)
    P = 128
    B = 2
    n_pooled = [7, 5] if ratio == 128 else [40, 29]
    n_tok = [n * ratio for n in n_pooled]
    max_pages = max((t + P - 1) // P for t in n_tok)

    # FP4 2-stream pool: codes [1, P, 256] uint8, scales [1, P, 16] uint8.
    fp4_streams = [
        kq.KVStream(1, 256, ratio, mx.uint8),
        kq.KVStream(1, 16, ratio, mx.uint8),
    ]
    eps = [max_pages + 1, max_pages + 1]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps,
        pool_page_rows=P,
        streams=fp4_streams,
        table_rows=B,
        table_cols=max_pages + 2,
    )
    table = _assign_pages(rng, eps, B, max_pages + 2, [(t + P - 1) // P for t in n_tok])
    ref_c, ref_s = [], []
    for b in range(B):
        c = _rand_tensor(rng, (1, 1, n_pooled[b], 256), mx.uint8)
        s = _rand_tensor(rng, (1, 1, n_pooled[b], 16), mx.uint8)
        p_b = mx.array([b], dtype=mx.int32)
        mx.eval(c, s, p_b)
        slabs = kq.kv_pool_scatter(
            kq.KVPoolRef(slabs, eps, roffs, table, P, fp4_streams, p_b, 0),
            [c, s],
            0,
        )
        ref_c.append(np.array(c))
        ref_s.append(np.array(s))
    mx.eval(*slabs)

    topk_np = np.stack(
        [rng.integers(0, n_pooled[b], size=(4,), dtype=np.int32) for b in range(B)],
        axis=0,
    )
    topk_np[1, 3] = -1
    topk = mx.array(topk_np, dtype=mx.int32)
    params = mx.array([0, 1, *n_tok], dtype=mx.int32)
    mx.eval(topk, params)
    gc, gs = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, fp4_streams, params, 0, 2),
        topk,
    )
    mx.eval(gc, gs)
    assert gc.shape == (B, 1, 4, 256) and gs.shape == (B, 1, 4, 16)
    for b in range(B):
        for j, idx in enumerate(topk_np[b]):
            if idx < 0:
                assert np.all(np.array(gc)[b, 0, j] == 0)
                assert np.all(np.array(gs)[b, 0, j] == 0)
            else:
                np.testing.assert_array_equal(
                    np.array(gc)[b, 0, j], ref_c[b][0, 0, idx]
                )
                np.testing.assert_array_equal(
                    np.array(gs)[b, 0, j], ref_s[b][0, 0, idx]
                )

    # Affine 3-stream pool (uint32 pk, f16 sc, f16 bi) at the same ratio.
    aff_streams = [
        kq.KVStream(1, 32, ratio, mx.uint32),
        kq.KVStream(1, 4, ratio, mx.float16),
        kq.KVStream(1, 4, ratio, mx.float16),
    ]
    slabs_a, roffs_a, _ = _build_pool(
        extent_pages=eps,
        pool_page_rows=P,
        streams=aff_streams,
        table_rows=B,
        table_cols=max_pages + 2,
    )
    ref_a = []
    for b in range(B):
        pk = _rand_tensor(rng, (1, 1, n_pooled[b], 32), mx.uint32)
        sc = _rand_tensor(rng, (1, 1, n_pooled[b], 4), mx.float16)
        bi = _rand_tensor(rng, (1, 1, n_pooled[b], 4), mx.float16)
        p_b = mx.array([b], dtype=mx.int32)
        mx.eval(pk, sc, bi, p_b)
        slabs_a = kq.kv_pool_scatter(
            kq.KVPoolRef(slabs_a, eps, roffs_a, table, P, aff_streams, p_b, 0),
            [pk, sc, bi],
            0,
        )
        ref_a.append((_bits(pk), _bits(sc), _bits(bi)))
    mx.eval(*slabs_a)
    gpk, gsc, gbi = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs_a, eps, roffs_a, table, P, aff_streams, params, 0, 2),
        topk,
    )
    mx.eval(gpk, gsc, gbi)
    for b in range(B):
        for j, idx in enumerate(topk_np[b]):
            for got_arr, ref_arr in zip((gpk, gsc, gbi), ref_a[b], strict=True):
                if idx < 0:
                    assert np.all(_bits(got_arr)[b, 0, j] == 0)
                else:
                    np.testing.assert_array_equal(
                        _bits(got_arr)[b, 0, j], ref_arr[0, 0, idx]
                    )


def test_kv_pool_gather_rows_strided_empty_and_bounds_audit():
    """Tests strided/reversed indices, empty N=0, len_slot bounds vs 0xFF,
    poison page past ceil(row_end/spr), uint32 high-bit OOB, and unmapped pid."""
    rng = np.random.default_rng(912)
    P = 16
    streams = [kq.KVStream(2, 8, 2, mx.float16)]  # spr = 8 rows/page
    eps = [2, 2]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps,
        pool_page_rows=P,
        streams=streams,
        table_rows=3,
        table_cols=4,
    )
    # Row 0: 1 page mapped (rows 0..7), poison sentinel at page 1 (must not be read
    # when len_slot caps row_end <= 8), unmapped -1 at page 2.
    # Row 1: page 0 mapped, page 1 unmapped (-1).
    table = mx.array(
        [
            [_pid(0, 0), _pid(1, 99), -1, -1],
            [_pid(1, 1), -1, -1, -1],
            [_pid(0, 1), _pid(1, 0), -1, -1],
        ],
        dtype=mx.int32,
    )
    x0 = _rand_tensor(rng, (1, 2, 8, 8), mx.float16)
    x1 = _rand_tensor(rng, (1, 2, 8, 8), mx.float16)
    p0 = mx.array([0], dtype=mx.int32)
    p1 = mx.array([1], dtype=mx.int32)
    mx.eval(table, x0, x1, p0, p1)
    slabs = kq.kv_pool_scatter(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p0, 0), [x0], 0
    )
    slabs = kq.kv_pool_scatter(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p1, 0), [x1], 0
    )
    mx.eval(*slabs)

    # Strided 2-D reversed/stepped indices.
    raw_idx = mx.array([[7, 99, 3, 99, 0, 99], [5, 99, 2, 99, -1, 99]], dtype=mx.int32)
    params_len = mx.array([0, 1, 16, 16], dtype=mx.int32)  # 16 tok -> 8 rows each
    mx.eval(raw_idx, params_len)
    strided_idx = raw_idx[:, ::2][:, ::-1]  # [[0, 3, 7], [-1, 2, 5]]
    out_s = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params_len, 0, 2),
        strided_idx,
    )[0]
    mx.eval(out_s)
    np.testing.assert_array_equal(_bits(out_s)[0, :, 0, :], _bits(x0)[0, :, 0, :])
    np.testing.assert_array_equal(_bits(out_s)[0, :, 1, :], _bits(x0)[0, :, 3, :])
    np.testing.assert_array_equal(_bits(out_s)[0, :, 2, :], _bits(x0)[0, :, 7, :])
    assert np.all(_bits(out_s)[1, :, 0, :] == 0)
    np.testing.assert_array_equal(_bits(out_s)[1, :, 1, :], _bits(x1)[0, :, 2, :])
    np.testing.assert_array_equal(_bits(out_s)[1, :, 2, :], _bits(x1)[0, :, 5, :])

    # len_slot caps row 0 to 10 tokens (5 stream rows): index 4 valid, index 5 -> 0xFF,
    # index 8 (poison page 1) -> 0xFF without touching page 1, index -1 -> 0.
    params_cap = mx.array([0, 10], dtype=mx.int32)
    idx_cap = mx.array([4, 5, 8, -1], dtype=mx.int32)
    mx.eval(params_cap, idx_cap)
    out_cap = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params_cap, 0, 1),
        idx_cap,
    )[0]
    mx.eval(out_cap)
    np.testing.assert_array_equal(_bits(out_cap)[0, :, 0, :], _bits(x0)[0, :, 4, :])
    assert np.all(_bits(out_cap)[0, :, 1, :] == 0xFFFF)
    assert np.all(_bits(out_cap)[0, :, 2, :] == 0xFFFF)
    assert np.all(_bits(out_cap)[0, :, 3, :] == 0)

    # uint32 0xFFFFFFFF is large positive OOB -> 0xFF (never treated as -1 -> 0).
    idx_u32 = mx.array([0, 0xFFFFFFFF], dtype=mx.uint32)
    mx.eval(idx_u32)
    out_u32 = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params_cap, 0, 1),
        idx_u32,
    )[0]
    mx.eval(out_u32)
    np.testing.assert_array_equal(_bits(out_u32)[0, :, 0, :], _bits(x0)[0, :, 0, :])
    assert np.all(_bits(out_u32)[0, :, 1, :] == 0xFFFF)

    # Unmapped page (row 1 page 1 -> -1) with len_slot=-1, bad trow, or bad len -> 0xFF.
    idx_unmap = mx.array([0, 8], dtype=mx.int32)
    p_row1 = mx.array([1], dtype=mx.int32)
    p_bad_trow = mx.array([9], dtype=mx.int32)
    p_neg_len = mx.array([0, -4], dtype=mx.int32)
    mx.eval(idx_unmap, p_row1, p_bad_trow, p_neg_len)
    out_unmap = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_row1, 0, -1), idx_unmap
    )[0]
    out_bt = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_bad_trow, 0, -1), idx_unmap
    )[0]
    out_nl = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_neg_len, 0, 1), idx_unmap
    )[0]
    mx.eval(out_unmap, out_bt, out_nl)
    np.testing.assert_array_equal(_bits(out_unmap)[0, :, 0, :], _bits(x1)[0, :, 0, :])
    assert np.all(_bits(out_unmap)[0, :, 1, :] == 0xFFFF)
    assert np.all(_bits(out_bt) == 0xFFFF)
    assert np.all(_bits(out_nl) == 0xFFFF)

    # Empty N=0 (1-D and 2-D).
    e1 = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_row1, 0, -1),
        mx.zeros((0,), dtype=mx.int32),
    )[0]
    e2 = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params_len, 0, 2),
        mx.zeros((2, 0), dtype=mx.int32),
    )[0]
    mx.eval(e1, e2)
    assert e1.shape == (1, 2, 0, 8)
    assert e2.shape == (2, 2, 0, 8)


def test_kv_pool_gather_rows_cache_limit_zero_eager_and_compiled():
    rng = np.random.default_rng(955)
    P = 32
    streams = [kq.KVStream(2, 16, 1, mx.bfloat16), kq.KVStream(1, 8, 1, mx.uint8)]
    eps = [2, 2]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=2, table_cols=3
    )
    table = mx.array(
        [[_pid(0, 0), _pid(1, 1), -1], [_pid(1, 0), _pid(0, 1), -1]], mx.int32
    )
    params = mx.array([0, 1, 64, 64], dtype=mx.int32)
    mx.eval(table, params)

    def step(s0, s1, x0, x1, idx):
        p0 = kq.KVPoolRef([s0, s1], eps, roffs, table, P, streams, params, 0, 2)
        sc = kq.kv_pool_scatter(p0, [x0, x1], 0)
        p1 = kq.KVPoolRef(sc, eps, roffs, table, P, streams, params, 0, 2)
        return kq.kv_pool_gather_rows(p1, idx)

    use_compile = not os.environ.get("MLX_DISABLE_COMPILE")
    runners = [step, mx.compile(step)] if use_compile else [step]
    old = mx.set_cache_limit(0)
    try:
        for fn in runners:
            for _it in range(4):
                x0 = _rand_tensor(rng, (1, 2, 48, 16), mx.bfloat16)
                x1 = _rand_tensor(rng, (1, 1, 48, 8), mx.uint8)
                idx = mx.array(
                    rng.integers(0, 48, size=(10,), dtype=np.int32), dtype=mx.int32
                )
                mx.eval(x0, x1, idx)
                g0, g1 = fn(slabs[0], slabs[1], x0, x1, idx)
                mx.eval(g0, g1)
                idx_np = np.array(idx)
                np.testing.assert_array_equal(_bits(g0), _bits(x0)[:, :, idx_np, :])
                np.testing.assert_array_equal(_bits(g1), _bits(x1)[:, :, idx_np, :])
    finally:
        mx.set_cache_limit(old)


@_REQUIRES_METAL
def test_kv_pool_gather_rows_gpu_cpu_parity_and_direct_replay():
    rng = np.random.default_rng(981)
    P = 32
    streams = [kq.KVStream(2, 16, 4, mx.float16), kq.KVStream(1, 8, 4, mx.uint8)]
    eps = [2, 2]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=2, table_cols=3
    )
    table = mx.array(
        [[_pid(0, 0), _pid(1, 0), -1], [_pid(1, 1), _pid(0, 1), -1]], mx.int32
    )
    x0 = _rand_tensor(rng, (1, 2, 16, 16), mx.float16)
    x1 = _rand_tensor(rng, (1, 1, 16, 8), mx.uint8)
    p0 = mx.array([0], dtype=mx.int32)
    mx.eval(table, x0, x1, p0)
    slabs = kq.kv_pool_scatter(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p0, 0), [x0, x1], 0
    )
    mx.eval(*slabs)

    params = mx.array([0, 1, 64, 32], dtype=mx.int32)
    idx = mx.array([[0, 7, 8, 15, -1, 20], [0, 3, 7, 8, -1, 2]], dtype=mx.int32)
    mx.eval(params, idx)
    ref = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 2)
    g_gpu = kq.kv_pool_gather_rows(ref, idx)
    g_cpu = kq.kv_pool_gather_rows(ref, idx, stream=mx.cpu)
    mx.eval(*g_gpu, *g_cpu)
    for a, b in zip(g_gpu, g_cpu, strict=True):
        np.testing.assert_array_equal(_bits(a), _bits(b))

    # Direct replay with mutated params, indices, and moved slab base offsets.
    def fn(s0, s1, tab, prm, ind):
        pool = kq.KVPoolRef([s0, s1], eps, roffs, tab, P, streams, prm, 0, 2)
        return kq.kv_pool_gather_rows(pool, ind)

    idx_a = mx.array([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=mx.int32)
    idx_b = mx.array([[15, 10, -1, 0], [7, 6, 5, 4]], dtype=mx.int32)
    params_b = mx.array([0, 1, 48, 16], dtype=mx.int32)
    # Build moved-base views of the slabs (64B-aligned offset shift) in larger
    # backing buffers to verify direct-replay offset rebasing.
    moved_slabs = []
    for s in slabs:
        pad = mx.zeros((64,), dtype=mx.uint8)
        big = mx.concatenate([pad, s, pad])
        mx.eval(big)
        moved_slabs.append(big[64 : 64 + s.nbytes])
    mx.eval(idx_a, idx_b, params_b, *moved_slabs)
    was = kq.env_cache(True)
    h = None
    try:
        ins0 = [slabs[0], slabs[1], table, params, idx_a]
        h = kq.fuse_graph(ins0, fn(*ins0), direct=True)
        for s_pair, prm, ind in (
            (slabs, params, idx_a),
            (slabs, params_b, idx_b),
            (moved_slabs, params_b, idx_a),
            (moved_slabs, params, idx_b),
            (moved_slabs, params_b, idx_b),
        ):
            got = kq.fused_call(h, [s_pair[0], s_pair[1], table, prm, ind])
            want = fn(s_pair[0], s_pair[1], table, prm, ind)
            mx.eval(*got, *want)
            for a, b in zip(got, want, strict=True):
                np.testing.assert_array_equal(_bits(a), _bits(b))
        info = kq.fused_direct_info(h)
        assert info["state"] == "replay" and info["plain_runs"] == 0, info
        assert info["replays"] >= 3, info
    finally:
        if h is not None:
            kq.fuse_release(h)
        kq.env_cache(was)


def test_kv_pool_gather_rows_u32_highbit_unbounded():
    """len_slot=-1 with uint32 high-bit indices (0x80000000, 0xFFFFFFFF) must
    not sign-extend to negative zeros. They exceed table capacity and return 0xFF."""
    rng = np.random.default_rng(771)
    P = 16
    streams = [kq.KVStream(2, 8, 1, mx.float16)]
    eps = [2]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=1, table_cols=2
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    x0 = _rand_tensor(rng, (1, 2, 32, 8), mx.float16)
    p0 = mx.array([0], dtype=mx.int32)
    mx.eval(table, x0, p0)
    slabs = kq.kv_pool_scatter(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p0, 0), [x0], 0
    )
    mx.eval(*slabs)
    idx_u32 = mx.array([0, 0x80000000, 0xFFFFFFFF, 31], dtype=mx.uint32)
    mx.eval(idx_u32)
    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p0, 0, -1)
    out = kq.kv_pool_gather_rows(pool, idx_u32)[0]
    bits = _bits(out)
    np.testing.assert_array_equal(bits[:, :, 0, :], _bits(x0[:, :, 0, :]))
    np.testing.assert_array_equal(bits[:, :, 3, :], _bits(x0[:, :, 31, :]))
    assert np.all(bits[:, :, 1, :] == 0xFFFF)
    assert np.all(bits[:, :, 2, :] == 0xFFFF)


def test_kv_pool_gather_rows_guards():
    P = 16
    streams = [kq.KVStream(2, 8, 1, mx.float16)]
    eps = [2]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=2, table_cols=2
    )
    table = mx.array([[0, 1], [1, 0]], dtype=mx.int32)
    params = mx.array([0, 1, 16, 16], dtype=mx.int32)
    idx1 = mx.array([0, 1], dtype=mx.int32)
    idx2 = mx.array([[0, 1], [2, 3]], dtype=mx.int32)
    mx.eval(table, params, idx1, idx2)
    valid_pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 2)

    # Bad indices rank, dtype, batch size.
    with pytest.raises(ValueError, match="1-D"):
        kq.kv_pool_gather_rows(valid_pool, mx.array(0, dtype=mx.int32))
    with pytest.raises(ValueError, match="1-D"):
        kq.kv_pool_gather_rows(valid_pool, mx.zeros((1, 2, 2), dtype=mx.int32))
    for bad_dt in (mx.float16, mx.int64, mx.uint16):
        with pytest.raises(ValueError, match="int32 or uint32"):
            kq.kv_pool_gather_rows(valid_pool, mx.zeros((2,), dtype=bad_dt))
    with pytest.raises(ValueError, match="batch size"):
        kq.kv_pool_gather_rows(valid_pool, mx.zeros((0, 4), dtype=mx.int32))

    # params too short for row_slot + B or len_slot + B.
    p_short_row = mx.array([0], dtype=mx.int32)
    p_short_len = mx.array([0, 1, 16], dtype=mx.int32)
    mx.eval(p_short_row, p_short_len)
    with pytest.raises(ValueError, match="row_slot"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_short_row, 0, -1),
            idx2,
        )
    with pytest.raises(ValueError, match="len_slot"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p_short_len, 0, 2),
            idx2,
        )

    # Pool ref guards: slabs, extent_pages, streams, region_offsets, table, params.
    with pytest.raises(ValueError, match="1 to 16"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef([], [], [], table, P, streams, params, 0, -1), idx1
        )
    with pytest.raises(ValueError, match="1 to 16"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(
                [slabs[0]] * 17, [2] * 17, [0] * 17, table, P, streams, params, 0, -1
            ),
            idx1,
        )
    with pytest.raises(ValueError, match="extent_pages"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(slabs, [0], roffs, table, P, streams, params, 0, -1), idx1
        )
    with pytest.raises(ValueError, match="region_offsets"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(slabs, eps, [0, 0], table, P, streams, params, 0, -1), idx1
        )
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(slabs, eps, [1], table, P, streams, params, 0, -1), idx1
        )
    with pytest.raises(ValueError, match="exceeds slab"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(
                slabs, eps, [slabs[0].nbytes], table, P, streams, params, 0, -1
            ),
            idx1,
        )
    with pytest.raises(ValueError, match="divisible"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(
                slabs,
                eps,
                roffs,
                table,
                P,
                [kq.KVStream(2, 8, 3, mx.float16)],
                params,
                0,
                -1,
            ),
            idx1,
        )
    with pytest.raises(ValueError, match="1, 2 or 4 bytes"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(
                slabs,
                eps,
                roffs,
                table,
                P,
                [kq.KVStream(1, 2, 1, mx.int64)],
                params,
                0,
                -1,
            ),
            idx1,
        )
    with pytest.raises(ValueError, match="table"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(
                slabs, eps, roffs, mx.zeros((2,), mx.int32), P, streams, params, 0, -1
            ),
            idx1,
        )
    with pytest.raises(ValueError, match="params"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef(
                slabs, eps, roffs, table, P, streams, mx.zeros((2, 2), mx.int32), 0, -1
            ),
            idx1,
        )

    # Misaligned slab and lazy non-row-major slab/table/params caught at build or eval.
    misaligned = mx.zeros((slabs[0].nbytes + 4,), mx.uint8)[1 : slabs[0].nbytes + 1]
    mx.eval(misaligned)
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_gather_rows(
            kq.KVPoolRef([misaligned], eps, roffs, table, P, streams, params, 0, -1),
            idx1,
        )
    lazy_misaligned = (mx.zeros((slabs[0].nbytes + 4,), mx.uint8) + 0)[
        1 : slabs[0].nbytes + 1
    ]
    out_lm = kq.kv_pool_gather_rows(
        kq.KVPoolRef([lazy_misaligned], eps, roffs, table, P, streams, params, 0, -1),
        idx1,
    )
    with pytest.raises(ValueError, match="aligned"):
        mx.eval(*out_lm)
    lazy_bad_slab = (mx.zeros((2 * slabs[0].nbytes,), mx.uint8) + 0)[::2]
    out_ls = kq.kv_pool_gather_rows(
        kq.KVPoolRef([lazy_bad_slab], eps, roffs, table, P, streams, params, 0, -1),
        idx1,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_ls)
    lazy_bad_table = (mx.zeros((4, 2), mx.int32) + 0)[::2]
    out_lt = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, lazy_bad_table, P, streams, params, 0, -1),
        idx1,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_lt)
    lazy_bad_params = (mx.zeros((8,), mx.int32) + 0)[::2]
    out_lp = kq.kv_pool_gather_rows(
        kq.KVPoolRef(slabs, eps, roffs, table, P, streams, lazy_bad_params, 0, -1),
        idx1,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_lp)


# ---------------------------------------------------------------------------
# kv_pool_append negative trow / negative start_tok no-op rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_extents", [1, 4, 16])
@pytest.mark.parametrize(
    "lazy_params", [False, True], ids=["eval_params", "lazy_params"]
)
def test_kv_pool_append_negative_noop_rows_tpr4(n_extents, lazy_params):
    """QSA tpr=4 block stream pattern: rows with start_tok < 0 or trow < 0 are
    no-ops even when their table row is unmapped or shares a page with an active
    row, leaving all untouched slab bytes intact on both GPU and CPU."""
    rng = np.random.default_rng(1100 + n_extents * 17 + int(lazy_params))
    P = 32
    tpr = 4  # 8 block rows per page
    B = 4
    streams = [kq.KVStream(1, 16, tpr, mx.bfloat16)]
    min_pages = 4
    ep_each = max(1, (min_pages + n_extents - 1) // n_extents)
    eps = [ep_each for _ in range(n_extents)]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=4, table_cols=2
    )
    # Row 0: active (2 pages mapped).
    # Row 1: skipped via start_tok=-1 (table has unmapped -1 everywhere!).
    # Row 2: active (shares nothing with row 0; row 3 overlaps row 2's page id
    #        in table but is skipped via trow=-1 so must NOT trip overlap guard!).
    # Row 3: skipped via trow=-1.
    all_pids = [_pid(e, s) for e, ep in enumerate(eps) for s in range(ep)]
    rng.shuffle(all_pids)
    table = mx.array(
        [
            [all_pids[0], all_pids[1]],
            [-1, -1],
            [all_pids[2], all_pids[3]],
            [all_pids[2], -1],
        ],
        dtype=mx.int32,
    )
    # Pre-fill slabs with a known sentinel pattern so untouched bytes are verified.
    init_slabs = [
        mx.array(rng.integers(1, 200, size=s.shape, dtype=np.uint8)) for s in slabs
    ]
    x = _rand_tensor(rng, (B, 1, 2, 16), mx.bfloat16)  # 2 block rows = 8 tokens
    # Active: b=0 at start_tok=28 (straddles page 0 -> 1), b=2 at start_tok=4.
    # No-op: b=1 has start_tok=-1 (unaligned, unmapped table), b=3 has trow=-1.
    params = mx.array([0, 1, 2, -1, 28, -1, 4, 4], dtype=mx.int32)
    mx.eval(*init_slabs, table, x, params)

    before_bytes = [np.array(s).copy() for s in init_slabs]
    p_use = params + mx.array(0, dtype=mx.int32) if lazy_params else params
    out_slabs = kq.kv_pool_append(
        kq.KVPoolRef(init_slabs, eps, roffs, table, P, streams, p_use, 0, 4),
        [x],
    )
    mx.eval(*out_slabs)

    # Active rows 0 and 2 hold the appended block rows at exact positions.
    p_r0 = mx.array([0], dtype=mx.int32)
    p_r2 = mx.array([2], dtype=mx.int32)
    mx.eval(p_r0, p_r2)
    g0 = kq.kv_pool_gather(
        kq.KVPoolRef(out_slabs, eps, roffs, table, P, streams, p_r0, 0), 28, 8
    )[0]
    g2 = kq.kv_pool_gather(
        kq.KVPoolRef(out_slabs, eps, roffs, table, P, streams, p_r2, 0), 4, 8
    )[0]
    mx.eval(g0, g2)
    np.testing.assert_array_equal(_bits(g0), _bits(x[0:1]))
    np.testing.assert_array_equal(_bits(g2), _bits(x[2:3]))

    # Verify every byte outside the 4 written block rows stayed bit-identical.
    written_ranges: dict[int, list[tuple[int, int]]] = {}
    row_bytes = 16 * mx.bfloat16.size
    spr = P // tpr
    for pid, r_in_page in [
        (all_pids[0], 7),
        (all_pids[1], 0),
        (all_pids[2], 1),
        (all_pids[2], 2),
    ]:
        e = pid >> 20
        slot = pid & 0xFFFFF
        b0 = roffs[e] + (slot * spr + r_in_page) * row_bytes
        written_ranges.setdefault(e, []).append((b0, b0 + row_bytes))
    for e, (bef, aft_arr) in enumerate(zip(before_bytes, out_slabs, strict=True)):
        aft = np.array(aft_arr)
        mask = np.ones(bef.shape, dtype=bool)
        for lo, hi in written_ranges.get(e, []):
            mask[lo:hi] = False
        np.testing.assert_array_equal(aft[mask], bef[mask])


@_REQUIRES_METAL
def test_kv_pool_append_negative_noop_gpu_cpu_parity():
    rng = np.random.default_rng(1155)
    P = 32
    streams = [kq.KVStream(1, 16, 4, mx.float16)]
    eps = [2]
    slabs_g, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=3, table_cols=2
    )
    slabs_c = [mx.array(np.array(s)) for s in slabs_g]
    table = mx.array([[0, 1], [-1, -1], [1, -1]], dtype=mx.int32)
    x = _rand_tensor(rng, (3, 1, 1, 16), mx.float16)
    params = mx.array([0, 1, -2, 8, -1, 0], dtype=mx.int32)
    mx.eval(*slabs_g, *slabs_c, table, x, params)

    out_g = kq.kv_pool_append(
        kq.KVPoolRef(slabs_g, eps, roffs, table, P, streams, params, 0, 3), [x]
    )
    out_c = kq.kv_pool_append(
        kq.KVPoolRef(slabs_c, eps, roffs, table, P, streams, params, 0, 3),
        [x],
        stream=mx.cpu,
    )
    mx.eval(*out_g, *out_c)
    np.testing.assert_array_equal(np.array(out_g[0]), np.array(out_c[0]))


def test_kv_pool_append_positive_guards_still_reject():
    """Negative trow/start_tok are no-ops, while positive OOB trow, positive OOB
    start_tok, positive misaligned start_tok, unmapped active pages, and active
    overlaps must still raise ValueError."""
    P = 32
    streams = [kq.KVStream(1, 16, 4, mx.float16)]
    eps = [2]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=2, table_cols=2
    )
    table = mx.array([[0, 1], [1, -1]], dtype=mx.int32)
    x = mx.zeros((2, 1, 1, 16), dtype=mx.float16)
    mx.eval(table, x)

    for bad_params, pat in [
        ([0, 2, 0, 0], "out of table row bounds"),  # positive OOB trow (active)
        ([0, 1, 64, -1], "exceeds table capacity"),  # positive OOB start_tok + count
        ([0, 1, 2, -1], "divisible by stream.tokens_per_row"),  # misaligned positive
        ([0, 1, -1, 32], "must be mapped"),  # active row 1 hits -1 at page 1
        ([0, 1, 32, 0], "overlapping rows"),  # active rows both write pid 1 row 0
    ]:
        p = mx.array(bad_params, dtype=mx.int32)
        mx.eval(p)
        with pytest.raises(ValueError, match=pat):
            kq.kv_pool_append(
                kq.KVPoolRef(slabs, eps, roffs, table, P, streams, p, 0, 2), [x]
            )


@pytest.mark.parametrize("lazy_params", [False, True], ids=["eval", "lazy"])
def test_kv_pool_append_oob_trow_with_negative_start_is_noop(lazy_params):
    """A row with start_tok < 0 is a no-op even if trow >= table_rows, on both
    eager and lazy params."""
    rng = np.random.default_rng(1199 + int(lazy_params))
    P = 32
    streams = [kq.KVStream(1, 16, 4, mx.float16)]
    eps = [2]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=2, table_cols=2
    )
    init_slab = mx.array(rng.integers(1, 200, size=slabs[0].shape, dtype=np.uint8))
    table = mx.array([[0, 1], [1, -1]], dtype=mx.int32)
    x = _rand_tensor(rng, (2, 1, 1, 16), mx.float16)
    # Row 0: active (trow=0, start_tok=0). Row 1: trow=2 (== T), start_tok=-1 -> no-op.
    p = mx.array([0, 2, 0, -1], dtype=mx.int32)
    mx.eval(init_slab, table, x, p)
    before = np.array(init_slab).copy()
    p_in = p + mx.array(0, dtype=mx.int32) if lazy_params else p
    out_slabs = kq.kv_pool_append(
        kq.KVPoolRef([init_slab], eps, roffs, table, P, streams, p_in, 0, 2), [x]
    )
    mx.eval(*out_slabs)
    # Row 0 was written; bytes outside row 0 block 0 remain untouched.
    p_r0 = mx.array([0], dtype=mx.int32)
    mx.eval(p_r0)
    g0 = kq.kv_pool_gather(
        kq.KVPoolRef(out_slabs, eps, roffs, table, P, streams, p_r0, 0), 0, 4
    )[0]
    mx.eval(g0)
    np.testing.assert_array_equal(_bits(g0), _bits(x[0:1]))
    row_bytes = 16 * mx.float16.size
    aft = np.array(out_slabs[0])
    lo, hi = roffs[0], roffs[0] + row_bytes
    np.testing.assert_array_equal(aft[:lo], before[:lo])
    np.testing.assert_array_equal(aft[hi:], before[hi:])


def test_kv_pool_gather_rows_misaligned_indices_guard():
    """Byte-misaligned int32 indices (offset % 4 != 0) must be rejected at
    build time (evaluated) and at eval time on both GPU and CPU (lazy)."""
    P = 16
    streams = [kq.KVStream(1, 8, 1, mx.float16)]
    eps = [1]
    slabs, roffs, _ = _build_pool(
        extent_pages=eps, pool_page_rows=P, streams=streams, table_rows=1, table_cols=1
    )
    table = mx.array([[0]], dtype=mx.int32)
    params = mx.array([0, P], dtype=mx.int32)
    u8_eval = mx.zeros((16,), dtype=mx.uint8)
    mx.eval(table, params, u8_eval)
    pool = kq.KVPoolRef(slabs, eps, roffs, table, P, streams, params, 0, 1)

    # 1. Build-time guard: evaluated byte-misaligned view (offset == 2).
    bad_eval = u8_eval[2:10].view(mx.int32, stream=mx.cpu)
    mx.eval(bad_eval)
    assert kq.buffer_id(bad_eval) == kq.buffer_id(u8_eval)
    with pytest.raises(ValueError, match="4-byte aligned"):
        kq.kv_pool_gather_rows(pool, bad_eval)

    # 2. Eval-time guard on default device (GPU on Mac, CPU under KQUANT_FORCE_CPU=1).
    bad_lazy_def = (u8_eval + mx.array(0, dtype=mx.uint8))[2:10].view(
        mx.int32, stream=mx.cpu
    )
    out_def = kq.kv_pool_gather_rows(pool, bad_lazy_def)
    with pytest.raises(ValueError, match="4-byte aligned"):
        mx.eval(*out_def)

    # 3. Explicit CPU eval-time guard when running on Metal Macs.
    if _HAS_METAL:
        bad_lazy_cpu = (u8_eval + mx.array(0, dtype=mx.uint8))[2:10].view(
            mx.int32, stream=mx.cpu
        )
        out_cpu = kq.kv_pool_gather_rows(pool, bad_lazy_cpu, stream=mx.cpu)
        with pytest.raises(ValueError, match="4-byte aligned"):
            mx.eval(*out_cpu)
