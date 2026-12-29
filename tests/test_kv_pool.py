"""Paged KV pool ops: kv_pool_view, gather, scatter, copy_rows, and fill.

Covers:
- Multi-stream gather, scatter, copy_rows, and fill on 1 and 16 extents across
  float16, bfloat16, float32, uint8, and uint32 streams.
- Pooled streams with tokens_per_row > 1 alongside tokens_per_row == 1.
- Non-zero slab offsets, transposed scatter inputs, self-aliasing scatter,
  unmapped (-1) table entries, and intra-/inter-extent page moves.
- Explicit CPU path parity against the default device.
- 64-bit byte offsets past 4 GiB (gated on KQUANT_BIG_TESTS).
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

SLOT_BITS = 20


def _pid(ext: int, slot: int) -> int:
    return (ext << SLOT_BITS) | slot


def _bits(a):
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16))
    return np.array(a)


def _rand(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    if dtype == mx.uint8:
        return mx.array(rng.integers(0, 256, size=shape, dtype=np.uint8))
    if dtype == mx.uint32:
        return mx.array(rng.integers(0, 2**31, size=shape, dtype=np.uint32))
    return mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)


def _build_pool(extent_pages, P, streams, table_rows=4, table_cols=32):
    """Allocate flat uint8 slabs with 64-byte aligned stream regions."""
    slabs = []
    region_offsets = []
    for ep in extent_pages:
        off = 0
        for st in streams:
            off = (off + 63) & ~63
            region_offsets.append(off)
            rows_e = ep * (P // st.tokens_per_row)
            off += st.heads * rows_e * st.width * st.dtype.size
        slab = mx.zeros((off,), dtype=mx.uint8)
        mx.eval(slab)
        slabs.append(slab)
    arr, mv = kq.arena_alloc([table_rows, table_cols], 4)
    host_table = np.frombuffer(mv, dtype=np.int32).reshape(table_rows, table_cols)
    host_table[...] = -1
    table = arr.view(mx.int32)
    return slabs, region_offsets, table, arr, mv, host_table


@pytest.mark.parametrize("n_extents", [1, 16])
def test_multi_stream_scatter_and_gather(n_extents):
    P = 128
    streams = [
        kq.KVStream(4, 32, 1, mx.bfloat16),  # K
        kq.KVStream(4, 32, 1, mx.float16),  # V
        kq.KVStream(2, 16, 1, mx.float32),  # fp32 indexer
        kq.KVStream(2, 24, 1, mx.uint8),  # 1-byte stream
        kq.KVStream(2, 8, 4, mx.uint32),  # pooled stream (tokens_per_row=4)
    ]
    extent_pages = [24] if n_extents == 1 else [2 + (e % 3) for e in range(n_extents)]
    n_pages = 20
    slabs, roffs, table, _arr, _mv, host_table = _build_pool(
        extent_pages, P, streams, table_rows=3, table_cols=n_pages + 4
    )

    # Spread logical pages across all extents and shuffled slots on table row 1.
    rng = np.random.default_rng(7 + n_extents)
    all_pids = [_pid(e, s) for e, ep in enumerate(extent_pages) for s in range(ep)]
    chosen = rng.choice(all_pids, size=n_pages, replace=False)
    trow = 1
    host_table[trow, :n_pages] = chosen.astype(np.int32)
    params = mx.array([0, trow, n_pages * P], dtype=mx.int32)
    mx.eval(params)

    pool = kq.KVPoolRef(
        slabs=slabs,
        extent_pages=extent_pages,
        region_offsets=roffs,
        table=table,
        pool_page_rows=P,
        streams=streams,
        params=params,
        row_slot=1,
        len_slot=2,
    )

    total_tokens = n_pages * P - 16
    xs = [
        _rand(
            (1, st.heads, total_tokens // st.tokens_per_row, st.width),
            st.dtype,
            100 + i,
        )
        for i, st in enumerate(streams)
    ]
    # Also test a transposed scatter input on stream 0.
    xs_in = list(xs)
    xs_in[0] = xs[0].transpose(0, 2, 1, 3)
    mx.eval(*xs_in)
    xs_in[0] = xs_in[0].transpose(0, 2, 1, 3)

    # Scatter in two chunks at non-page-aligned start.
    split = 3 * P + 20  # divisible by 4 (max tokens_per_row)
    part1 = [
        x[:, :, : split // st.tokens_per_row, :]
        for x, st in zip(xs_in, streams, strict=True)
    ]
    part2 = [
        x[:, :, split // st.tokens_per_row :, :]
        for x, st in zip(xs_in, streams, strict=True)
    ]
    slabs1 = kq.kv_pool_scatter(pool, part1, 0)
    mx.eval(*slabs1)
    for a, b in zip(slabs1, slabs, strict=True):
        assert kq.buffer_id(a) == kq.buffer_id(b)

    pool2 = kq.KVPoolRef(
        slabs=slabs1,
        extent_pages=extent_pages,
        region_offsets=roffs,
        table=table,
        pool_page_rows=P,
        streams=streams,
        params=params,
        row_slot=1,
        len_slot=2,
    )
    slabs2 = kq.kv_pool_scatter(pool2, part2, split)
    mx.eval(*slabs2)

    pool3 = kq.KVPoolRef(
        slabs=slabs2,
        extent_pages=extent_pages,
        region_offsets=roffs,
        table=table,
        pool_page_rows=P,
        streams=streams,
        params=params,
        row_slot=1,
        len_slot=2,
    )
    # Full gather matches original xs bit-for-bit.
    got = kq.kv_pool_gather(pool3, 0, total_tokens)
    mx.eval(*got)
    for g, ref in zip(got, xs, strict=True):
        np.testing.assert_array_equal(_bits(g), _bits(ref))

    # Sub-range gather across multiple pages and extents.
    sub_start = P + 12
    sub_count = 5 * P + 24
    got_sub = kq.kv_pool_gather(pool3, sub_start, sub_count)
    mx.eval(*got_sub)
    for g, ref, st in zip(got_sub, xs, streams, strict=True):
        r0 = sub_start // st.tokens_per_row
        rc = sub_count // st.tokens_per_row
        np.testing.assert_array_equal(_bits(g), _bits(ref[:, :, r0 : r0 + rc, :]))

    # Unmapped page returns 0xFF bytes on gather (NaN in float streams, all
    # bits set in integer streams) on both default device and CPU.
    unmapped = kq.kv_pool_gather(pool3, n_pages * P, 16)
    unmapped_cpu = kq.kv_pool_gather(pool3, n_pages * P, 16, stream=mx.cpu)
    mx.eval(*unmapped, *unmapped_cpu)
    for u, uc, st in zip(unmapped, unmapped_cpu, streams, strict=True):
        all_ff = {1: 0xFF, 2: 0xFFFF, 4: 0xFFFFFFFF}[st.dtype.size]
        u_dt = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32}[st.dtype.size]
        if st.dtype in (mx.float16, mx.bfloat16, mx.float32):
            assert bool(mx.all(mx.isnan(u)).item())
            assert bool(mx.all(mx.isnan(uc)).item())
        assert np.all(np.array(u.view(u_dt)) == all_ff)
        assert np.all(np.array(uc.view(u_dt)) == all_ff)

    # Explicit CPU gather matches GPU gather bit-for-bit.
    got_cpu = kq.kv_pool_gather(pool3, sub_start, sub_count, stream=mx.cpu)
    mx.eval(*got_cpu)
    for g, c in zip(got_sub, got_cpu, strict=True):
        np.testing.assert_array_equal(_bits(g), _bits(c))


@pytest.mark.parametrize("n_extents", [1, 16])
def test_copy_rows_and_fill(n_extents):
    P = 64
    streams = [
        kq.KVStream(4, 16, 1, mx.bfloat16),
        kq.KVStream(4, 16, 1, mx.float32),
        kq.KVStream(
            2, 7, 1, mx.uint8
        ),  # unaligned row_bytes (7) exercises unit_bytes=1
        kq.KVStream(2, 8, 4, mx.uint16),
    ]
    extent_pages = [8] if n_extents == 1 else [4 for _ in range(n_extents)]
    slabs, roffs, table, _arr, _mv, host_table = _build_pool(
        extent_pages, P, streams, table_rows=2, table_cols=8
    )

    if n_extents == 1:
        src_pages = [_pid(0, 0), _pid(0, 1), _pid(0, 2)]
        dst_pages = [_pid(0, 4), _pid(0, 5), _pid(0, 6)]
    else:
        src_pages = [_pid(0, 0), _pid(n_extents - 1, 1), _pid(0, 2)]
        dst_pages = [_pid(n_extents - 1, 2), _pid(0, 3), _pid(n_extents - 1, 3)]
    host_table[0, :3] = np.array(src_pages, dtype=np.int32)
    host_table[1, :3] = np.array(dst_pages, dtype=np.int32)
    params = mx.array([0, 1], dtype=mx.int32)
    mx.eval(params)

    pool_src = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, params, row_slot=0
    )
    xs = [
        _rand((1, st.heads, (3 * P) // st.tokens_per_row, st.width), st.dtype, 200 + i)
        for i, st in enumerate(streams)
    ]
    mx.eval(*xs)
    slabs = kq.kv_pool_scatter(pool_src, xs, 0)
    mx.eval(*slabs)

    # Copy full page 0, partial page 1 (24 rows), and full page 2.
    moves = mx.array(
        [
            [src_pages[0], dst_pages[0], P],
            [src_pages[1], dst_pages[1], 24],
            [src_pages[2], dst_pages[2], P],
        ],
        dtype=mx.int32,
    )
    mx.eval(moves)
    slabs = kq.kv_pool_copy_rows(slabs, extent_pages, roffs, streams, moves, P)
    mx.eval(*slabs)

    pool_dst = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, params, row_slot=1
    )
    got_dst = kq.kv_pool_gather(pool_dst, 0, 3 * P)
    mx.eval(*got_dst)
    for g, ref, st in zip(got_dst, xs, streams, strict=True):
        spr = P // st.tokens_per_row
        partial = 24 // st.tokens_per_row
        np.testing.assert_array_equal(
            _bits(g[:, :, :spr, :]), _bits(ref[:, :, :spr, :])
        )
        np.testing.assert_array_equal(
            _bits(g[:, :, spr : spr + partial, :]),
            _bits(ref[:, :, spr : spr + partial, :]),
        )
        # Rows past 24 on page 1 stayed zero in dst.
        assert np.all(_bits(g[:, :, spr + partial : 2 * spr, :]) == 0)
        np.testing.assert_array_equal(
            _bits(g[:, :, 2 * spr : 3 * spr, :]),
            _bits(ref[:, :, 2 * spr : 3 * spr, :]),
        )

    # Fill [16, 48) on dst_pages[0] and full dst_pages[2] with 0xFF (NaN in floats).
    ranges = mx.array(
        [
            [dst_pages[0], 16, 32],
            [dst_pages[2], 0, P],
        ],
        dtype=mx.int32,
    )
    mx.eval(ranges)
    slabs = kq.kv_pool_fill(slabs, extent_pages, roffs, streams, ranges, P)
    mx.eval(*slabs)

    pool_after = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, P, streams, params, row_slot=1
    )
    got_after = kq.kv_pool_gather(pool_after, 0, 3 * P)
    mx.eval(*got_after)
    for g, ref, st in zip(got_after, xs, streams, strict=True):
        spr = P // st.tokens_per_row
        r0 = 16 // st.tokens_per_row
        r1 = 48 // st.tokens_per_row
        # Untouched prefix and suffix of page 0 remain intact.
        np.testing.assert_array_equal(_bits(g[:, :, :r0, :]), _bits(ref[:, :, :r0, :]))
        np.testing.assert_array_equal(
            _bits(g[:, :, r1:spr, :]), _bits(ref[:, :, r1:spr, :])
        )
        # Filled slices have every byte equal to 0xFF (NaN in float streams).
        filled0 = g[:, :, r0:r1, :]
        filled2 = g[:, :, 2 * spr : 3 * spr, :]
        if st.dtype in (mx.float16, mx.bfloat16, mx.float32):
            assert bool(mx.all(mx.isnan(filled0)).item())
            assert bool(mx.all(mx.isnan(filled2)).item())
        all_ff = {1: 0xFF, 2: 0xFFFF, 4: 0xFFFFFFFF}[st.dtype.size]
        u = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32}[st.dtype.size]
        assert np.all(np.array(filled0.view(u)) == all_ff)
        assert np.all(np.array(filled2.view(u)) == all_ff)


def test_copy_rows_and_fill_cpu_explicit():
    P = 32
    streams = [
        kq.KVStream(2, 16, 1, mx.float16),
        kq.KVStream(2, 5, 1, mx.uint8),
    ]
    extent_pages = [3, 3]
    slabs, roffs, table, _arr, _mv, host_table = _build_pool(
        extent_pages, P, streams, table_rows=2, table_cols=4
    )
    host_table[0, 0] = _pid(0, 1)
    host_table[1, 0] = _pid(1, 2)
    params = mx.array([0, 1], dtype=mx.int32)
    mx.eval(params)

    xs = [
        _rand((1, st.heads, P, st.width), st.dtype, 300 + i)
        for i, st in enumerate(streams)
    ]
    mx.eval(*xs)
    pool0 = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 0)
    slabs = kq.kv_pool_scatter(pool0, xs, 0, stream=mx.cpu)
    mx.eval(*slabs)

    moves = mx.array([[_pid(0, 1), _pid(1, 2), P]], dtype=mx.int32)
    slabs = kq.kv_pool_copy_rows(
        slabs, extent_pages, roffs, streams, moves, P, stream=mx.cpu
    )
    mx.eval(*slabs)

    pool1 = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 1)
    got = kq.kv_pool_gather(pool1, 0, P, stream=mx.cpu)
    mx.eval(*got)
    for g, ref in zip(got, xs, strict=True):
        np.testing.assert_array_equal(_bits(g), _bits(ref))

    ranges = mx.array([[_pid(1, 2), 4, 8]], dtype=mx.int32)
    slabs = kq.kv_pool_fill(
        slabs, extent_pages, roffs, streams, ranges, P, stream=mx.cpu
    )
    mx.eval(*slabs)
    pool2 = kq.KVPoolRef(slabs, extent_pages, roffs, table, P, streams, params, 1)
    got2 = kq.kv_pool_gather(pool2, 0, P, stream=mx.cpu)
    mx.eval(*got2)
    assert bool(mx.all(mx.isnan(got2[0][:, :, 4:12, :])).item())
    assert np.all(_bits(got2[1][:, :, 4:12, :]) == 0xFF)


def test_kv_pool_view_with_nonzero_slab_offset():
    # A sub-sliced slab with non-zero slab.offset() must compose cleanly with
    # region_offset and row0 across dtypes.
    P, extent_pages, H, D = 16, 2, 2, 16
    spec = kq.KVStream(H, D, 1, mx.bfloat16)
    region_bytes = H * extent_pages * P * D * 2
    backing = _rand((256 + 2 * region_bytes,), mx.uint8, seed=77)
    mx.eval(backing)
    slab = backing[128 : 128 + 2 * region_bytes]
    mx.eval(slab)

    v = kq.kv_pool_view(slab, extent_pages, P, spec, region_bytes, 5, 7)
    mx.eval(v)
    assert kq.buffer_id(v) == kq.buffer_id(backing)
    # Build expected view directly from backing bytes.
    raw = np.array(backing)[128 + region_bytes : 128 + 2 * region_bytes]
    arr = np.frombuffer(raw.tobytes(), dtype=np.uint16).reshape(
        1, H, extent_pages * P, D
    )
    np.testing.assert_array_equal(_bits(v), arr[:, :, 5:12, :])


def test_scatter_self_aliasing_safe():
    P, extent_pages, H, D = 16, 4, 2, 16
    streams = [kq.KVStream(H, D, 1, mx.float32)]
    slabs, roffs, table, _arr, _mv, host_table = _build_pool(
        [extent_pages], P, streams, table_rows=1, table_cols=4
    )
    host_table[0, 0] = _pid(0, 0)
    host_table[0, 1] = _pid(0, 1)
    params = mx.array([0], dtype=mx.int32)
    mx.eval(params)

    pool = kq.KVPoolRef(slabs, [extent_pages], roffs, table, P, streams, params, 0)
    x0 = _rand((1, H, P, D), mx.float32, seed=91)
    mx.eval(x0)
    slabs = kq.kv_pool_scatter(pool, [x0], 0)
    mx.eval(*slabs)

    # Scatter a view of page 0 into page 1 of the same slab (self-aliasing).
    src_view = kq.kv_pool_view(slabs[0], extent_pages, P, streams[0], roffs[0], 0, P)
    mx.eval(src_view)
    pool2 = kq.KVPoolRef(slabs, [extent_pages], roffs, table, P, streams, params, 0)
    slabs = kq.kv_pool_scatter(pool2, [src_view], P)
    mx.eval(*slabs)

    pool3 = kq.KVPoolRef(slabs, [extent_pages], roffs, table, P, streams, params, 0)
    got = kq.kv_pool_gather(pool3, P, P)
    mx.eval(*got)
    np.testing.assert_array_equal(_bits(got[0]), _bits(x0))


def test_scatter_cross_stream_aliasing_and_negative_strides():
    # Stream 1 reads a view of stream 0 on the same slab while stream 0
    # overwrites that region in the same scatter call. Both GPU and CPU must
    # snapshot aliasing inputs before any stream writes.
    P, ep, H, D = 16, 2, 2, 8
    st = kq.KVStream(H, D, 1, mx.float32)
    streams = [st, st]
    for device in (mx.default_device(), mx.cpu):
        slabs, roffs, table, _arr, _mv, host_table = _build_pool(
            [ep], P, streams, table_rows=1, table_cols=2
        )
        host_table[0, 0] = _pid(0, 0)
        params = mx.array([0], dtype=mx.int32)
        mx.eval(params)
        pool = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 0)

        init0 = _rand((1, H, P, D), mx.float32, seed=92)
        init1 = _rand((1, H, P, D), mx.float32, seed=93)
        mx.eval(init0, init1)
        slabs = kq.kv_pool_scatter(pool, [init0, init1], 0, stream=device)
        mx.eval(*slabs)

        # Now stream 0 writes fresh data into page 0 while stream 1 reads a view
        # of stream 0's pre-scatter page 0, and also exercise negative strides.
        new0_base = _rand((1, H, P, D), mx.float32, seed=94)
        mx.eval(new0_base)
        new0_rev = new0_base[:, :, ::-1, :]
        view_of_s0 = kq.kv_pool_view(slabs[0], ep, P, st, roffs[0], 0, P, stream=device)
        mx.eval(new0_rev, view_of_s0)

        pool2 = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 0)
        slabs = kq.kv_pool_scatter(pool2, [new0_rev, view_of_s0], 0, stream=device)
        mx.eval(*slabs)

        pool3 = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 0)
        got0, got1 = kq.kv_pool_gather(pool3, 0, P, stream=device)
        mx.eval(got0, got1)
        np.testing.assert_array_equal(_bits(got0), _bits(new0_base)[:, :, ::-1, :])
        np.testing.assert_array_equal(_bits(got1), _bits(init0))


def test_empty_count_and_empty_ops():
    P = 32
    streams = [kq.KVStream(2, 16, 1, mx.bfloat16)]
    slabs, roffs, table, _arr, _mv, host_table = _build_pool(
        [2], P, streams, table_rows=1, table_cols=2
    )
    host_table[0, 0] = _pid(0, 0)
    params = mx.array([0], dtype=mx.int32)
    mx.eval(params)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, P, streams, params, 0)

    v0 = kq.kv_pool_view(slabs[0], 2, P, streams[0], roffs[0], 0, 0)
    g0 = kq.kv_pool_gather(pool, 0, 0)
    s0 = kq.kv_pool_scatter(pool, [mx.zeros((1, 2, 0, 16), mx.bfloat16)], 0)
    c0 = kq.kv_pool_copy_rows(slabs, [2], roffs, streams, mx.zeros((0, 3), mx.int32), P)
    f0 = kq.kv_pool_fill(slabs, [2], roffs, streams, mx.zeros((0, 3), mx.int32), P)
    mx.eval(v0, *g0, *s0, *c0, *f0)
    assert v0.shape == (1, 2, 0, 16)
    assert g0[0].shape == (1, 2, 0, 16)
    assert kq.buffer_id(s0[0]) == kq.buffer_id(slabs[0])
    assert kq.buffer_id(c0[0]) == kq.buffer_id(slabs[0])
    assert kq.buffer_id(f0[0]) == kq.buffer_id(slabs[0])


def test_noncontiguous_and_slab_aliasing_moves_and_ranges():
    # Exercises non-contiguous and slab-aliasing moves/ranges snapshot paths
    # on both default device and CPU.
    P, ep, H, D = 16, 4, 2, 8
    streams = [kq.KVStream(H, D, 1, mx.float16)]
    for device in (mx.default_device(), mx.cpu):
        slabs, roffs, table, _arr, _mv, host_table = _build_pool(
            [ep], P, streams, table_rows=2, table_cols=4
        )
        host_table[0, 0] = _pid(0, 0)
        host_table[1, 0] = _pid(0, 1)
        host_table[1, 1] = _pid(0, 2)
        params = mx.array([0, 1], dtype=mx.int32)
        mx.eval(params)

        x0 = _rand((1, H, P, D), mx.float16, seed=71)
        mx.eval(x0)
        pool0 = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 0)
        slabs = kq.kv_pool_scatter(pool0, [x0], 0, stream=device)
        mx.eval(*slabs)

        # Non-contiguous moves (strided slice along axis 0; invalid middle row
        # catches any code path that ignores strides).
        moves_padded = mx.array(
            [
                [_pid(0, 0), _pid(0, 1), P],
                [-1, -1, -1],
                [_pid(0, 0), _pid(0, 2), P],
            ],
            dtype=mx.int32,
        )
        mx.eval(moves_padded)
        moves_strided = moves_padded[::2]
        mx.eval(moves_strided)
        slabs = kq.kv_pool_copy_rows(
            slabs, [ep], roffs, streams, moves_strided, P, stream=device
        )
        mx.eval(*slabs)

        pool1 = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 1)
        got = kq.kv_pool_gather(pool1, 0, 2 * P, stream=device)
        mx.eval(*got)
        np.testing.assert_array_equal(_bits(got[0][:, :, :P, :]), _bits(x0))
        np.testing.assert_array_equal(_bits(got[0][:, :, P:, :]), _bits(x0))

        # Slab-aliasing ranges (stored inside an unused page of the slab itself).
        rng_vals = mx.array([[_pid(0, 1), 0, 4]], dtype=mx.int32)
        mx.eval(rng_vals)
        # Embed rng_vals into a scratch tail region of a larger slab.
        i32_spec = kq.KVStream(1, 3, 1, mx.int32)
        big_slab = mx.concatenate([slabs[0], mx.zeros((64,), dtype=mx.uint8)])
        mx.eval(big_slab)
        tail_off = slabs[0].nbytes
        tail_off = (tail_off + 3) & ~3
        tail_view = kq.kv_pool_view(
            big_slab, 1, 1, i32_spec, tail_off, 0, 1, stream=device
        )
        mx.eval(tail_view)
        tail_written = kq.kv_append_strided(
            tail_view, rng_vals.reshape(1, 1, 1, 3), 0, stream=device
        )
        mx.eval(tail_written)
        aliased_ranges = tail_written.reshape(1, 3)
        mx.eval(aliased_ranges)
        assert kq.buffer_id(aliased_ranges) == kq.buffer_id(big_slab)

        # Also test genuinely non-contiguous ranges (3 rows sliced [::2] -> 2
        # rows with stride (6, 1) and an invalid skipped middle row).
        out_slabs = kq.kv_pool_fill(
            [big_slab], [ep], roffs, streams, aliased_ranges, P, stream=device
        )
        mx.eval(*out_slabs)
        ranges_padded = mx.array(
            [
                [_pid(0, 2), 4, 4],
                [-1, -1, -1],
                [_pid(0, 2), 12, 2],
            ],
            dtype=mx.int32,
        )
        mx.eval(ranges_padded)
        ranges_strided = ranges_padded[::2]
        mx.eval(ranges_strided)
        out_slabs = kq.kv_pool_fill(
            out_slabs, [ep], roffs, streams, ranges_strided, P, stream=device
        )
        mx.eval(*out_slabs)

        pool2 = kq.KVPoolRef(out_slabs, [ep], roffs, table, P, streams, params, 1)
        got2 = kq.kv_pool_gather(pool2, 0, 2 * P, stream=device)
        mx.eval(*got2)
        assert bool(mx.all(mx.isnan(got2[0][:, :, :4, :])).item())
        np.testing.assert_array_equal(
            _bits(got2[0][:, :, 4:P, :]), _bits(x0[:, :, 4:, :])
        )
        np.testing.assert_array_equal(
            _bits(got2[0][:, :, P : P + 4, :]), _bits(x0[:, :, :4, :])
        )
        assert bool(mx.all(mx.isnan(got2[0][:, :, P + 4 : P + 8, :])).item())
        np.testing.assert_array_equal(
            _bits(got2[0][:, :, P + 8 : P + 12, :]), _bits(x0[:, :, 8:12, :])
        )
        assert bool(mx.all(mx.isnan(got2[0][:, :, P + 12 : P + 14, :])).item())
        np.testing.assert_array_equal(
            _bits(got2[0][:, :, P + 14 :, :]), _bits(x0[:, :, 14:, :])
        )


def test_lazy_computed_table_params_moves_and_ranges():
    # Valid lazily computed table, params, moves, and ranges (not evaluated
    # before op construction) must succeed through a single mx.eval on both
    # the default device and CPU.
    P, ep, H, D = 16, 4, 2, 8
    streams = [kq.KVStream(H, D, 1, mx.float16)]
    slab_bytes = H * ep * P * D * 2
    old_limit = mx.set_cache_limit(0)
    try:
        for device in (mx.default_device(), mx.cpu):
            for r in range(20):
                slab = mx.zeros((slab_bytes,), mx.uint8)
                x = _rand((1, H, P, D), mx.float16, seed=300 + r)
                mx.eval(slab, x)

                # Build table, params, moves, and ranges lazily via MLX ops.
                zero = mx.zeros((1,), dtype=mx.int32)
                t_row0 = mx.concatenate(
                    [
                        mx.array([_pid(0, 0)], dtype=mx.int32) + zero,
                        mx.array([_pid(0, 1)], dtype=mx.int32) + zero,
                    ]
                )
                t_row1 = mx.concatenate(
                    [
                        mx.array([_pid(0, 2)], dtype=mx.int32) + zero,
                        mx.array([_pid(0, 3)], dtype=mx.int32) + zero,
                    ]
                )
                lazy_table = mx.stack([t_row0, t_row1], axis=0)
                lazy_params = mx.concatenate([zero, zero + 1])
                lazy_moves = mx.array(
                    [[_pid(0, 0), _pid(0, 2), P]], dtype=mx.int32
                ) + mx.zeros((1, 3), dtype=mx.int32)
                lazy_ranges = mx.array([[_pid(0, 2), 4, 4]], dtype=mx.int32) + mx.zeros(
                    (1, 3), dtype=mx.int32
                )

                pool0 = kq.KVPoolRef(
                    [slab], [ep], [0], lazy_table, P, streams, lazy_params, 0
                )
                sc = kq.kv_pool_scatter(pool0, [x], 0, stream=device)
                cp = kq.kv_pool_copy_rows(
                    sc, [ep], [0], streams, lazy_moves, P, stream=device
                )
                fl = kq.kv_pool_fill(
                    cp, [ep], [0], streams, lazy_ranges, P, stream=device
                )
                pool1 = kq.KVPoolRef(
                    fl, [ep], [0], lazy_table, P, streams, lazy_params, 1
                )
                got = kq.kv_pool_gather(pool1, 0, P, stream=device)
                mx.eval(*got)

                np.testing.assert_array_equal(
                    _bits(got[0][:, :, :4, :]), _bits(x[:, :, :4, :])
                )
                assert bool(mx.all(mx.isnan(got[0][:, :, 4:8, :])).item())
                np.testing.assert_array_equal(
                    _bits(got[0][:, :, 8:, :]), _bits(x[:, :, 8:, :])
                )
    finally:
        mx.set_cache_limit(old_limit)


@pytest.mark.skipif(
    not os.environ.get("KQUANT_BIG_TESTS"),
    reason="allocates > 4 GiB slab (set KQUANT_BIG_TESTS=1 to run)",
)
def test_64bit_offsets_past_4gb():
    # Places the stream strictly past UINT32_MAX bytes (> 4 GiB) and verifies
    # view, kv_append_strided, gather, scatter, copy_rows, and fill all
    # address cleanly with 64-bit offsets (catching both signed 2 GiB and
    # unsigned 4 GiB truncation).
    P = 128
    H, D = 2, 64
    ep = 4
    stream_bytes = H * ep * P * D * 2
    high_off = (1 << 32) + 4096  # strictly > UINT32_MAX, 4096-byte aligned
    total_bytes = ((high_off + stream_bytes + 4095) // 4096) * 4096
    slab = mx.zeros((total_bytes // 4096, 4096), dtype=mx.uint8)
    mx.eval(slab)
    streams = [kq.KVStream(H, D, 1, mx.bfloat16)]
    roffs = [high_off]

    arr, mv = kq.arena_alloc([1, 4], 4)
    host_table = np.frombuffer(mv, dtype=np.int32).reshape(1, 4)
    host_table[0, 0] = _pid(0, 1)
    host_table[0, 1] = _pid(0, 3)
    table = arr.view(mx.int32)
    params = mx.array([0], dtype=mx.int32)
    mx.eval(params)

    x = _rand((1, H, P, D), mx.bfloat16, seed=99)
    mx.eval(x)
    pool = kq.KVPoolRef([slab], [ep], roffs, table, P, streams, params, 0)
    slabs = kq.kv_pool_scatter(pool, [x], 0)
    mx.eval(*slabs)

    # View + kv_append_strided past 4 GiB.
    v = kq.kv_pool_view(slabs[0], ep, P, streams[0], high_off, P, P)
    x_new = _rand((1, H, 2, D), mx.bfloat16, seed=100)
    mx.eval(v, x_new)
    v2 = kq.kv_append_strided(v, x_new, 5)
    mx.eval(v2)
    assert kq.buffer_id(v2) == kq.buffer_id(slab)

    # Copy page 1 -> page 3 and gather both.
    moves = mx.array([[_pid(0, 1), _pid(0, 3), P]], dtype=mx.int32)
    slabs = kq.kv_pool_copy_rows(slabs, [ep], roffs, streams, moves, P)
    mx.eval(*slabs)

    pool2 = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 0)
    got = kq.kv_pool_gather(pool2, 0, 2 * P)
    mx.eval(*got)
    exp = _bits(x).copy()
    exp[:, :, 5:7, :] = _bits(x_new)
    np.testing.assert_array_equal(_bits(got[0][:, :, :P, :]), exp)
    np.testing.assert_array_equal(_bits(got[0][:, :, P : 2 * P, :]), exp)

    # Fill [5, 7) on page 3 with 0xFF.
    ranges = mx.array([[_pid(0, 3), 5, 2]], dtype=mx.int32)
    slabs = kq.kv_pool_fill(slabs, [ep], roffs, streams, ranges, P)
    mx.eval(*slabs)
    pool3 = kq.KVPoolRef(slabs, [ep], roffs, table, P, streams, params, 0)
    got2 = kq.kv_pool_gather(pool3, P + 5, 2)
    mx.eval(*got2)
    assert bool(mx.all(mx.isnan(got2[0])).item())


def test_kv_pool_6stream_kv8_and_4stream_kvarn_transfers():
    """Verify scatter, append, gather, copy_rows, fill, and view on 6-stream
    kv8 (including D=64 scale width=1) and 4-stream asymmetric kvarn
    (P=256, tokens_per_row=128) across two extents."""
    # 1) 6-stream kv8 at D=64 (scale width=1, row_bytes=2)
    P_q8 = 32
    H_q8 = 4
    D_q8 = 64
    eps_q8 = [2, 2]
    streams_q8 = [
        kq.KVStream(H_q8, D_q8 // 4, 1, mx.uint32),
        kq.KVStream(H_q8, D_q8 // 64, 1, mx.float16),
        kq.KVStream(H_q8, D_q8 // 64, 1, mx.float16),
        kq.KVStream(H_q8, D_q8 // 4, 1, mx.uint32),
        kq.KVStream(H_q8, D_q8 // 64, 1, mx.float16),
        kq.KVStream(H_q8, D_q8 // 64, 1, mx.float16),
    ]
    slabs_q8 = []
    roffs_q8 = []
    for ep in eps_q8:
        cur = 0
        for st in streams_q8:
            cur = ((cur + 15) // 16) * 16
            roffs_q8.append(cur)
            cur += H_q8 * ep * P_q8 * st.width * st.dtype.size
        slabs_q8.append(mx.zeros((cur,), dtype=mx.uint8))
    table_q8 = mx.array(
        [[_pid(0, 0), _pid(1, 1)], [_pid(1, 0), _pid(0, 1)]], dtype=mx.int32
    )
    params_q8 = mx.array([0, 1, 48, 0], dtype=mx.int32)
    mx.eval(*slabs_q8, table_q8, params_q8)

    xs_q8 = [
        _rand((1, H_q8, 48, st.width), st.dtype, seed=10 + i)
        for i, st in enumerate(streams_q8)
    ]
    app_q8 = [
        _rand((1, H_q8, 4, st.width), st.dtype, seed=20 + i)
        for i, st in enumerate(streams_q8)
    ]
    mx.eval(*xs_q8, *app_q8)

    pool0 = kq.KVPoolRef(
        slabs_q8, eps_q8, roffs_q8, table_q8, P_q8, streams_q8, params_q8, 0, -1
    )
    slabs_q8 = kq.kv_pool_scatter(pool0, xs_q8, 0)
    pool_app = kq.KVPoolRef(
        slabs_q8, eps_q8, roffs_q8, table_q8, P_q8, streams_q8, params_q8, 0, 2
    )
    slabs_q8 = kq.kv_pool_append(pool_app, app_q8)
    moves_q8 = mx.array(
        [[_pid(0, 0), _pid(1, 0), P_q8], [_pid(1, 1), _pid(0, 1), 20]], dtype=mx.int32
    )
    slabs_q8 = kq.kv_pool_copy_rows(
        slabs_q8, eps_q8, roffs_q8, streams_q8, moves_q8, P_q8
    )
    pool1 = kq.KVPoolRef(
        slabs_q8, eps_q8, roffs_q8, table_q8, P_q8, streams_q8, params_q8, 1, -1
    )
    got_q8 = kq.kv_pool_gather(pool1, 0, 52)
    mx.eval(*got_q8)
    for i in range(6):
        exp = mx.concatenate([xs_q8[i], app_q8[i]], axis=2)
        np.testing.assert_array_equal(_bits(got_q8[i]), _bits(exp))

    # 2) 4-stream asymmetric kvarn (P=256, tpr=128, k_bits=6, v_bits=4, D=256)
    P_kv = 256
    H_kv = 2
    sl_kv = 2
    eps_kv = [2, 2]
    streams_kv = [
        kq.KVStream(H_kv, sl_kv * 512 * 6, 128, mx.uint32),
        kq.KVStream(H_kv, sl_kv * 384, 128, mx.float16),
        kq.KVStream(H_kv, sl_kv * 512 * 4, 128, mx.uint32),
        kq.KVStream(H_kv, sl_kv * 384, 128, mx.float16),
    ]
    slabs_kv = []
    roffs_kv = []
    for ep in eps_kv:
        cur = 0
        for st in streams_kv:
            cur = ((cur + 15) // 16) * 16
            roffs_kv.append(cur)
            cur += H_kv * ep * (P_kv // 128) * st.width * st.dtype.size
        slabs_kv.append(mx.zeros((cur,), dtype=mx.uint8))
    table_kv = mx.array(
        [[_pid(0, 1), _pid(1, 0)], [_pid(1, 1), _pid(0, 0)]], dtype=mx.int32
    )
    params_kv = mx.array([0, 1, 256, 0], dtype=mx.int32)
    mx.eval(*slabs_kv, table_kv, params_kv)

    # Scatter 2 records (256 tokens), append 1 record (128 tokens) at token 256.
    xs_kv = [
        _rand((1, H_kv, 2, st.width), st.dtype, seed=40 + i)
        for i, st in enumerate(streams_kv)
    ]
    app_kv = [
        _rand((1, H_kv, 1, st.width), st.dtype, seed=50 + i)
        for i, st in enumerate(streams_kv)
    ]
    mx.eval(*xs_kv, *app_kv)
    pool_kv0 = kq.KVPoolRef(
        slabs_kv, eps_kv, roffs_kv, table_kv, P_kv, streams_kv, params_kv, 0, -1
    )
    slabs_kv = kq.kv_pool_scatter(pool_kv0, xs_kv, 0)
    pool_kv_app = kq.KVPoolRef(
        slabs_kv, eps_kv, roffs_kv, table_kv, P_kv, streams_kv, params_kv, 0, 2
    )
    slabs_kv = kq.kv_pool_append(pool_kv_app, app_kv)
    moves_kv = mx.array(
        [[_pid(0, 1), _pid(1, 1), P_kv], [_pid(1, 0), _pid(0, 0), 128]], dtype=mx.int32
    )
    slabs_kv = kq.kv_pool_copy_rows(
        slabs_kv, eps_kv, roffs_kv, streams_kv, moves_kv, P_kv
    )
    # Fill record 1 of page (0, 0) (tokens [128, 256), unused by row 1's 3 records).
    ranges_kv = mx.array([[_pid(0, 0), 128, 128]], dtype=mx.int32)
    slabs_kv = kq.kv_pool_fill(slabs_kv, eps_kv, roffs_kv, streams_kv, ranges_kv, P_kv)
    pool_kv1 = kq.KVPoolRef(
        slabs_kv, eps_kv, roffs_kv, table_kv, P_kv, streams_kv, params_kv, 1, -1
    )
    got_kv = kq.kv_pool_gather(pool_kv1, 0, 384)
    mx.eval(*got_kv)
    for i in range(4):
        exp = mx.concatenate([xs_kv[i], app_kv[i]], axis=2)
        np.testing.assert_array_equal(_bits(got_kv[i]), _bits(exp))
    # Verify kv_pool_view of filled record 1 of page (0, 0) sees 0xFF.
    filled_ck = kq.kv_pool_view(
        slabs_kv[0], eps_kv[0], P_kv, streams_kv[0], roffs_kv[0], 1, 1
    )
    mx.eval(filled_ck)
    assert np.all(_bits(filled_ck) == 0xFFFFFFFF)
