"""Host input guards and cache-limit=0 eager/compiled stress for kv_pool ops.

Every host guard on kv_append_strided, kv_pool_view, kv_pool_gather,
kv_pool_scatter, kv_pool_copy_rows, and kv_pool_fill has inputs that trip it
in each way it can fail. Also exercises repeated calls under
mx.set_cache_limit(0), both eager and mx.compile, to verify no encoder
temporary races.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq


def _pid(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _bits(a):
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16))
    return np.array(a)


def _valid_pool(P=16, ep=2, H=2, D=8):
    st = kq.KVStream(H, D, 1, mx.float16)
    rbytes = H * ep * P * D * 2
    slab = mx.zeros((2 * rbytes,), dtype=mx.uint8)
    table = mx.array([[_pid(0, 0), _pid(0, 1)]], dtype=mx.int32)
    params = mx.array([0, P], dtype=mx.int32)
    mx.eval(slab, table, params)
    return slab, [ep], [0, rbytes], [st, st], table, params


# ---------------------------------------------------------------------------
# kv_append_strided guards
# ---------------------------------------------------------------------------


def test_kv_append_strided_stride_guards():
    H, cap, D = 4, 16, 8
    base = mx.zeros((1, H, 2 * cap, D * 2), dtype=mx.float16)
    x = mx.ones((1, H, 2, D), dtype=mx.float16)
    mx.eval(base, x)

    # strides[3] != 1 (non-unit inner dim)
    bad_d = base[:, :, :cap, ::2]
    mx.eval(bad_d)
    with pytest.raises(ValueError, match="strides"):
        kq.kv_append_strided(bad_d, x, 0)

    # strides[2] != width (strided rows)
    bad_row = base[:, :, ::2, :D]
    mx.eval(bad_row)
    with pytest.raises(ValueError, match="strides"):
        kq.kv_append_strided(bad_row, x, 0)

    # strides[1] < cap * width (overlapping / broadcast heads)
    single_head = mx.zeros((1, 1, cap, D), dtype=mx.float16)
    mx.eval(single_head)
    bad_head = mx.broadcast_to(single_head, (1, H, cap, D))
    mx.eval(bad_head)
    with pytest.raises(ValueError, match="strides"):
        kq.kv_append_strided(bad_head, x, 0)

    # strides[0] != H * head_stride
    flat = mx.zeros((4 * H * cap * D,), dtype=mx.float16)
    mx.eval(flat)
    head_stride = 2 * cap * D
    bad_batch = mx.as_strided(
        flat, [1, H, cap, D], [2 * H * head_stride, head_stride, D, 1], 0
    )
    mx.eval(bad_batch)
    with pytest.raises(ValueError, match="strides"):
        kq.kv_append_strided(bad_batch, x, 0)


def test_kv_append_strided_stride_guard_at_eval_when_lazy():
    # Unscheduled buf bypasses build-time check and must still fail at eval.
    H, cap, D = 2, 8, 8
    base = mx.zeros((1, H, 2 * cap, D), dtype=mx.float16)
    x = mx.ones((1, H, 1, D), dtype=mx.float16)
    mx.eval(base, x)
    lazy_bad = (base + 0)[:, :, ::2, :]
    out = kq.kv_append_strided(lazy_bad, x, 0)
    with pytest.raises(ValueError, match="strides"):
        mx.eval(out)


@pytest.mark.parametrize(
    "x_shape, x_dtype, offset, match",
    [
        ((1, 2, 1, 8), mx.float32, 0, "dtype"),
        ((1, 3, 1, 8), mx.float16, 0, "axes 0, 1 and 3"),
        ((1, 2, 1, 9), mx.float16, 0, "axes 0, 1 and 3"),
        ((2, 2, 1, 8), mx.float16, 0, "axes 0, 1 and 3"),
        ((1, 2, 2, 8), mx.float16, 15, "within buf"),
        ((1, 2, 1, 8), mx.float16, -1, "within buf"),
        ((2, 1, 8), mx.float16, 0, r"\[B, H, rows, D\]"),
    ],
)
def test_kv_append_strided_shape_dtype_bounds_guards(x_shape, x_dtype, offset, match):
    buf = mx.zeros((1, 2, 16, 8), dtype=mx.float16)
    mx.eval(buf)
    with pytest.raises(ValueError, match=match):
        kq.kv_append_strided(buf, mx.zeros(x_shape, x_dtype), offset)


def test_kv_append_strided_params_guards():
    buf = mx.zeros((1, 2, 16, 8), dtype=mx.float16)
    x = mx.ones((1, 2, 4, 8), dtype=mx.float16)
    mx.eval(buf, x)

    # Non-4-D buf
    buf3 = mx.zeros((2, 16, 8), dtype=mx.float16)
    mx.eval(buf3)
    with pytest.raises(ValueError, match=r"\[B, H, rows, D\]"):
        kq.kv_append_strided(buf3, x, 0)

    # Wrong params dtype, non-1-D params, negative offset_slot, OOB offset_slot
    p_f32 = mx.array([0], dtype=mx.float32)
    p_2d = mx.array([[0]], dtype=mx.int32)
    p_ok = mx.array([0], dtype=mx.int32)
    mx.eval(p_f32, p_2d, p_ok)
    with pytest.raises(ValueError, match="params"):
        kq.kv_append_strided(buf, x, 0, params=p_f32, offset_slot=0)
    with pytest.raises(ValueError, match="params"):
        kq.kv_append_strided(buf, x, 0, params=p_2d, offset_slot=0)
    with pytest.raises(ValueError, match="params"):
        kq.kv_append_strided(buf, x, 0, params=p_ok, offset_slot=-1)
    with pytest.raises(ValueError, match="params"):
        kq.kv_append_strided(buf, x, 0, params=p_ok, offset_slot=1)

    # Unevaluated params
    p_lazy = mx.array([0], dtype=mx.int32) + 1
    with pytest.raises(ValueError, match="evaluated"):
        kq.kv_append_strided(buf, x, 0, params=p_lazy, offset_slot=0)

    # Out-of-bounds and negative offset in params caught at eval
    p_oob = mx.array([14], dtype=mx.int32)
    p_neg = mx.array([-1], dtype=mx.int32)
    mx.eval(p_oob, p_neg)
    out = kq.kv_append_strided(buf, x, 0, params=p_oob, offset_slot=0)
    with pytest.raises(ValueError, match="within buf"):
        mx.eval(out)
    out_neg = kq.kv_append_strided(buf, x, 0, params=p_neg, offset_slot=0)
    with pytest.raises(ValueError, match="within buf"):
        mx.eval(out_neg)

    # Non-contiguous params caught by kq_param_value at eval
    p_strided = mx.array([0, 1, 2, 3], dtype=mx.int32)[::2]
    mx.eval(p_strided)
    out_sp = kq.kv_append_strided(buf, x, 0, params=p_strided, offset_slot=0)
    with pytest.raises(ValueError, match="contiguous"):
        mx.eval(out_sp)

    # Unsupported itemsize (8 bytes)
    buf64 = mx.zeros((1, 2, 16, 8), dtype=mx.uint64)
    x64 = mx.ones((1, 2, 1, 8), dtype=mx.uint64)
    mx.eval(buf64, x64)
    with pytest.raises(ValueError, match="1, 2 or 4"):
        kq.kv_append_strided(buf64, x64, 0)


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="direct replay requires the Metal device",
)
def test_kv_append_strided_param_ranges_out_of_bounds_refused():
    # param_ranges exceeding kq_param_site hi = cap - n must be refused by direct
    # replay so a replay can never write past buf.
    buf = mx.zeros((1, 2, 16, 8), dtype=mx.float16)
    x = mx.ones((1, 2, 4, 8), dtype=mx.float16)
    p = mx.array([2], dtype=mx.int32)
    mx.eval(buf, x, p)
    was = kq.env_cache(True)
    handle = None
    try:
        # cap - n == 12, so hi == 13 runs past the primitive's allowed range.
        handle = kq.fuse_graph(
            [buf, x, p],
            [kq.kv_append_strided(buf, x, 2, params=p, offset_slot=0)],
            direct=True,
            params=2,
            param_ranges=[(0, 0, 13)],
        )
        out = kq.fused_call(handle, [buf, x, p])[0]
        mx.eval(out)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "refused", info
        assert "range" in info["reason"], info
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was)


# ---------------------------------------------------------------------------
# kv_pool_view guards
# ---------------------------------------------------------------------------


def test_kv_pool_view_guards():
    slab, eps, roffs, streams, _, _ = _valid_pool()
    st = streams[0]

    # Bad extent_pages / pool_page_rows
    with pytest.raises(ValueError, match="extent_pages"):
        kq.kv_pool_view(slab, 0, 16, st, 0, 0, 4)
    with pytest.raises(ValueError, match="extent_pages"):
        kq.kv_pool_view(slab, (1 << 20) + 1, 16, st, 0, 0, 4)
    with pytest.raises(ValueError, match="pool_page_rows"):
        kq.kv_pool_view(slab, 2, 0, st, 0, 0, 4)

    # Bad stream descriptors (heads, width, tokens_per_row, divisibility, itemsize)
    with pytest.raises(ValueError, match="positive"):
        kq.kv_pool_view(slab, 2, 16, kq.KVStream(0, 8, 1, mx.float16), 0, 0, 4)
    with pytest.raises(ValueError, match="positive"):
        kq.kv_pool_view(slab, 2, 16, kq.KVStream(2, 0, 1, mx.float16), 0, 0, 4)
    with pytest.raises(ValueError, match="positive"):
        kq.kv_pool_view(slab, 2, 16, kq.KVStream(2, 8, 0, mx.float16), 0, 0, 4)
    with pytest.raises(ValueError, match="divisible"):
        kq.kv_pool_view(slab, 2, 16, kq.KVStream(2, 8, 3, mx.float16), 0, 0, 4)
    with pytest.raises(ValueError, match="1, 2 or 4"):
        kq.kv_pool_view(slab, 2, 16, kq.KVStream(2, 8, 1, mx.uint64), 0, 0, 4)

    # Misaligned or negative region_offset
    with pytest.raises(ValueError, match="region_offset"):
        kq.kv_pool_view(slab, 2, 16, st, -2, 0, 4)
    with pytest.raises(ValueError, match="region_offset"):
        kq.kv_pool_view(slab, 2, 16, st, 1, 0, 4)

    # Region past slab end
    with pytest.raises(ValueError, match="exceeds slab"):
        kq.kv_pool_view(slab, 2, 16, st, slab.nbytes, 0, 4)

    # [row0, row0 + rows) out of bounds and negative rows
    with pytest.raises(ValueError, match="extent_rows"):
        kq.kv_pool_view(slab, 2, 16, st, 0, -1, 4)
    with pytest.raises(ValueError, match="extent_rows"):
        kq.kv_pool_view(slab, 2, 16, st, 0, 0, -1)
    with pytest.raises(ValueError, match="extent_rows"):
        kq.kv_pool_view(slab, 2, 16, st, 0, 30, 4)

    # Non-contiguous slab (evaluated and lazy)
    strided_slab = mx.zeros((4 * slab.nbytes,), dtype=mx.uint8)[::2]
    mx.eval(strided_slab)
    with pytest.raises(ValueError, match="row-contiguous"):
        kq.kv_pool_view(strided_slab, 2, 16, st, 0, 0, 4)
    lazy_strided = (mx.zeros((4 * slab.nbytes,), dtype=mx.uint8) + 0)[::2]
    v_bad = kq.kv_pool_view(lazy_strided, 2, 16, st, 0, 0, 4)
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(v_bad)

    # Misaligned slab byte offset (eager and lazy)
    misaligned = mx.zeros((slab.nbytes + 4,), dtype=mx.uint8)[1 : slab.nbytes + 1]
    mx.eval(misaligned)
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_view(misaligned, 2, 16, st, 0, 0, 4)
    lazy_misaligned = (mx.zeros((slab.nbytes + 4,), dtype=mx.uint8) + 0)[
        1 : slab.nbytes + 1
    ]
    v_mis = kq.kv_pool_view(lazy_misaligned, 2, 16, st, 0, 0, 4)
    with pytest.raises(ValueError, match="aligned"):
        mx.eval(v_mis)


# ---------------------------------------------------------------------------
# kv_pool_gather / scatter / copy_rows / fill guards
# ---------------------------------------------------------------------------


def test_kv_pool_gather_and_scatter_guards():
    slab, eps, roffs, streams, table, params = _valid_pool()
    good_pool = kq.KVPoolRef([slab], eps, roffs, table, 16, streams, params, 0, 1)

    # Empty or >16 slabs
    with pytest.raises(ValueError, match="1 to 16"):
        kq.kv_pool_gather(
            kq.KVPoolRef([], [], [], table, 16, streams, params, 0, 1), 0, 4
        )
    with pytest.raises(ValueError, match="1 to 16"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab] * 17, [2] * 17, roffs * 17, table, 16, streams, params, 0, 1
            ),
            0,
            4,
        )

    # Mismatched extent_pages / region_offsets / empty streams / slab bounds
    with pytest.raises(ValueError, match="extent_pages"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], [2, 2], roffs, table, 16, streams, params, 0, 1), 0, 4
        )
    with pytest.raises(ValueError, match="extent_pages"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], [0], roffs, table, 16, streams, params, 0, 1), 0, 4
        )
    with pytest.raises(ValueError, match="extent_pages"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab], [(1 << 20) + 1], roffs, table, 16, streams, params, 0, 1
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="region_offsets"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, [0], table, 16, streams, params, 0, 1), 0, 4
        )
    with pytest.raises(ValueError, match="region_offset"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, [-2, roffs[1]], table, 16, streams, params, 0, 1),
            0,
            4,
        )
    with pytest.raises(ValueError, match="region_offset"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, [1, roffs[1]], table, 16, streams, params, 0, 1),
            0,
            4,
        )
    with pytest.raises(ValueError, match="exceeds slab"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab], eps, [0, slab.nbytes], table, 16, streams, params, 0, 1
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="streams"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, [], table, 16, [], params, 0, 1), 0, 4
        )

    # Non-contiguous and misaligned slabs (eager and lazy) on gather & scatter
    x_ok = mx.zeros((1, 2, 4, 8), mx.float16)
    mx.eval(x_ok)
    strided_slab = mx.zeros((4 * slab.nbytes,), mx.uint8)[::2]
    misaligned_slab = mx.zeros((slab.nbytes + 4,), mx.uint8)[1 : slab.nbytes + 1]
    mx.eval(strided_slab, misaligned_slab)
    with pytest.raises(ValueError, match="row-contiguous"):
        kq.kv_pool_gather(
            kq.KVPoolRef([strided_slab], eps, roffs, table, 16, streams, params, 0, 1),
            0,
            4,
        )
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [misaligned_slab], eps, roffs, table, 16, streams, params, 0, 1
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="row-contiguous"):
        kq.kv_pool_scatter(
            kq.KVPoolRef([strided_slab], eps, roffs, table, 16, streams, params, 0, 1),
            [x_ok, x_ok],
            0,
        )
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_scatter(
            kq.KVPoolRef(
                [misaligned_slab], eps, roffs, table, 16, streams, params, 0, 1
            ),
            [x_ok, x_ok],
            0,
        )
    lazy_strided_s = (mx.zeros((4 * slab.nbytes,), mx.uint8) + 0)[::2]
    out_ls = kq.kv_pool_gather(
        kq.KVPoolRef([lazy_strided_s], eps, roffs, table, 16, streams, params, 0, 1),
        0,
        4,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_ls)
    lazy_mis_s = (mx.zeros((slab.nbytes + 4,), mx.uint8) + 0)[1 : slab.nbytes + 1]
    out_ms = kq.kv_pool_scatter(
        kq.KVPoolRef([lazy_mis_s], eps, roffs, table, 16, streams, params, 0, 1),
        [x_ok, x_ok],
        0,
    )
    with pytest.raises(ValueError, match="aligned"):
        mx.eval(*out_ms)

    # Bad table shape / empty / dtype / contiguity (eager and lazy)
    with pytest.raises(ValueError, match="table"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab], eps, roffs, mx.zeros((2,), mx.int32), 16, streams, params, 0, 1
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="table"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab],
                eps,
                roffs,
                mx.zeros((0, 2), mx.int32),
                16,
                streams,
                params,
                0,
                1,
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="table"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab],
                eps,
                roffs,
                mx.zeros((1, 0), mx.int32),
                16,
                streams,
                params,
                0,
                1,
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="table"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab],
                eps,
                roffs,
                mx.zeros((1, 2), mx.float32),
                16,
                streams,
                params,
                0,
                1,
            ),
            0,
            4,
        )
    strided_t = mx.zeros((2, 4), mx.int32)[:, ::2]
    mx.eval(strided_t)
    with pytest.raises(ValueError, match="row-contiguous"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, roffs, strided_t, 16, streams, params, 0, 1),
            0,
            4,
        )
    lazy_strided_t = (mx.zeros((2, 4), mx.int32) + 0)[:, ::2]
    out_lt = kq.kv_pool_gather(
        kq.KVPoolRef([slab], eps, roffs, lazy_strided_t, 16, streams, params, 0, 1),
        0,
        4,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_lt)

    # Bad params / empty / wrong dtype / contiguity / row_slot / len_slot
    with pytest.raises(ValueError, match="params"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab], eps, roffs, table, 16, streams, mx.zeros((1, 2), mx.int32), 0, 1
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="params"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab], eps, roffs, table, 16, streams, mx.zeros((0,), mx.int32), 0, -1
            ),
            0,
            4,
        )
    with pytest.raises(ValueError, match="params"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab], eps, roffs, table, 16, streams, mx.zeros((2,), mx.float32), 0, 1
            ),
            0,
            4,
        )
    strided_p = mx.zeros((4,), mx.int32)[::2]
    mx.eval(strided_p)
    with pytest.raises(ValueError, match="row-contiguous"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, strided_p, 0, 1),
            0,
            4,
        )
    lazy_strided_p = (mx.zeros((4,), mx.int32) + 0)[::2]
    out_lp = kq.kv_pool_gather(
        kq.KVPoolRef([slab], eps, roffs, table, 16, streams, lazy_strided_p, 0, 1),
        0,
        4,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_lp)
    with pytest.raises(ValueError, match="row_slot"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, params, -1, 1), 0, 4
        )
    with pytest.raises(ValueError, match="row_slot"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, params, 5, 1), 0, 4
        )
    with pytest.raises(ValueError, match="len_slot"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, params, 0, -2), 0, 4
        )
    with pytest.raises(ValueError, match="len_slot"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, params, 0, 5), 0, 4
        )

    # Out-of-bounds start/count
    with pytest.raises(ValueError, match="table capacity"):
        kq.kv_pool_gather(good_pool, -1, 4)
    with pytest.raises(ValueError, match="table capacity"):
        kq.kv_pool_gather(good_pool, 0, -1)
    with pytest.raises(ValueError, match="table capacity"):
        kq.kv_pool_gather(good_pool, 30, 4)

    # tokens_per_row alignment guard on gather and scatter
    pooled_streams = [kq.KVStream(2, 8, 4, mx.float16)]
    pooled_pool = kq.KVPoolRef(
        [slab], eps, [0], table, 16, pooled_streams, params, 0, 1
    )
    with pytest.raises(ValueError, match="tokens_per_row"):
        kq.kv_pool_gather(pooled_pool, 2, 4)
    with pytest.raises(ValueError, match="tokens_per_row"):
        kq.kv_pool_gather(pooled_pool, 0, 2)
    with pytest.raises(ValueError, match="tokens_per_row"):
        kq.kv_pool_scatter(pooled_pool, [mx.zeros((1, 2, 1, 8), mx.float16)], 2)

    # Scatter-specific guards (including bad target pages / table row)
    with pytest.raises(ValueError, match="xs length"):
        kq.kv_pool_scatter(good_pool, [x_ok], 0)
    with pytest.raises(ValueError, match="shape"):
        kq.kv_pool_scatter(good_pool, [x_ok, mx.zeros((2, 2, 4, 8), mx.float16)], 0)
    with pytest.raises(ValueError, match="dtype"):
        kq.kv_pool_scatter(good_pool, [x_ok, mx.zeros((1, 2, 4, 8), mx.float32)], 0)
    with pytest.raises(ValueError, match="same number of tokens"):
        kq.kv_pool_scatter(good_pool, [x_ok, mx.zeros((1, 2, 6, 8), mx.float16)], 0)
    with pytest.raises(ValueError, match="non-negative"):
        kq.kv_pool_scatter(good_pool, [x_ok, x_ok], -1)
    with pytest.raises(ValueError, match="table capacity"):
        kq.kv_pool_scatter(good_pool, [x_ok, x_ok], 30)

    # Scatter to unmapped (-1), OOB extent/slot, or OOB table row raises
    bad_t_unmapped = mx.array([[-1, _pid(0, 1)]], dtype=mx.int32)
    bad_t_oob_slot = mx.array([[_pid(0, 9), _pid(0, 1)]], dtype=mx.int32)
    bad_t_oob_ext = mx.array([[_pid(2, 0), _pid(0, 1)]], dtype=mx.int32)
    bad_p_trow = mx.array([5, 16], dtype=mx.int32)
    bad_p_neg_trow = mx.array([-1, 16], dtype=mx.int32)
    mx.eval(bad_t_unmapped, bad_t_oob_slot, bad_t_oob_ext, bad_p_trow, bad_p_neg_trow)
    with pytest.raises(ValueError, match="mapped"):
        kq.kv_pool_scatter(
            kq.KVPoolRef([slab], eps, roffs, bad_t_unmapped, 16, streams, params, 0, 1),
            [x_ok, x_ok],
            0,
        )
    with pytest.raises(ValueError, match="out of bounds"):
        kq.kv_pool_scatter(
            kq.KVPoolRef([slab], eps, roffs, bad_t_oob_slot, 16, streams, params, 0, 1),
            [x_ok, x_ok],
            0,
        )
    with pytest.raises(ValueError, match="out of bounds"):
        kq.kv_pool_scatter(
            kq.KVPoolRef([slab], eps, roffs, bad_t_oob_ext, 16, streams, params, 0, 1),
            [x_ok, x_ok],
            0,
        )
    with pytest.raises(ValueError, match="table row bounds"):
        kq.kv_pool_scatter(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, bad_p_trow, 0, 1),
            [x_ok, x_ok],
            0,
        )
    with pytest.raises(ValueError, match="table row bounds"):
        kq.kv_pool_scatter(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, bad_p_neg_trow, 0, 1),
            [x_ok, x_ok],
            0,
        )


def test_kv_pool_copy_rows_and_fill_guards():
    slab, eps, roffs, streams, _, _ = _valid_pool()

    # Bad moves / ranges shape and dtype
    with pytest.raises(ValueError, match="moves"):
        kq.kv_pool_copy_rows(
            [slab], eps, roffs, streams, mx.zeros((2, 2), mx.int32), 16
        )
    with pytest.raises(ValueError, match="moves"):
        kq.kv_pool_copy_rows(
            [slab], eps, roffs, streams, mx.zeros((2, 3), mx.float32), 16
        )
    with pytest.raises(ValueError, match="ranges"):
        kq.kv_pool_fill([slab], eps, roffs, streams, mx.zeros((3,), mx.int32), 16)
    with pytest.raises(ValueError, match="ranges"):
        kq.kv_pool_fill([slab], eps, roffs, streams, mx.zeros((2, 3), mx.uint32), 16)

    # Non-contiguous and misaligned slabs caught at build and eval
    misaligned = mx.zeros((slab.nbytes + 4,), mx.uint8)[1 : slab.nbytes + 1]
    mx.eval(misaligned)
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_copy_rows(
            [misaligned], eps, roffs, streams, mx.zeros((0, 3), mx.int32), 16
        )
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_fill(
            [misaligned], eps, roffs, streams, mx.zeros((0, 3), mx.int32), 16
        )
    lazy_bad_slab = (mx.zeros((4 * slab.nbytes,), mx.uint8) + 0)[::2]
    out_c = kq.kv_pool_copy_rows(
        [lazy_bad_slab], eps, roffs, streams, mx.zeros((0, 3), mx.int32), 16
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_c)
    lazy_bad_slab2 = (mx.zeros((4 * slab.nbytes,), mx.uint8) + 0)[::2]
    out_f = kq.kv_pool_fill(
        [lazy_bad_slab2], eps, roffs, streams, mx.zeros((0, 3), mx.int32), 16
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_f)

    # Bad page ids, OOB rows, and overlapping moves rejected on host
    for bad_moves, pat in [
        ([[-1, _pid(0, 1), 4]], "mapped"),
        ([[_pid(0, 0), -1, 4]], "mapped"),
        ([[_pid(0, 0), _pid(0, 5), 4]], "out of bounds"),
        ([[_pid(1, 0), _pid(0, 1), 4]], "out of bounds"),
        ([[_pid(0, 0), _pid(0, 1), -1]], "moves rows"),
        ([[_pid(0, 0), _pid(0, 1), 17]], "moves rows"),
        # Duplicate dst_page
        ([[_pid(0, 0), _pid(0, 1), 4], [_pid(0, 0), _pid(0, 1), 4]], "duplicate"),
        # Swap (overlapping src_page and dst_page)
        ([[_pid(0, 0), _pid(0, 1), 4], [_pid(0, 1), _pid(0, 0), 4]], "overlapping"),
    ]:
        m = mx.array(bad_moves, dtype=mx.int32)
        mx.eval(m)
        with pytest.raises(ValueError, match=pat):
            kq.kv_pool_copy_rows([slab], eps, roffs, streams, m, 16)

    # Chain overlap (p0 -> p1 and p1 -> p2) on a 3-page slab
    slab3, eps3, roffs3, streams3, _, _ = _valid_pool(P=16, ep=3)
    chain = mx.array(
        [[_pid(0, 0), _pid(0, 1), 16], [_pid(0, 1), _pid(0, 2), 16]], dtype=mx.int32
    )
    mx.eval(chain)
    with pytest.raises(ValueError, match="overlapping"):
        kq.kv_pool_copy_rows([slab3], eps3, roffs3, streams3, chain, 16)

    # Bad ranges (page id, first_row, rows bounds) rejected on host
    for bad_ranges, pat in [
        ([[-1, 0, 4]], "mapped"),
        ([[_pid(0, 5), 0, 4]], "out of bounds"),
        ([[_pid(2, 0), 0, 4]], "out of bounds"),
        ([[_pid(0, 0), -1, 4]], "first_row"),
        ([[_pid(0, 0), 0, -1]], "first_row"),
        ([[_pid(0, 0), 12, 8]], "first_row"),
    ]:
        r = mx.array(bad_ranges, dtype=mx.int32)
        mx.eval(r)
        with pytest.raises(ValueError, match=pat):
            kq.kv_pool_fill([slab], eps, roffs, streams, r, 16)

    # Strided non-contiguous invalid moves and ranges rejected via strided lookup
    strided_bad_moves = mx.array(
        [
            [_pid(0, 0), _pid(0, 1), 4],
            [_pid(0, 0), _pid(0, 1), 0],
            [_pid(0, 0), _pid(0, 9), 4],
        ],
        dtype=mx.int32,
    )[::2]
    strided_bad_ranges = mx.array(
        [
            [_pid(0, 0), 0, 4],
            [_pid(0, 0), 0, 0],
            [_pid(0, 0), 12, 8],
        ],
        dtype=mx.int32,
    )[::2]
    mx.eval(strided_bad_moves, strided_bad_ranges)
    with pytest.raises(ValueError, match="out of bounds"):
        kq.kv_pool_copy_rows([slab], eps, roffs, streams, strided_bad_moves, 16)
    with pytest.raises(ValueError, match="first_row"):
        kq.kv_pool_fill([slab], eps, roffs, streams, strided_bad_ranges, 16)


def test_kv_pool_fill_tokens_per_row_alignment_guard():
    """kv_pool_fill rejects evaluated unaligned ranges when tokens_per_row > 1,
    and rounds lazy unaligned ranges inward so partial records stay untouched."""
    P = 256
    ep = 2
    H = 2
    D_rec = 16
    tpr = 128  # 2 records per page: [0, 128) and [128, 256)
    streams = [kq.KVStream(H, D_rec, tpr, mx.uint32)]
    rec_per_page = P // tpr
    rbytes = H * ep * rec_per_page * D_rec * 4
    init_slab = mx.zeros((rbytes,), dtype=mx.uint8)
    mx.eval(init_slab)
    roffs = [0]

    # Evaluated unaligned ranges must raise ValueError.
    for bad in [
        [[_pid(0, 0), 64, 128]],  # unaligned first_row
        [[_pid(0, 0), 0, 64]],  # unaligned rows
        [[_pid(0, 0), 16, 112]],  # both unaligned
    ]:
        r = mx.array(bad, dtype=mx.int32)
        mx.eval(r)
        with pytest.raises(ValueError, match="tokens_per_row"):
            kq.kv_pool_fill([init_slab], [ep], roffs, streams, r, P)

    # Evaluated aligned fill of record 1 ([128, 256)) leaves record 0 untouched.
    for dev_kw in ({}, {"stream": mx.cpu}):
        slab = mx.zeros((rbytes,), dtype=mx.uint8)
        r_ok = mx.array([[_pid(0, 0), 128, 128]], dtype=mx.int32)
        mx.eval(slab, r_ok)
        out = kq.kv_pool_fill([slab], [ep], roffs, streams, r_ok, P, **dev_kw)[0]
        v0 = kq.kv_pool_view(out, ep, P, streams[0], 0, 0, 1, **dev_kw)
        v1 = kq.kv_pool_view(out, ep, P, streams[0], 0, 1, 1, **dev_kw)
        mx.eval(v0, v1)
        assert np.all(_bits(v0) == 0)
        assert np.all(_bits(v1) == 0xFFFFFFFF)

        # Lazy unaligned range [64, 192) -> rounds inward to empty [1, 1):
        # neither record 0 nor record 1 is corrupted.
        slab2 = mx.zeros((rbytes,), dtype=mx.uint8)
        mx.eval(slab2)
        r_lazy_empty = mx.array([[_pid(0, 0), 64, 128]], dtype=mx.int32) + mx.array(
            0, dtype=mx.int32
        )
        out2 = kq.kv_pool_fill(
            [slab2], [ep], roffs, streams, r_lazy_empty, P, **dev_kw
        )[0]
        u0 = kq.kv_pool_view(out2, ep, P, streams[0], 0, 0, 1, **dev_kw)
        u1 = kq.kv_pool_view(out2, ep, P, streams[0], 0, 1, 1, **dev_kw)
        mx.eval(u0, u1)
        assert np.all(_bits(u0) == 0)
        assert np.all(_bits(u1) == 0)

        # Lazy unaligned range [64, 256) -> record 0 [0, 128) is only half
        # covered so stays 0, while record 1 [128, 256) is fully covered -> 0xFF.
        slab3 = mx.zeros((rbytes,), dtype=mx.uint8)
        mx.eval(slab3)
        r_lazy_hi = mx.array([[_pid(0, 0), 64, 192]], dtype=mx.int32) + mx.array(
            0, dtype=mx.int32
        )
        out3 = kq.kv_pool_fill([slab3], [ep], roffs, streams, r_lazy_hi, P, **dev_kw)[0]
        w0 = kq.kv_pool_view(out3, ep, P, streams[0], 0, 0, 1, **dev_kw)
        w1 = kq.kv_pool_view(out3, ep, P, streams[0], 0, 1, 1, **dev_kw)
        mx.eval(w0, w1)
        assert np.all(_bits(w0) == 0)
        assert np.all(_bits(w1) == 0xFFFFFFFF)

        # Lazy out-of-range / clamped bounds:
        # (first_tok, tok_rows) -> expected fill state on (p0_rec0, p0_rec1, p1_rec0)
        clamp_cases = [
            (-64, 256, False, False, False),  # first_tok < 0 skipped safely
            (-128, 64, False, False, False),  # first_tok < 0 skipped safely
            (0, 0, False, False, False),  # tok_rows == 0
            (0, -128, False, False, False),  # tok_rows < 0
            (256, 128, False, False, False),  # first_tok == P
            (300, 128, False, False, False),  # first_tok > P
            (128, 256, False, True, False),  # first_tok + tok_rows > P -> rec 1 only
        ]
        for first_t, tok_r, exp0, exp1, exp2 in clamp_cases:
            sl_c = mx.zeros((rbytes,), dtype=mx.uint8)
            mx.eval(sl_c)
            r_c = mx.array([[_pid(0, 0), first_t, tok_r]], dtype=mx.int32) + mx.array(
                0, dtype=mx.int32
            )
            out_c = kq.kv_pool_fill([sl_c], [ep], roffs, streams, r_c, P, **dev_kw)[0]
            c0 = kq.kv_pool_view(out_c, ep, P, streams[0], 0, 0, 1, **dev_kw)
            c1 = kq.kv_pool_view(out_c, ep, P, streams[0], 0, 1, 1, **dev_kw)
            c2 = kq.kv_pool_view(out_c, ep, P, streams[0], 0, 2, 1, **dev_kw)
            mx.eval(c0, c1, c2)
            assert np.all(_bits(c0) == (0xFFFFFFFF if exp0 else 0)), (first_t, tok_r)
            assert np.all(_bits(c1) == (0xFFFFFFFF if exp1 else 0)), (first_t, tok_r)
            assert np.all(_bits(c2) == (0xFFFFFFFF if exp2 else 0)), (first_t, tok_r)


# ---------------------------------------------------------------------------
# Repeated calls with mx.set_cache_limit(0), eager and compiled
# ---------------------------------------------------------------------------


def test_repeated_calls_cache_limit_zero_eager_and_compiled():
    P = 32
    H, D = 4, 32
    ep = 4
    streams = [
        kq.KVStream(H, D, 1, mx.bfloat16),
        kq.KVStream(H, D, 1, mx.float32),
    ]
    r0 = 0
    r1 = H * ep * P * D * 2
    slab_bytes = r1 + H * ep * P * D * 4
    slabs = [mx.zeros((slab_bytes,), mx.uint8), mx.zeros((slab_bytes,), mx.uint8)]
    roffs = [r0, r1, r0, r1]
    eps = [ep, ep]

    arr, mv = kq.arena_alloc([2, 4], 4)
    host_table = np.frombuffer(mv, dtype=np.int32).reshape(2, 4)
    host_table[0, 0] = _pid(0, 0)
    host_table[0, 1] = _pid(1, 1)
    host_table[1, 0] = _pid(1, 2)
    host_table[1, 1] = _pid(0, 3)
    table = arr.view(mx.int32)
    params = mx.array([0, 1], dtype=mx.int32)
    moves = mx.array(
        [[_pid(0, 0), _pid(1, 2), P], [_pid(1, 1), _pid(0, 3), P]], dtype=mx.int32
    )
    ranges = mx.array([[_pid(0, 3), 8, 4]], dtype=mx.int32)
    mx.eval(*slabs, params, moves, ranges)

    def step(s0, s1, xk, xv, x_app):
        pool0 = kq.KVPoolRef([s0, s1], eps, roffs, table, P, streams, params, 0)
        sc = kq.kv_pool_scatter(pool0, [xk, xv], 0)
        vk = kq.kv_pool_view(sc[0], ep, P, streams[0], r0, 0, P)
        vk = kq.kv_append_strided(vk, x_app, 3)
        # Order copy_rows after the strided append via mx.depends.
        s0_dep = mx.depends([sc[0]], [vk])[0]
        cp = kq.kv_pool_copy_rows([s0_dep, sc[1]], eps, roffs, streams, moves, P)
        fl = kq.kv_pool_fill(cp, eps, roffs, streams, ranges, P)
        pool1 = kq.KVPoolRef(fl, eps, roffs, table, P, streams, params, 1)
        gk, gv = kq.kv_pool_gather(pool1, 0, 2 * P)
        return gk, gv

    compiled_step = mx.compile(step)
    use_compile = not os.environ.get("MLX_DISABLE_COMPILE")
    runners = [step, compiled_step] if use_compile else [step]

    old_limit = mx.set_cache_limit(0)
    try:
        for fn in runners:
            for it in range(5):
                rng = np.random.default_rng(500 + it)
                xk = mx.array(
                    rng.standard_normal((1, H, 2 * P, D)).astype(np.float32)
                ).astype(mx.bfloat16)
                xv = mx.array(rng.standard_normal((1, H, 2 * P, D)).astype(np.float32))
                x_app = mx.array(
                    rng.standard_normal((1, H, 2, D)).astype(np.float32)
                ).astype(mx.bfloat16)
                mx.eval(xk, xv, x_app)

                gk, gv = fn(slabs[0], slabs[1], xk, xv, x_app)
                mx.eval(gk, gv)

                exp_k = _bits(xk).copy()
                exp_k[:, :, 3:5, :] = _bits(x_app)
                np.testing.assert_array_equal(
                    _bits(gk[:, :, :P, :]), exp_k[:, :, :P, :]
                )
                np.testing.assert_array_equal(
                    _bits(gk[:, :, P : P + 8, :]), exp_k[:, :, P : P + 8, :]
                )
                assert bool(mx.all(mx.isnan(gk[:, :, P + 8 : P + 12, :])).item())
                np.testing.assert_array_equal(
                    _bits(gk[:, :, P + 12 :, :]), exp_k[:, :, P + 12 :, :]
                )
                np.testing.assert_array_equal(
                    _bits(gv[:, :, :P, :]), _bits(xv[:, :, :P, :])
                )
                assert bool(mx.all(mx.isnan(gv[:, :, P + 8 : P + 12, :])).item())
    finally:
        mx.set_cache_limit(old_limit)
