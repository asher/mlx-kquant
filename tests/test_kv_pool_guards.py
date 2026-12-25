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

    # Unsupported itemsize (8 bytes)
    buf64 = mx.zeros((1, 2, 16, 8), dtype=mx.uint64)
    x64 = mx.ones((1, 2, 1, 8), dtype=mx.uint64)
    mx.eval(buf64, x64)
    with pytest.raises(ValueError, match="1, 2 or 4"):
        kq.kv_append_strided(buf64, x64, 0)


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

    # Bad stream descriptors
    with pytest.raises(ValueError, match="positive"):
        kq.kv_pool_view(slab, 2, 16, kq.KVStream(0, 8, 1, mx.float16), 0, 0, 4)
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

    # Misaligned slab byte offset
    misaligned = mx.zeros((slab.nbytes + 4,), dtype=mx.uint8)[1 : slab.nbytes + 1]
    mx.eval(misaligned)
    with pytest.raises(ValueError, match="aligned"):
        kq.kv_pool_view(misaligned, 2, 16, st, 0, 0, 4)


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

    # Mismatched extent_pages / region_offsets / empty streams
    with pytest.raises(ValueError, match="extent_pages"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], [2, 2], roffs, table, 16, streams, params, 0, 1), 0, 4
        )
    with pytest.raises(ValueError, match="region_offsets"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, [0], table, 16, streams, params, 0, 1), 0, 4
        )
    with pytest.raises(ValueError, match="streams"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, [], table, 16, [], params, 0, 1), 0, 4
        )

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

    # Bad params / contiguity / row_slot / len_slot
    with pytest.raises(ValueError, match="params"):
        kq.kv_pool_gather(
            kq.KVPoolRef(
                [slab], eps, roffs, table, 16, streams, mx.zeros((1, 2), mx.int32), 0, 1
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
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, params, 5, 1), 0, 4
        )
    with pytest.raises(ValueError, match="len_slot"):
        kq.kv_pool_gather(
            kq.KVPoolRef([slab], eps, roffs, table, 16, streams, params, 0, 5), 0, 4
        )

    # Out-of-bounds start/count
    with pytest.raises(ValueError, match="table capacity"):
        kq.kv_pool_gather(good_pool, -1, 4)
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

    # Scatter-specific guards
    x_ok = mx.zeros((1, 2, 4, 8), mx.float16)
    with pytest.raises(ValueError, match="xs length"):
        kq.kv_pool_scatter(good_pool, [x_ok], 0)
    with pytest.raises(ValueError, match="shape"):
        kq.kv_pool_scatter(good_pool, [x_ok, mx.zeros((2, 2, 4, 8), mx.float16)], 0)
    with pytest.raises(ValueError, match="dtype"):
        kq.kv_pool_scatter(good_pool, [x_ok, mx.zeros((1, 2, 4, 8), mx.float32)], 0)
    with pytest.raises(ValueError, match="same number of tokens"):
        kq.kv_pool_scatter(good_pool, [x_ok, mx.zeros((1, 2, 6, 8), mx.float16)], 0)
    with pytest.raises(ValueError, match="table capacity"):
        kq.kv_pool_scatter(good_pool, [x_ok, x_ok], 30)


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

    # Non-contiguous slab caught at eval even if constructed lazily
    lazy_bad_slab = (mx.zeros((4 * slab.nbytes,), mx.uint8) + 0)[::2]
    out_c = kq.kv_pool_copy_rows(
        [lazy_bad_slab], eps, roffs, streams, mx.zeros((1, 3), mx.int32), 16
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_c)
    lazy_bad_slab2 = (mx.zeros((4 * slab.nbytes,), mx.uint8) + 0)[::2]
    out_f = kq.kv_pool_fill(
        [lazy_bad_slab2], eps, roffs, streams, mx.zeros((1, 3), mx.int32), 16
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(*out_f)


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
