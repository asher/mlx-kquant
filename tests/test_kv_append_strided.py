"""kv_append_strided: head-strided in-place KV append and H=8 direct replay.

Verifies:
- In-place writes at non-zero buf.offset() and head strides across dtypes
  (f16, bf16, fp32, uint8, uint32) on both default device and CPU, confirming
  1-arg copy_shared_buffer preserves buf.offset(), strides, and buffer_id.
- Neighbouring slab spans stay untouched while the appended rows land at the
  exact physical slab offsets.
- Existing kv_append behavior is unchanged.
- H = 8 direct replay: kv_append_strided -> slice -> sdpa inside
  kq.fuse_graph(..., direct=True) replays in place with zero relearns across
  same-length views at moved bases within same-size extents.
"""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

metal = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="requires the Metal device",
)


def _rand(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    if dtype == mx.uint8:
        return mx.array(rng.integers(0, 256, size=shape, dtype=np.uint8))
    if dtype == mx.uint32:
        return mx.array(rng.integers(0, 2**31, size=shape, dtype=np.uint32))
    return mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)


def _bits(a):
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16))
    return np.array(a)


def _make_kv_slab(extent_pages, P, H, D, dtype, seed=0):
    """Allocate a flat uint8 slab holding K and V regions head-major."""
    rows = extent_pages * P
    region_bytes = H * rows * D * dtype.size
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(2 * region_bytes,), dtype=np.uint8)
    slab = mx.array(raw)
    mx.eval(slab)
    k_spec = kq.KVStream(H, D, 1, dtype)
    v_spec = kq.KVStream(H, D, 1, dtype)
    return slab, [k_spec, v_spec], [0, region_bytes]


@pytest.mark.parametrize(
    "dtype", [mx.float16, mx.bfloat16, mx.float32, mx.uint8, mx.uint32]
)
@pytest.mark.parametrize("n", [1, 4])
@pytest.mark.parametrize("transposed", [False, True])
def test_strided_in_place_at_nonzero_offset(dtype, n, transposed):
    P, extent_pages, H, D = 16, 6, 4, 32
    row0, cap = 2 * P, 3 * P
    offset = 17
    slab, specs, roffs = _make_kv_slab(extent_pages, P, H, D, dtype, seed=11)
    held_lo = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], 0, row0)
    held_hi = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], row0 + cap, P)
    vk = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], row0, cap)
    vv = kq.kv_pool_view(slab, extent_pages, P, specs[1], roffs[1], row0, cap)
    mx.eval(held_lo, held_hi, vk, vv)
    lo_before = _bits(held_lo).copy()
    hi_before = _bits(held_hi).copy()
    vv_before = _bits(vv).copy()
    vk_before = _bits(vk).copy()

    if transposed:
        x = _rand((1, n, H, D), dtype, seed=23).transpose(0, 2, 1, 3)
    else:
        x = _rand((1, H, n, D), dtype, seed=23)
    mx.eval(x)

    out = kq.kv_append_strided(vk, x, offset)
    mx.eval(out)

    # 1-arg copy_shared_buffer preserves exact slab buffer and offset.
    assert kq.buffer_id(out) == kq.buffer_id(vk) == kq.buffer_id(slab)
    expected = vk_before.copy()
    expected[:, :, offset : offset + n, :] = _bits(x)
    np.testing.assert_array_equal(_bits(out), expected)

    # Physical slab view at row0 + offset sees the written rows.
    check = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], row0 + offset, n)
    mx.eval(check)
    np.testing.assert_array_equal(_bits(check), _bits(x))

    # Neighbours and the V stream are untouched.
    np.testing.assert_array_equal(_bits(held_lo), lo_before)
    np.testing.assert_array_equal(_bits(held_hi), hi_before)
    np.testing.assert_array_equal(_bits(vv), vv_before)


@pytest.mark.parametrize(
    "dtype", [mx.float16, mx.bfloat16, mx.float32, mx.uint8, mx.uint32]
)
def test_strided_in_place_cpu_explicit(dtype):
    P, extent_pages, H, D = 16, 4, 4, 24
    row0, cap, offset, n = P, 2 * P, 9, 3
    slab, specs, roffs = _make_kv_slab(extent_pages, P, H, D, dtype, seed=31)
    vv = kq.kv_pool_view(
        slab, extent_pages, P, specs[1], roffs[1], row0, cap, stream=mx.cpu
    )
    x = _rand((1, n, H, D), dtype, seed=37).transpose(0, 2, 1, 3)
    mx.eval(vv, x)
    before = _bits(vv).copy()

    out = kq.kv_append_strided(vv, x, offset, stream=mx.cpu)
    mx.eval(out)
    assert kq.buffer_id(out) == kq.buffer_id(vv) == kq.buffer_id(slab)
    expected = before.copy()
    expected[:, :, offset : offset + n, :] = _bits(x)
    np.testing.assert_array_equal(_bits(out), expected)


def test_strided_with_params_offset():
    P, extent_pages, H, D = 16, 4, 3, 16
    row0, cap, n = P, 2 * P, 2
    slab, specs, roffs = _make_kv_slab(extent_pages, P, H, D, mx.bfloat16, seed=41)
    vk = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], row0, cap)
    x = _rand((1, H, n, D), mx.bfloat16, seed=43)
    p = mx.array([5, 11], dtype=mx.int32)
    mx.eval(vk, x, p)
    before = _bits(vk).copy()

    out = kq.kv_append_strided(vk, x, 0, params=p, offset_slot=1)
    mx.eval(out)
    assert kq.buffer_id(out) == kq.buffer_id(slab)
    expected = before.copy()
    expected[:, :, 11 : 11 + n, :] = _bits(x)
    np.testing.assert_array_equal(_bits(out), expected)


def test_existing_kv_append_unchanged():
    # Confirm existing kv_append still copies non-contiguous strided views
    # rather than writing into the underlying slab.
    P, extent_pages, H, D = 16, 4, 4, 32
    row0, cap = P, 2 * P
    slab, specs, roffs = _make_kv_slab(extent_pages, P, H, D, mx.float16, seed=51)
    vk = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], row0, cap)
    x = _rand((1, H, 2, D), mx.float16, seed=53)
    mx.eval(vk, x)
    slab_before = _bits(slab).copy()

    out = kq.kv_append(vk, x, 7)
    mx.eval(out)
    assert kq.buffer_id(out) != kq.buffer_id(slab)
    np.testing.assert_array_equal(_bits(slab), slab_before)
    np.testing.assert_array_equal(_bits(out[:, :, 7:9, :]), _bits(x))


def test_strided_self_aliasing_and_negative_strides():
    P, extent_pages, H, D = 16, 4, 2, 16
    row0, cap = P, 2 * P
    slab, specs, roffs = _make_kv_slab(extent_pages, P, H, D, mx.float32, seed=61)
    vk = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], row0, cap)
    mx.eval(vk)
    before = _bits(vk).copy()

    # Self-aliasing overlap: source x is a view of the same slab overlapping
    # the destination range [5, 11).
    x_overlap = vk[:, :, 3:9, :]
    mx.eval(x_overlap)
    x_overlap_bits = _bits(x_overlap).copy()
    out = kq.kv_append_strided(vk, x_overlap, 5)
    mx.eval(out)
    expected = before.copy()
    expected[:, :, 5:11, :] = x_overlap_bits
    np.testing.assert_array_equal(_bits(out), expected)

    # Negative-stride x on CPU and default device.
    x_base = _rand((1, H, 4, D), mx.float32, seed=62)
    mx.eval(x_base)
    x_rev = x_base[:, :, ::-1, :]
    mx.eval(x_rev)
    out2 = kq.kv_append_strided(out, x_rev, 12)
    mx.eval(out2)
    expected[:, :, 12:16, :] = _bits(x_base)[:, :, ::-1, :]
    np.testing.assert_array_equal(_bits(out2), expected)

    # Explicit CPU path for both self-aliasing overlap and negative strides.
    out_cpu = kq.kv_append_strided(out2, out2[:, :, 4:8, :], 6, stream=mx.cpu)
    mx.eval(out_cpu)
    expected[:, :, 6:10, :] = expected[:, :, 4:8, :].copy()
    np.testing.assert_array_equal(_bits(out_cpu), expected)
    out_cpu2 = kq.kv_append_strided(out_cpu, x_rev, 18, stream=mx.cpu)
    mx.eval(out_cpu2)
    expected[:, :, 18:22, :] = _bits(x_base)[:, :, ::-1, :]
    np.testing.assert_array_equal(_bits(out_cpu2), expected)


@metal
def test_h8_direct_replay_across_moved_bases_and_same_size_extents():
    """H = 8 kv_append_strided -> slice -> sdpa inside
    kq.fuse_graph(..., direct=True) replays in place across same-length views
    at moved bases within same-size extents with zero relearns."""
    H = 8
    GQA = 4
    D = 128
    P = 256
    L = 512
    cap_pages = 4  # 1024 rows per run view
    cap = cap_pages * P
    extent_pages = 16  # 4096 rows per extent
    rows_e = extent_pages * P
    dtype = mx.bfloat16
    scale = D**-0.5

    def make_extent(seed):
        region_bytes = H * rows_e * D * dtype.size
        mx.random.seed(seed)
        k_init = mx.random.normal((1, H, rows_e, D)).astype(dtype)
        v_init = mx.random.normal((1, H, rows_e, D)).astype(dtype)
        slab = mx.concatenate([k_init, v_init], axis=1)
        mx.eval(slab)
        specs = [kq.KVStream(H, D, 1, dtype), kq.KVStream(H, D, 1, dtype)]
        return slab, specs, [0, region_bytes]

    s0, specs, roffs = make_extent(101)
    s1, _, _ = make_extent(202)

    def views(slab, base_page):
        r0 = base_page * P
        vk = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], r0, cap)
        vv = kq.kv_pool_view(slab, extent_pages, P, specs[1], roffs[1], r0, cap)
        mx.eval(vk, vv)
        return vk, vv

    def plain_decode(q, slab, base_page, length):
        r0 = base_page * P
        vk = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], r0, length)
        vv = kq.kv_pool_view(slab, extent_pages, P, specs[1], roffs[1], r0, length)
        mx.eval(vk, vv)
        ck = mx.array(_bits(vk)).view(dtype)
        cv = mx.array(_bits(vv)).view(dtype)
        mx.eval(ck, cv)
        y = kq.sdpa_decode_gqa(q, ck, cv, scale)
        mx.eval(y)
        return y

    # Hold a neighbouring span in s0 to confirm zero corruption outside the run.
    held_k, held_v = views(s0, 0)
    held_k0 = _bits(held_k).copy()
    held_v0 = _bits(held_v).copy()

    mx.random.seed(7)
    q = mx.random.normal((1, H * GQA, 1, D)).astype(dtype)
    mx.eval(q)

    def graph(vk, vv, xk, xv, p):
        ok = kq.kv_append_strided(vk, xk, L, params=p, offset_slot=0)
        ov = kq.kv_append_strided(vv, xv, L, params=p, offset_slot=0)
        y = kq.sdpa_decode_gqa(q, ok[:, :, : L + 1, :], ov[:, :, : L + 1, :], scale)
        return [y, ok, ov]

    def new_kv(seed):
        mx.random.seed(seed)
        xk = mx.random.normal((1, H, 1, D)).astype(dtype)
        xv = mx.random.normal((1, H, 1, D)).astype(dtype)
        mx.eval(xk, xv)
        return xk, xv

    was = kq.env_cache(True)
    handle = None
    try:
        vk0, vv0 = views(s0, 4)
        xk0, xv0 = new_kv(11)
        params = mx.array([L], dtype=mx.int32)
        mx.eval(params)
        ins0 = [vk0, vv0, xk0, xv0, params]
        handle = kq.fuse_graph(
            ins0,
            graph(*ins0),
            direct=True,
            params=4,
            param_ranges=[(0, 0, cap - 1)],
        )
        names = kq.fused_info(handle)[0]
        assert "KQuantKVAppendStrided" in names, names
        assert "KQuantSDPAGQA" in names or "KQuantSDPAFAVerify" in names, names

        # Warm up recording -> replay on initial base (s0, page 4).
        for step in range(3):
            xk, xv = new_kv(20 + step)
            y, ok, ov = kq.fused_call(handle, [vk0, vv0, xk, xv, params])
            mx.eval(y, ok, ov)
            assert kq.buffer_id(ok) == kq.buffer_id(s0)
            assert kq.buffer_id(ov) == kq.buffer_id(s0)
            np.testing.assert_array_equal(
                _bits(y), _bits(plain_decode(q, s0, 4, L + 1))
            )

        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        replays_before = info["replays"]
        assert replays_before >= 1, info

        # Replay at moved base in same extent (s0, page 10), same base in other
        # same-size extent (s1, page 4), moved base in other same-size extent
        # (s1, page 10), and a patched params[0] offset (L - 5) at moved base.
        moved_cases = [
            (s0, 10, L, 31),
            (s1, 4, L, 32),
            (s1, 10, L, 33),
            (s1, 10, L - 5, 34),
        ]
        for idx, (slab, base_page, write_off, seed) in enumerate(moved_cases, start=1):
            vk, vv = views(slab, base_page)
            xk, xv = new_kv(seed)
            p_step = mx.array([write_off], dtype=mx.int32)
            mx.eval(p_step)
            y, ok, ov = kq.fused_call(handle, [vk, vv, xk, xv, p_step])
            mx.eval(y, ok, ov)

            info_now = kq.fused_direct_info(handle)
            assert info_now["state"] == "replay", (base_page, write_off, info_now)
            assert info_now["plain_runs"] == 0, (base_page, write_off, info_now)
            assert info_now["replays"] == replays_before + idx, (
                base_page,
                write_off,
                info_now,
            )

            assert kq.buffer_id(ok) == kq.buffer_id(slab)
            assert kq.buffer_id(ov) == kq.buffer_id(slab)

            # Verify rows landed at the moved physical slab location and patched offset.
            landed_k = kq.kv_pool_view(
                slab, extent_pages, P, specs[0], roffs[0], base_page * P + write_off, 1
            )
            landed_v = kq.kv_pool_view(
                slab, extent_pages, P, specs[1], roffs[1], base_page * P + write_off, 1
            )
            mx.eval(landed_k, landed_v)
            np.testing.assert_array_equal(_bits(landed_k), _bits(xk))
            np.testing.assert_array_equal(_bits(landed_v), _bits(xv))
            np.testing.assert_array_equal(
                _bits(y), _bits(plain_decode(q, slab, base_page, L + 1))
            )

        # Held neighbouring span in s0 remained completely untouched.
        np.testing.assert_array_equal(_bits(held_k), held_k0)
        np.testing.assert_array_equal(_bits(held_v), held_v0)
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was)


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _make_kv8_slab(extent_pages, P, H, D, dtype, seed=0):
    """Allocate a flat uint8 slab holding 6 kv8 streams [Kw, Ks, Kb, Vw, Vs, Vb]."""
    rows = extent_pages * P
    w_words = D // 4
    w_scales = D // 64
    specs = [
        kq.KVStream(H, w_words, 1, mx.uint32),
        kq.KVStream(H, w_scales, 1, dtype),
        kq.KVStream(H, w_scales, 1, dtype),
        kq.KVStream(H, w_words, 1, mx.uint32),
        kq.KVStream(H, w_scales, 1, dtype),
        kq.KVStream(H, w_scales, 1, dtype),
    ]
    roffs = []
    cur = 0
    for st in specs:
        align = 16 if st.dtype == mx.uint32 else 16
        cur = _align_up(cur, align)
        roffs.append(cur)
        cur += H * rows * st.width * st.dtype.size
    rng = np.random.default_rng(seed)
    raw = np.zeros((cur,), dtype=np.uint8)
    slab = mx.array(raw)
    mx.eval(slab)
    # Seed valid quantized K/V across all rows so attention sees realistic data.
    k_f = mx.array(rng.standard_normal((1, H, rows, D)) * 0.2, dtype=dtype)
    v_f = mx.array(rng.standard_normal((1, H, rows, D)) * 0.2, dtype=dtype)
    kw, ks, kb = mx.quantize(k_f, group_size=64, bits=8)
    vw, vs, vb = mx.quantize(v_f, group_size=64, bits=8)
    mx.eval(kw, ks, kb, vw, vs, vb)
    table = mx.array([list(range(extent_pages))], dtype=mx.int32)
    params = mx.array([0], dtype=mx.int32)
    mx.eval(table, params)
    pool = kq.KVPoolRef([slab], [extent_pages], roffs, table, P, specs, params, 0, -1)
    slab = kq.kv_pool_scatter(pool, [kw, ks, kb, vw, vs, vb], 0)[0]
    mx.eval(slab)
    return slab, specs, roffs


@metal
@pytest.mark.parametrize("D", [64, 128])
def test_h8_kv8_6stream_direct_replay_moved_bases(D):
    """6-stream kv8 views on one extent slab replay in place via
    kq.fuse_graph(..., direct=True) and fused_bind/bound_call across moved
    bases and same-size extents with zero relearns (including D=64 scale width=1)."""
    H = 8
    GQA = 4
    P = 64
    L = 128
    cap = 4 * P
    extent_pages = 12
    dtype = mx.bfloat16
    scale = D**-0.5

    s0, specs, roffs = _make_kv8_slab(extent_pages, P, H, D, dtype, seed=301 + D)
    s1, _, _ = _make_kv8_slab(extent_pages, P, H, D, dtype, seed=401 + D)

    def views(slab, base_page):
        r0 = base_page * P
        vs = [
            kq.kv_pool_view(slab, extent_pages, P, st, ro, r0, cap)
            for st, ro in zip(specs, roffs, strict=True)
        ]
        mx.eval(*vs)
        return vs

    def plain_decode(q, slab, base_page, length):
        r0 = base_page * P
        vs = [
            kq.kv_pool_view(slab, extent_pages, P, st, ro, r0, length)
            for st, ro in zip(specs, roffs, strict=True)
        ]
        mx.eval(*vs)
        kw, ks, kb, vw, vs_, vb = [mx.contiguous(a) for a in vs]
        mx.eval(kw, ks, kb, vw, vs_, vb)
        y = kq.sdpa_decode_gqa(
            q,
            kw,
            vw,
            scale,
            k_scales=ks,
            k_biases=kb,
            v_scales=vs_,
            v_biases=vb,
        )
        mx.eval(y)
        return y

    def new_kv8(seed):
        rng = np.random.default_rng(seed)
        kf = mx.array(rng.standard_normal((1, H, 1, D)) * 0.2, dtype=dtype)
        vf = mx.array(rng.standard_normal((1, H, 1, D)) * 0.2, dtype=dtype)
        kw, ks, kb = mx.quantize(kf, group_size=64, bits=8)
        vw, vs_, vb = mx.quantize(vf, group_size=64, bits=8)
        mx.eval(kw, ks, kb, vw, vs_, vb)
        return [kw, ks, kb, vw, vs_, vb]

    held_before = [_bits(v).copy() for v in views(s0, 0)]
    mx.random.seed(19 + D)
    q = mx.random.normal((1, H * GQA, 1, D)).astype(dtype)
    mx.eval(q)

    def graph(v0, v1, v2, v3, v4, v5, x0, x1, x2, x3, x4, x5, p):
        o0 = kq.kv_append_strided(v0, x0, L, params=p, offset_slot=0)
        o1 = kq.kv_append_strided(v1, x1, L, params=p, offset_slot=0)
        o2 = kq.kv_append_strided(v2, x2, L, params=p, offset_slot=0)
        o3 = kq.kv_append_strided(v3, x3, L, params=p, offset_slot=0)
        o4 = kq.kv_append_strided(v4, x4, L, params=p, offset_slot=0)
        o5 = kq.kv_append_strided(v5, x5, L, params=p, offset_slot=0)
        y = kq.sdpa_decode_gqa(
            q,
            o0[:, :, : L + 1, :],
            o3[:, :, : L + 1, :],
            scale,
            k_scales=o1[:, :, : L + 1, :],
            k_biases=o2[:, :, : L + 1, :],
            v_scales=o4[:, :, : L + 1, :],
            v_biases=o5[:, :, : L + 1, :],
        )
        return [y, o0, o1, o2, o3, o4, o5]

    was = kq.env_cache(True)
    handle = None
    try:
        vs0 = views(s0, 4)
        xs0 = new_kv8(50)
        params = mx.array([L], dtype=mx.int32)
        mx.eval(params)
        ins0 = [*vs0, *xs0, params]
        handle = kq.fuse_graph(
            ins0,
            graph(*ins0),
            direct=True,
            params=12,
            param_ranges=[(0, 0, cap - 1)],
        )
        for step in range(3):
            xs = new_kv8(60 + step)
            outs = kq.fused_call(handle, [*vs0, *xs, params])
            mx.eval(*outs)
            for o in outs[1:]:
                assert kq.buffer_id(o) == kq.buffer_id(s0)
            np.testing.assert_array_equal(
                _bits(outs[0]), _bits(plain_decode(q, s0, 4, L + 1))
            )

        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        replays_before = info["replays"]

        moved_cases = [
            (s0, 8, L, 71),
            (s1, 4, L, 72),
            (s1, 8, L - 3, 73),
        ]
        for idx, (slab, base_page, write_off, seed) in enumerate(moved_cases, start=1):
            vs = views(slab, base_page)
            xs = new_kv8(seed)
            p_step = mx.array([write_off], dtype=mx.int32)
            mx.eval(p_step)
            outs = kq.fused_call(handle, [*vs, *xs, p_step])
            mx.eval(*outs)
            info_now = kq.fused_direct_info(handle)
            assert info_now["state"] == "replay", info_now
            assert info_now["plain_runs"] == 0, info_now
            assert info_now["replays"] == replays_before + idx, info_now
            for o in outs[1:]:
                assert kq.buffer_id(o) == kq.buffer_id(slab)
            for st, ro, x_in in zip(specs, roffs, xs, strict=True):
                landed = kq.kv_pool_view(
                    slab, extent_pages, P, st, ro, base_page * P + write_off, 1
                )
                mx.eval(landed)
                np.testing.assert_array_equal(_bits(landed), _bits(x_in))
            np.testing.assert_array_equal(
                _bits(outs[0]), _bits(plain_decode(q, slab, base_page, L + 1))
            )

        # Bound session replay on a moved base in s1.
        ses = kq.bound_session()
        try:
            vs_b = views(s1, 6)
            xs_b = new_kv8(88)
            p_b = mx.array([L], dtype=mx.int32)
            mx.eval(p_b)
            outs_b = kq.bound_call(ses, handle, [*vs_b, *xs_b, p_b])
            copied = kq.bound_copy(ses, [outs_b[0]])
            kq.bound_commit(ses)
        finally:
            kq.bound_session_close(ses)
        mx.eval(copied[0])
        np.testing.assert_array_equal(
            _bits(copied[0]), _bits(plain_decode(q, s1, 6, L + 1))
        )
        info_after = kq.fused_direct_info(handle)
        assert info_after["plain_runs"] == 0, info_after
        assert info_after["replays"] == replays_before + len(moved_cases) + 1

        # Neighbouring span in s0 stayed untouched.
        for v_now, b_ref in zip(views(s0, 0), held_before, strict=True):
            np.testing.assert_array_equal(_bits(v_now), b_ref)
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was)


@metal
def test_kvarn_4stream_single_run_zero_copy_and_direct_replay():
    """Zero-copy strided kv_pool_view reads in sdpa_decode_gqa_kvarn and
    sdpa_fa_verify_kvarn, non-conforming fallback copy paths, and 4-stream
    direct replay across moved bases within same-size extents."""
    H = 4
    GQA = 2
    D = 256
    sl = D // 128
    k_bits, v_bits = 6, 4
    P = 128
    extent_pages = 8
    g_cap = 2  # 2 sealed records (256 tokens) per single-run view
    sink_cap = 128
    N = sink_cap + g_cap * 128 + 37  # 128 sink + 256 sealed + 37 live
    dtype = mx.float16
    scale = D**-0.5

    specs = [
        kq.KVStream(H, sl * 512 * k_bits, 128, mx.uint32),
        kq.KVStream(H, sl * 384, 128, mx.float16),
        kq.KVStream(H, sl * 512 * v_bits, 128, mx.uint32),
        kq.KVStream(H, sl * 384, 128, mx.float16),
    ]

    def make_kvarn_slab(seed):
        rng = np.random.default_rng(seed)
        roffs = []
        cur = 0
        for st in specs:
            cur = _align_up(cur, 16)
            roffs.append(cur)
            cur += H * extent_pages * st.width * st.dtype.size
        slab = mx.zeros((cur,), dtype=mx.uint8)
        mx.eval(slab)
        # Quantize extent_pages records across all heads.
        kx = mx.array(
            rng.standard_normal((1, H, extent_pages * 128, D)) * 0.2, dtype=mx.float16
        )
        vx = mx.array(
            rng.standard_normal((1, H, extent_pages * 128, D)) * 0.2, dtype=mx.float16
        )
        kxs = kx.reshape(1, H, extent_pages * 128, sl, 128).transpose(0, 1, 3, 2, 4)
        vxs = vx.reshape(1, H, extent_pages * 128, sl, 128).transpose(0, 1, 3, 2, 4)
        ck, ak = kq.kvarn_quantize(kxs, k_bits, "k")
        cv, av = kq.kvarn_quantize(vxs, v_bits, "v")
        ck = ck.transpose(0, 1, 3, 2, 4).reshape(1, H, extent_pages, sl * 512 * k_bits)
        cv = cv.transpose(0, 1, 3, 2, 4).reshape(1, H, extent_pages, sl * 512 * v_bits)
        ak = ak.transpose(0, 1, 3, 2, 4, 5).reshape(1, H, extent_pages, sl * 384)
        av = av.transpose(0, 1, 3, 2, 4, 5).reshape(1, H, extent_pages, sl * 384)
        table = mx.array([list(range(extent_pages))], dtype=mx.int32)
        params = mx.array([0], dtype=mx.int32)
        mx.eval(ck, ak, cv, av, table, params)
        pool = kq.KVPoolRef(
            [slab], [extent_pages], roffs, table, P, specs, params, 0, -1
        )
        slab = kq.kv_pool_scatter(pool, [ck, ak, cv, av], 0)[0]
        mx.eval(slab)
        return slab, roffs

    s0, roffs = make_kvarn_slab(501)
    s1, _ = make_kvarn_slab(502)

    rng = np.random.default_rng(503)
    stage_k = mx.array(
        rng.standard_normal((1, H, sink_cap + 128, D)) * 0.2, dtype=mx.float16
    )
    stage_v = mx.array(
        rng.standard_normal((1, H, sink_cap + 128, D)) * 0.2, dtype=mx.float16
    )
    q_dec = mx.array(rng.standard_normal((1, H * GQA, 1, D)) * 0.2, dtype=dtype)
    q_ver = mx.array(rng.standard_normal((1, H, GQA * 4, D)) * 0.2, dtype=dtype)
    mx.eval(stage_k, stage_v, q_dec, q_ver)

    def run_views(slab, base_rec):
        ck = kq.kv_pool_view(slab, extent_pages, P, specs[0], roffs[0], base_rec, g_cap)
        ak_flat = kq.kv_pool_view(
            slab, extent_pages, P, specs[1], roffs[1], base_rec, g_cap
        )
        cv = kq.kv_pool_view(slab, extent_pages, P, specs[2], roffs[2], base_rec, g_cap)
        av_flat = kq.kv_pool_view(
            slab, extent_pages, P, specs[3], roffs[3], base_rec, g_cap
        )
        ak = ak_flat.reshape(1, H, g_cap, 3 * sl, 128)
        av = av_flat.reshape(1, H, g_cap, 3 * sl, 128)
        mx.eval(ck, ak, cv, av)
        # Verify zero-copy: all 4 views share the slab buffer directly.
        sid = kq.buffer_id(slab)
        assert kq.buffer_id(ck) == sid
        assert kq.buffer_id(ak) == sid
        assert kq.buffer_id(cv) == sid
        assert kq.buffer_id(av) == sid
        return ck, ak, cv, av

    ck0, ak0, cv0, av0 = run_views(s0, 1)
    # Contiguous reference
    ck_c, ak_c, cv_c, av_c = [mx.contiguous(a) for a in (ck0, ak0, cv0, av0)]
    mx.eval(ck_c, ak_c, cv_c, av_c)

    # 1) Zero-copy strided decode and verify match contiguous reference bit-for-bit.
    y_dec_v, l_dec_v = kq.sdpa_decode_gqa_kvarn(
        q_dec,
        ck0,
        ak0,
        cv0,
        av0,
        stage_k,
        stage_v,
        N,
        scale,
        k_bits,
        v_bits,
        splits=4,
        return_lse=True,
    )
    y_dec_c, l_dec_c = kq.sdpa_decode_gqa_kvarn(
        q_dec,
        ck_c,
        ak_c,
        cv_c,
        av_c,
        stage_k,
        stage_v,
        N,
        scale,
        k_bits,
        v_bits,
        splits=4,
        return_lse=True,
    )
    y_ver_v, l_ver_v = kq.sdpa_fa_verify_kvarn(
        q_ver,
        ck0,
        ak0,
        cv0,
        av0,
        stage_k,
        stage_v,
        N,
        scale,
        k_bits,
        v_bits,
        4,
        splits=4,
        return_lse=True,
    )
    y_ver_c, l_ver_c = kq.sdpa_fa_verify_kvarn(
        q_ver,
        ck_c,
        ak_c,
        cv_c,
        av_c,
        stage_k,
        stage_v,
        N,
        scale,
        k_bits,
        v_bits,
        4,
        splits=4,
        return_lse=True,
    )
    mx.eval(y_dec_v, l_dec_v, y_dec_c, l_dec_c, y_ver_v, l_ver_v, y_ver_c, l_ver_c)
    np.testing.assert_array_equal(_bits(y_dec_v), _bits(y_dec_c))
    np.testing.assert_array_equal(_bits(l_dec_v), _bits(l_dec_c))
    np.testing.assert_array_equal(_bits(y_ver_v), _bits(y_ver_c))
    np.testing.assert_array_equal(_bits(l_ver_v), _bits(l_ver_c))

    # 2) Non-conforming layout fallback copies across every guard clause of
    #    sdpa_kvarn_codes, sdpa_kvarn_axes, and sdpa_kvarn_stage produce
    #    bit-identical results to contiguous inputs.
    ck_t = mx.contiguous(ck_c.transpose(0, 1, 3, 2)).transpose(0, 1, 3, 2)
    ak_t = mx.contiguous(ak_c.transpose(0, 1, 2, 4, 3)).transpose(0, 1, 2, 4, 3)
    stk_pad = mx.concatenate([stage_k, mx.zeros_like(stage_k)], axis=3)
    stk_bad = stk_pad[:, :, :, :D]  # strides(2) == 2*D != D
    # Negative strides on codes, axes, and stage
    ck_neg = mx.contiguous(ck_c[:, :, ::-1, :])[:, :, ::-1, :]
    ak_neg = mx.contiguous(ak_c[:, :, ::-1, :, :])[:, :, ::-1, :, :]
    stk_neg = mx.contiguous(stage_k[:, ::-1, :, :])[:, ::-1, :, :]
    # Misaligned offsets (codes: +4 bytes % 16 != 0; stage: +2 bytes % 8 != 0)
    ck_flat = mx.concatenate(
        [mx.zeros((1,), dtype=mx.uint32), ck_c.reshape(-1)], axis=0
    )
    ck_mis = ck_flat[1:].reshape(ck_c.shape)
    stk_flat = mx.concatenate(
        [mx.zeros((1,), dtype=mx.float16), stage_k.reshape(-1)], axis=0
    )
    stk_mis = stk_flat[1:].reshape(stage_k.shape)
    # Stage head stride not a multiple of 4 halves (1-half pad between heads)
    sk_h = stage_k.reshape(H, (sink_cap + 128) * D)
    sk_hpad = mx.concatenate([sk_h, mx.zeros((H, 1), dtype=mx.float16)], axis=1)
    stk_hbad = sk_hpad[:, :-1].reshape(1, H, sink_cap + 128, D)
    # Odd-byte-offset axes_k (a.offset() % 2 != 0 via uint8 slice + view)
    ak_u8 = mx.concatenate(
        [mx.zeros((1,), dtype=mx.uint8), ak_c.view(mx.uint8).reshape(-1)], axis=0
    )
    ak_odd = ak_u8[1:].view(mx.float16).reshape(ak_c.shape)
    # Misaligned record stride on codes_k (strides(2) % 4 != 0 while offset % 16 == 0)
    ck_rpad = mx.concatenate(
        [ck_c, mx.zeros((1, H, g_cap, 1), dtype=mx.uint32)], axis=3
    )
    ck_rbad = ck_rpad[:, :, :, : ck_c.shape[3]]
    # axes_k strides(3) != 128 while strides(4) == 1
    ak_s3pad = mx.concatenate(
        [ak_c, mx.zeros((1, H, g_cap, 3 * sl, 1), dtype=mx.float16)], axis=4
    )
    ak_s3bad = ak_s3pad[:, :, :, :, :128]
    # stage_k strides(3) != 1
    stk_s3bad = mx.contiguous(stage_k.transpose(0, 1, 3, 2)).transpose(0, 1, 3, 2)
    mx.eval(
        ck_t,
        ak_t,
        stk_bad,
        ck_neg,
        ak_neg,
        stk_neg,
        ck_mis,
        stk_mis,
        stk_hbad,
        ak_u8,
        ak_odd,
        ck_rpad,
        ck_rbad,
        ak_s3pad,
        ak_s3bad,
        stk_s3bad,
    )
    # Confirm MLX reshape/slice preserved zero-copy misaligned/strided views so
    # the eval-time guards actually exercise their fallback copies. (MLX
    # uint8[1:].view(float16) already copies odd-byte views to 2-byte alignment,
    # so ak_odd checks functional equivalence while the assertions below verify
    # zero-copy buffer sharing for the remaining misaligned/strided cases.)
    assert kq.buffer_id(ck_mis) == kq.buffer_id(ck_flat)
    assert kq.buffer_id(stk_mis) == kq.buffer_id(stk_flat)
    assert kq.buffer_id(stk_hbad) == kq.buffer_id(sk_hpad)
    assert kq.buffer_id(ck_rbad) == kq.buffer_id(ck_rpad)
    assert kq.buffer_id(ak_s3bad) == kq.buffer_id(ak_s3pad)

    for c_in, a_in, s_in in [
        (ck_t, ak_t, stk_bad),
        (ck_neg, ak_neg, stk_neg),
        (ck_mis, ak0, stk_mis),
        (ck0, ak0, stk_hbad),
        (ck_rbad, ak_odd, stk_s3bad),
        (ck0, ak_s3bad, stage_k),
    ]:
        y_dec_fb = kq.sdpa_decode_gqa_kvarn(
            q_dec,
            c_in,
            a_in,
            cv0,
            av0,
            s_in,
            stage_v,
            N,
            scale,
            k_bits,
            v_bits,
            splits=4,
        )
        y_ver_fb = kq.sdpa_fa_verify_kvarn(
            q_ver,
            c_in,
            a_in,
            cv0,
            av0,
            s_in,
            stage_v,
            N,
            scale,
            k_bits,
            v_bits,
            4,
            splits=4,
        )
        mx.eval(y_dec_fb, y_ver_fb)
        np.testing.assert_array_equal(_bits(y_dec_fb), _bits(y_dec_c))
        np.testing.assert_array_equal(_bits(y_ver_fb), _bits(y_ver_c))

    # 2b) B > 1, H > 1 non-batch-contiguous codes, axes & stage
    #     (strides(0) != H*strides(1)) in sdpa_decode_gqa_kvarn, plus
    #     B > 1, H == 1 misaligned batch stride (strides(0) % 4 != 0) on stage_k
    #     and codes_k, and B > 1, H > 1 non-batch-contiguous k/v on
    #     sdpa_fa_verify (D=64 guarantees the non-NAX simdgroup path).
    q_b2 = mx.concatenate([q_dec, q_dec], axis=0)
    ck_b2 = mx.concatenate([ck_c, ck_c], axis=0)
    cv_b2 = mx.concatenate([cv_c, cv_c], axis=0)
    ak_b2 = mx.concatenate([ak_c, ak_c], axis=0)
    av_b2 = mx.concatenate([av_c, av_c], axis=0)
    sk_b2 = mx.concatenate([stage_k, stage_k], axis=0)
    sv_b2 = mx.concatenate([stage_v, stage_v], axis=0)
    # Pad an extra head slot along axis 1 and slice back so strides(0) != H*strides(1)
    ck_b2_nb = mx.concatenate([ck_b2, ck_b2[:, :1]], axis=1)[:, :H]
    cv_b2_nb = mx.concatenate([cv_b2, cv_b2[:, :1]], axis=1)[:, :H]
    ak_b2_nb = mx.concatenate([ak_b2, ak_b2[:, :1]], axis=1)[:, :H]
    sk_b2_nb = mx.concatenate([sk_b2, sk_b2[:, :1]], axis=1)[:, :H]
    mx.eval(
        q_b2,
        ck_b2,
        cv_b2,
        ak_b2,
        av_b2,
        sk_b2,
        sv_b2,
        ck_b2_nb,
        cv_b2_nb,
        ak_b2_nb,
        sk_b2_nb,
    )
    y_b2_ref = kq.sdpa_decode_gqa_kvarn(
        q_b2,
        ck_b2,
        ak_b2,
        cv_b2,
        av_b2,
        sk_b2,
        sv_b2,
        N,
        scale,
        k_bits,
        v_bits,
        splits=4,
    )
    y_b2_nb = kq.sdpa_decode_gqa_kvarn(
        q_b2,
        ck_b2_nb,
        ak_b2_nb,
        cv_b2_nb,
        av_b2,
        sk_b2_nb,
        sv_b2,
        N,
        scale,
        k_bits,
        v_bits,
        splits=4,
    )
    mx.eval(y_b2_ref, y_b2_nb)
    np.testing.assert_array_equal(_bits(y_b2_nb), _bits(y_b2_ref))

    # B = 2, H = 1 with strides(0) % 4 != 0 on codes_k and stage_k
    q_h1 = q_b2[:, :GQA, :, :]
    ck_h1 = mx.contiguous(ck_b2[:, :1, :, :])
    cv_h1 = mx.contiguous(cv_b2[:, :1, :, :])
    ak_h1 = mx.contiguous(ak_b2[:, :1, :, :, :])
    av_h1 = mx.contiguous(av_b2[:, :1, :, :, :])
    sk_h1 = mx.contiguous(sk_b2[:, :1, :, :])
    sv_h1 = mx.contiguous(sv_b2[:, :1, :, :])
    ck_h1_pad = mx.concatenate(
        [ck_h1.reshape(2, -1), mx.zeros((2, 1), dtype=mx.uint32)], axis=1
    )
    ck_h1_bstr = ck_h1_pad[:, :-1].reshape(ck_h1.shape)
    sk_h1_pad = mx.concatenate(
        [sk_h1.reshape(2, -1), mx.zeros((2, 1), dtype=mx.float16)], axis=1
    )
    sk_h1_bstr = sk_h1_pad[:, :-1].reshape(sk_h1.shape)
    mx.eval(
        q_h1,
        ck_h1,
        cv_h1,
        ak_h1,
        av_h1,
        sk_h1,
        sv_h1,
        ck_h1_pad,
        ck_h1_bstr,
        sk_h1_pad,
        sk_h1_bstr,
    )
    assert kq.buffer_id(ck_h1_bstr) == kq.buffer_id(ck_h1_pad)
    assert kq.buffer_id(sk_h1_bstr) == kq.buffer_id(sk_h1_pad)
    y_h1_ref = kq.sdpa_decode_gqa_kvarn(
        q_h1,
        ck_h1,
        ak_h1,
        cv_h1,
        av_h1,
        sk_h1,
        sv_h1,
        N,
        scale,
        k_bits,
        v_bits,
        splits=4,
    )
    y_h1_bstr = kq.sdpa_decode_gqa_kvarn(
        q_h1,
        ck_h1_bstr,
        ak_h1,
        cv_h1,
        av_h1,
        sk_h1_bstr,
        sv_h1,
        N,
        scale,
        k_bits,
        v_bits,
        splits=4,
    )
    mx.eval(y_h1_ref, y_h1_bstr)
    np.testing.assert_array_equal(_bits(y_h1_bstr), _bits(y_h1_ref))

    # B = 2, H = 2 non-batch-contiguous k/v on sdpa_fa_verify (D=64 -> !nax_pass1)
    rng_v = np.random.default_rng(509)
    q_v64 = mx.array(rng_v.standard_normal((2, 2, 8, 64)) * 0.2, dtype=mx.float16)
    k_v64 = mx.array(rng_v.standard_normal((2, 2, 32, 64)) * 0.2, dtype=mx.float16)
    v_v64 = mx.array(rng_v.standard_normal((2, 2, 32, 64)) * 0.2, dtype=mx.float16)
    k_v64_nb = mx.concatenate([k_v64, k_v64[:, :1]], axis=1)[:, :2]
    v_v64_nb = mx.concatenate([v_v64, v_v64[:, :1]], axis=1)[:, :2]
    mx.eval(q_v64, k_v64, v_v64, k_v64_nb, v_v64_nb)
    yv64_ref = kq.sdpa_fa_verify(q_v64, k_v64, v_v64, 64**-0.5, 4, splits=2)
    yv64_nb = kq.sdpa_fa_verify(q_v64, k_v64_nb, v_v64_nb, 64**-0.5, 4, splits=2)
    mx.eval(yv64_ref, yv64_nb)
    np.testing.assert_array_equal(_bits(yv64_nb), _bits(yv64_ref))

    # 2c) g_cap == 0 (empty codes/axes, N <= sink_cap + 127) with no mx.contiguous
    N_empty = sink_cap + 37
    ck_e = mx.zeros((1, H, 0, sl * 512 * k_bits), dtype=mx.uint32)
    cv_e = mx.zeros((1, H, 0, sl * 512 * v_bits), dtype=mx.uint32)
    ak_e = mx.zeros((1, H, 0, 3 * sl, 128), dtype=mx.float16)
    av_e = mx.zeros((1, H, 0, 3 * sl, 128), dtype=mx.float16)
    mx.eval(ck_e, cv_e, ak_e, av_e)
    yd_e = kq.sdpa_decode_gqa_kvarn(
        q_dec, ck_e, ak_e, cv_e, av_e, stage_k, stage_v, N_empty, scale, k_bits, v_bits
    )
    yv_e = kq.sdpa_fa_verify_kvarn(
        q_ver,
        ck_e,
        ak_e,
        cv_e,
        av_e,
        stage_k,
        stage_v,
        N_empty,
        scale,
        k_bits,
        v_bits,
        4,
    )
    mx.eval(yd_e, yv_e)
    assert np.all(np.isfinite(np.array(yd_e.astype(mx.float32))))
    assert np.all(np.isfinite(np.array(yv_e.astype(mx.float32))))

    # 3) Direct replay over 4-stream single-run views on one slab at moved bases.
    was = kq.env_cache(True)
    handle = None
    try:
        ins0 = [q_dec, ck0, ak0, cv0, av0, stage_k, stage_v]
        handle = kq.fuse_graph(
            ins0,
            [
                kq.sdpa_decode_gqa_kvarn(
                    q_dec,
                    ck0,
                    ak0,
                    cv0,
                    av0,
                    stage_k,
                    stage_v,
                    N,
                    scale,
                    k_bits,
                    v_bits,
                    splits=4,
                )
            ],
            direct=True,
        )
        for _ in range(3):
            out = kq.fused_call(handle, ins0)[0]
            mx.eval(out)
            np.testing.assert_array_equal(_bits(out), _bits(y_dec_c))
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        replays0 = info["replays"]

        for idx, (slab, base_rec) in enumerate([(s0, 4), (s1, 1), (s1, 5)], start=1):
            ck, ak, cv, av = run_views(slab, base_rec)
            out = kq.fused_call(handle, [q_dec, ck, ak, cv, av, stage_k, stage_v])[0]
            ref = kq.sdpa_decode_gqa_kvarn(
                q_dec,
                mx.contiguous(ck),
                mx.contiguous(ak),
                mx.contiguous(cv),
                mx.contiguous(av),
                stage_k,
                stage_v,
                N,
                scale,
                k_bits,
                v_bits,
                splits=4,
            )
            mx.eval(out, ref)
            info_now = kq.fused_direct_info(handle)
            assert info_now["state"] == "replay", info_now
            assert info_now["plain_runs"] == 0, info_now
            assert info_now["replays"] == replays0 + idx, info_now
            np.testing.assert_array_equal(_bits(out), _bits(ref))
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was)


@metal
def test_direct_shared_buffer_indep_off_overlap_guard():
    """Shared-buffer non-overlapping views replay across moved offsets with
    changing relative gaps, while overlapping views decline replay safely, and
    interleaved multi-head views with overlapping bounding spans stay locked."""
    H, D = 1, 16
    cap = 16
    big = mx.arange(1 * H * 64 * D, dtype=mx.float16).reshape(1, H, 64, D)
    big2 = (big + mx.array(3.0, dtype=mx.float16)).astype(mx.float16)
    x = mx.ones((1, H, 2, D), dtype=mx.float16)
    mx.eval(big, big2, x)

    def make_pair(base, r_a, r_b):
        va = base[:, :, r_a : r_a + cap, :]
        vb = base[:, :, r_b : r_b + cap, :]
        mx.eval(va, vb)
        return va, vb

    def graph(va, vb, xin):
        oa = kq.kv_append_strided(va, xin, 0)
        ob = kq.kv_append_strided(vb, xin * mx.array(2.0, dtype=mx.float16), 2)
        return [oa + ob, oa, ob]

    was = kq.env_cache(True)
    handle = None
    try:
        va0, vb0 = make_pair(big, 0, 32)
        handle = kq.fuse_graph([va0, vb0, x], graph(va0, vb0, x), direct=True)
        for _ in range(3):
            out = kq.fused_call(handle, [va0, vb0, x])
            mx.eval(*out)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["plain_runs"] == 0, info
        r0 = info["replays"]

        # Non-overlapping moved bases with CHANGED relative gaps (36 != 32)
        # replay on the same buffer and on a second buffer with bit-exact outputs.
        for idx, (buf, ra, rb) in enumerate(
            [(big, 4, 40), (big2, 0, 32), (big2, 8, 44)], start=1
        ):
            buf_copy = mx.array(_bits(buf)).view(mx.float16)
            mx.eval(buf_copy)
            va, vb = make_pair(buf, ra, rb)
            out = kq.fused_call(handle, [va, vb, x])
            mx.eval(*out)
            info_now = kq.fused_direct_info(handle)
            assert info_now["replays"] == r0 + idx, info_now
            assert info_now["plain_runs"] == 0, info_now
            va_r, vb_r = make_pair(buf_copy, ra, rb)
            ref = graph(va_r, vb_r, x)
            mx.eval(*ref)
            for oi in range(len(ref)):
                np.testing.assert_array_equal(_bits(out[oi]), _bits(ref[oi]))
            np.testing.assert_array_equal(_bits(buf), _bits(buf_copy))

        # Odd row offset (r_a = 1 -> byte offset 32, so offset % 64 != 0) MUST
        # decline replay (plain_runs += 1) while still matching eager bit-for-bit.
        big2_odd_copy = mx.array(_bits(big2)).view(mx.float16)
        mx.eval(big2_odd_copy)
        va_odd, vb_odd = make_pair(big2, 1, 32)
        out_odd = kq.fused_call(handle, [va_odd, vb_odd, x])
        mx.eval(*out_odd)
        info_odd = kq.fused_direct_info(handle)
        assert info_odd["plain_runs"] == 1, info_odd
        assert info_odd["replays"] == r0 + 3, info_odd
        va_or, vb_or = make_pair(big2_odd_copy, 1, 32)
        ref_odd = graph(va_or, vb_or, x)
        mx.eval(*ref_odd)
        for oi in range(len(ref_odd)):
            np.testing.assert_array_equal(_bits(out_odd[oi]), _bits(ref_odd[oi]))
        np.testing.assert_array_equal(_bits(big2), _bits(big2_odd_copy))

        # Overlapping views on the same buffer MUST decline replay
        # (plain_runs += 1) while still computing the exact result.
        va_ov, vb_ov = make_pair(big2, 16, 24)  # [16, 32) overlaps [24, 40)
        big2_copy = mx.array(_bits(big2)).view(mx.float16)
        mx.eval(big2_copy)
        out_ov = kq.fused_call(handle, [va_ov, vb_ov, x])
        mx.eval(*out_ov)
        info_ov = kq.fused_direct_info(handle)
        assert info_ov["plain_runs"] == 2, info_ov
        assert info_ov["replays"] == r0 + 3, info_ov

        # Compare against eager execution on an identical copy.
        va_ref, vb_ref = make_pair(big2_copy, 16, 24)
        ref_ov = graph(va_ref, vb_ref, x)
        mx.eval(*ref_ov)
        for oi in range(len(ref_ov)):
            np.testing.assert_array_equal(_bits(out_ov[oi]), _bits(ref_ov[oi]))
        np.testing.assert_array_equal(_bits(big2), _bits(big2_copy))
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(was)

    # 2) Interleaved multi-head views (H = 2) have overlapping bounding spans
    #    at record time and stay group-locked: matching gap replays, changed gap
    #    declines replay.
    big_h2 = mx.arange(1 * 2 * 64 * D, dtype=mx.float16).reshape(1, 2, 64, D)
    x_h2 = mx.ones((1, 2, 2, D), dtype=mx.float16)
    mx.eval(big_h2, x_h2)
    was2 = kq.env_cache(True)
    h_il = None
    try:
        va_il0, vb_il0 = make_pair(big_h2, 0, 32)
        h_il = kq.fuse_graph(
            [va_il0, vb_il0, x_h2], graph(va_il0, vb_il0, x_h2), direct=True
        )
        for _ in range(3):
            mx.eval(*kq.fused_call(h_il, [va_il0, vb_il0, x_h2]))
        info_il = kq.fused_direct_info(h_il)
        assert info_il["state"] == "replay" and info_il["plain_runs"] == 0, info_il
        r_il0 = info_il["replays"]

        # Matching relative gap (32) still replays.
        va_same, vb_same = make_pair(big_h2, 4, 36)
        mx.eval(*kq.fused_call(h_il, [va_same, vb_same, x_h2]))
        assert kq.fused_direct_info(h_il)["replays"] == r_il0 + 1
        assert kq.fused_direct_info(h_il)["plain_runs"] == 0

        # Changed relative gap (36 != 32) declines replay because spans overlapped.
        va_diff, vb_diff = make_pair(big_h2, 4, 40)
        mx.eval(*kq.fused_call(h_il, [va_diff, vb_diff, x_h2]))
        assert kq.fused_direct_info(h_il)["replays"] == r_il0 + 1
        assert kq.fused_direct_info(h_il)["plain_runs"] == 1
    finally:
        if h_il is not None:
            kq.fuse_release(h_il)
        kq.env_cache(was2)

    # 3) Adjacent zero-pad shared-buffer inputs (hi_0 == lo_1) replay across
    #    moved independent offsets; adding a 0-element shared-buffer view at
    #    offset hi_0 == lo_1 keeps the buffer group-locked.
    packed = mx.arange(1 * 1 * 48 * D, dtype=mx.float16).reshape(1, 1, 48, D)
    mx.eval(packed)
    was3 = kq.env_cache(True)
    h_adj = h_emp = None
    try:
        va_e = packed[:, :, 0:16, :]
        vb_e = packed[:, :, 16:32, :]  # adjacent: hi_0 == lo_1
        mx.eval(va_e, vb_e)

        # 3a) Adjacent zero-pad non-empty inputs replay at moved independent gaps.
        h_adj = kq.fuse_graph([va_e, vb_e, x], graph(va_e, vb_e, x), direct=True)
        for _ in range(3):
            mx.eval(*kq.fused_call(h_adj, [va_e, vb_e, x]))
        info_a = kq.fused_direct_info(h_adj)
        assert info_a["state"] == "replay" and info_a["plain_runs"] == 0, info_a
        r_a0 = info_a["replays"]
        va_e2 = packed[:, :, 0:16, :]
        vb_e2 = packed[:, :, 24:40, :]
        mx.eval(va_e2, vb_e2)
        mx.eval(*kq.fused_call(h_adj, [va_e2, vb_e2, x]))
        assert kq.fused_direct_info(h_adj)["replays"] == r_a0 + 1
        assert kq.fused_direct_info(h_adj)["plain_runs"] == 0

        # 3b) 0-element shared-buffer input at boundary hi_0 == lo_1 keeps the
        #     buffer group-locked (independent move declines replay). Note that
        #     direct-listed MLX view ops return null buffers for 0-element
        #     outputs, so this exercises the shared-buffer empty-input guard.
        emp0 = mx.as_strided(packed, [1, 1, 0, D], [cap * D, cap * D, D, 1], cap * D)
        mx.eval(emp0)

        def g_empty_view(a, b, xin, emp):
            oa = kq.kv_append_strided(a, xin, 0)
            ob = kq.kv_append_strided(b, xin, 0)
            return [oa + ob, emp.transpose(0, 1, 2, 3)]

        h_emp = kq.fuse_graph(
            [va_e, vb_e, x, emp0],
            g_empty_view(va_e, vb_e, x, emp0),
            direct=True,
        )
        for _ in range(3):
            mx.eval(*kq.fused_call(h_emp, [va_e, vb_e, x, emp0]))
        info_e = kq.fused_direct_info(h_emp)
        assert info_e["state"] == "replay" and info_e["plain_runs"] == 0, info_e
        mx.eval(*kq.fused_call(h_emp, [va_e2, vb_e2, x, emp0]))
        assert kq.fused_direct_info(h_emp)["plain_runs"] == 1
    finally:
        if h_adj is not None:
            kq.fuse_release(h_adj)
        if h_emp is not None:
            kq.fuse_release(h_emp)
        kq.env_cache(was3)

    # 4) indep_off via bound_call / bound_commit + DirectOut kind == 2 at a
    #    non-zero offset inside a non-leader input (ob[:, :, 4:12, :]).
    b_buf0 = mx.arange(1 * 1 * 64 * D, dtype=mx.float16).reshape(1, 1, 64, D)
    b_buf1 = (b_buf0 + mx.array(5.0, dtype=mx.float16)).astype(mx.float16)
    mx.eval(b_buf0, b_buf1)

    def graph_subout(va, vb, xin):
        oa = kq.kv_append_strided(va, xin, 0)
        ob = kq.kv_append_strided(vb, xin * mx.array(2.0, dtype=mx.float16), 4)
        return [oa + ob, oa, ob[:, :, 4:12, :]]

    was4 = kq.env_cache(True)
    h_bnd = None
    sid = None
    try:
        va0, vb0 = make_pair(b_buf0, 0, 32)
        h_bnd = kq.fuse_graph(
            [va0, vb0, x], graph_subout(va0, vb0, x), direct=True, bound=True
        )
        for _ in range(3):
            mx.eval(*kq.fused_call(h_bnd, [va0, vb0, x]))
        assert kq.fused_direct_info(h_bnd)["state"] == "replay"

        sid = kq.bound_session()
        for buf, ra, rb in [(b_buf0, 4, 40), (b_buf1, 8, 44)]:
            buf_copy = mx.array(_bits(buf)).view(mx.float16)
            mx.eval(buf_copy)
            va, vb = make_pair(buf, ra, rb)
            res = kq.bound_call(sid, h_bnd, [va, vb, x])
            assert isinstance(res, list), f"bound_call refused: rc={res}"
            kq.bound_commit(sid)
            kq.bound_wait(sid)
            va_r, vb_r = make_pair(buf_copy, ra, rb)
            ref = graph_subout(va_r, vb_r, x)
            mx.eval(*ref)
            for oi in range(len(ref)):
                np.testing.assert_array_equal(_bits(res[oi]), _bits(ref[oi]))
            np.testing.assert_array_equal(_bits(buf), _bits(buf_copy))

        # Overlapping views must cause bound_call to refuse (int error code).
        va_ov, vb_ov = make_pair(b_buf1, 16, 24)
        rc_ov = kq.bound_call(sid, h_bnd, [va_ov, vb_ov, x])
        assert not isinstance(rc_ov, list), rc_ov
    finally:
        if sid is not None:
            kq.bound_session_close(sid)
        if h_bnd is not None:
            kq.fuse_release(h_bnd)
        kq.env_cache(was4)

    # 5) Negative-stride shared-buffer inputs with indep_off: moved bases with
    #    changed relative gaps replay bit-exact; overlapping views decline.
    neg_buf0 = mx.arange(1 * 1 * 64 * D, dtype=mx.float16).reshape(1, 1, 64, D)
    neg_buf1 = (neg_buf0 * mx.array(0.5, dtype=mx.float16)).astype(mx.float16)
    mx.eval(neg_buf0, neg_buf1)

    def make_neg_pair(base, r_a, r_b):
        va = base[:, :, r_a : r_a + cap, :][:, :, ::-1, :]
        vb = base[:, :, r_b : r_b + cap, :][:, :, ::-1, :]
        mx.eval(va, vb)
        return va, vb

    was5 = kq.env_cache(True)
    h_neg = None
    try:
        va_n0, vb_n0 = make_neg_pair(neg_buf0, 0, 32)
        h_neg = kq.fuse_graph([va_n0, vb_n0], [va_n0 + vb_n0], direct=True)
        for _ in range(3):
            out_n = kq.fused_call(h_neg, [va_n0, vb_n0])[0]
            mx.eval(out_n)
            np.testing.assert_array_equal(_bits(out_n), _bits(va_n0 + vb_n0))
        info_n = kq.fused_direct_info(h_neg)
        assert info_n["state"] == "replay" and info_n["plain_runs"] == 0, info_n
        rn0 = info_n["replays"]

        for idx, (buf, ra, rb) in enumerate(
            [(neg_buf0, 4, 40), (neg_buf1, 8, 44)], start=1
        ):
            va_n, vb_n = make_neg_pair(buf, ra, rb)
            out_n = kq.fused_call(h_neg, [va_n, vb_n])[0]
            ref_n = va_n + vb_n
            mx.eval(out_n, ref_n)
            info_now = kq.fused_direct_info(h_neg)
            assert info_now["replays"] == rn0 + idx, info_now
            assert info_now["plain_runs"] == 0, info_now
            np.testing.assert_array_equal(_bits(out_n), _bits(ref_n))

        # Overlapping negative-stride spans decline replay while staying exact.
        va_nov, vb_nov = make_neg_pair(neg_buf1, 16, 24)
        out_nov = kq.fused_call(h_neg, [va_nov, vb_nov])[0]
        ref_nov = va_nov + vb_nov
        mx.eval(out_nov, ref_nov)
        info_nov = kq.fused_direct_info(h_neg)
        assert info_nov["plain_runs"] == 1, info_nov
        assert info_nov["replays"] == rn0 + 2, info_nov
        np.testing.assert_array_equal(_bits(out_nov), _bits(ref_nov))
    finally:
        if h_neg is not None:
            kq.fuse_release(h_neg)
        kq.env_cache(was5)


@metal
def test_kv_append_strided_4stream_qsa_whole_indep_off_direct_check():
    """4-stream same-slab in-place kv_append_strided (qsa_whole pattern: K, V,
    raw indexer keys, and tpr=4 pooled block keys) replays under indep_off +
    KQ_FUSED_DIRECT_CHECK=1 across moved slab bases with different per-stream
    byte shifts, matching eager outputs and slab bytes bit-for-bit."""
    script = """
import math
import numpy as np
import mlx.core as mx
import mlx_kquant as kq


def _bits(a):
    mx.eval(a)
    return np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)


kq.env_cache(True)

H_kv, H_q, D = 2, 16, 256
H_idx, D_idx = 4, 128
ratio, topk, L = 4, 512, 2
P, ep, cap = 256, 12, 2048
cap_blk = cap // ratio
dtype = mx.float16
scale = 1.0 / math.sqrt(D)

specs = [
    kq.KVStream(H_kv, D, 1, dtype),
    kq.KVStream(H_kv, D, 1, dtype),
    kq.KVStream(1, D_idx, 1, dtype),
    kq.KVStream(1, D_idx, ratio, dtype),
]
roffs, cur = [], 0
for st in specs:
    cur = ((cur + 63) // 64) * 64
    roffs.append(cur)
    cur += st.heads * ep * (P // st.tokens_per_row) * st.width * st.dtype.size


def _make_slab(seed):
    rng = np.random.default_rng(seed)
    buf = np.zeros((cur,), dtype=np.uint8)
    for st, ro in zip(specs, roffs, strict=True):
        rows = ep * (P // st.tokens_per_row)
        vals = (rng.standard_normal((st.heads, rows, st.width)) * 0.2).astype(
            np.float16
        )
        raw = vals.view(np.uint8).reshape(-1)
        buf[ro : ro + raw.size] = raw
    arr = mx.array(buf)
    mx.eval(arr)
    return arr


def _mk_views(slab, bp):
    vs = [
        kq.kv_pool_view(
            slab,
            ep,
            P,
            st,
            ro,
            bp * (P // st.tokens_per_row),
            cap // st.tokens_per_row,
        )
        for st, ro in zip(specs, roffs, strict=True)
    ]
    mx.eval(*vs)
    return vs


def _make_step_inputs(seed):
    rng = np.random.default_rng(seed)
    xk = mx.array(
        (rng.standard_normal((1, H_kv, L, D)) * 0.2).astype(np.float16)
    )
    xv = mx.array(
        (rng.standard_normal((1, H_kv, L, D)) * 0.2).astype(np.float16)
    )
    xik = mx.array(
        (rng.standard_normal((1, 1, L, D_idx)) * 0.2).astype(np.float16)
    )
    xblk = mx.array(
        (rng.standard_normal((1, 1, 1, D_idx)) * 0.2).astype(np.float16)
    )
    q = mx.array(
        (rng.standard_normal((1, H_q, L, D)) * 0.2).astype(np.float16)
    )
    qi = mx.array(
        (rng.standard_normal((1, H_idx, L, D_idx)) * 0.2).astype(np.float16)
    )
    wi = mx.array(
        (rng.uniform(0.1, 1.0, (1, L, H_idx))).astype(np.float32)
    )
    mx.eval(xk, xv, xik, xblk, q, qi, wi)
    return [xk, xv, xik, xblk, q, qi, wi]


steps = mx.arange(1, L + 1, dtype=mx.int32)
mx.eval(steps)


def graph(vk, vv, vik, vblk, xk, xv, xik, xblk, q, qi, wi, p, off0, blk0):
    ok = kq.kv_append_strided(vk, xk, off0, params=p, offset_slot=0)
    ov = kq.kv_append_strided(vv, xv, off0, params=p, offset_slot=0)
    oik = kq.kv_append_strided(vik, xik, off0, params=p, offset_slot=0)
    oblk = kq.kv_append_strided(vblk, xblk, blk0, params=p, offset_slot=1)
    scores = kq.dsa_indexer_score_decode(
        qi,
        oblk.reshape(1, cap_blk, D_idx),
        wi,
        off0,
        ratio,
        params=p,
        q_offset_slot=0,
    )
    sel = kq.dsa_topk_indices(scores, topk, True)[:, 0].view(mx.int32)
    ends = mx.broadcast_to((p[0:1] + steps)[None], (1, L))
    y = kq.sdpa_paged_rows(
        q, ok, ov, scale, sel, ends, page_rows=ratio, tail_page=True
    )
    return [y, ok, ov, oik, oblk]


s0 = _make_slab(101)
s1 = _make_slab(202)
off_init = 2036
blk_init = off_init // ratio
p0 = mx.array([off_init, blk_init], dtype=mx.int32)
mx.eval(p0)

vs0 = _mk_views(s0, 0)
ins_step0 = _make_step_inputs(300)
h = kq.fuse_graph(
    [*vs0, *ins_step0, p0],
    graph(*vs0, *ins_step0, p0, off_init, blk_init),
    direct=True,
    params=11,
    param_ranges=[(0, 0, cap - L), (1, 0, cap_blk - 1)],
)
try:
    for step in range(3):
        s_ref = mx.array(_bits(s0))
        mx.eval(s_ref)
        step_ins = _make_step_inputs(310 + step)
        p_cur = mx.array([off_init, blk_init], dtype=mx.int32)
        mx.eval(p_cur)
        outs = kq.fused_call(h, [*vs0, *step_ins, p_cur])
        mx.eval(*outs)
        for o in outs[1:]:
            assert kq.buffer_id(o) == kq.buffer_id(s0)
        ref_outs = graph(
            *_mk_views(s_ref, 0), *step_ins, p_cur, off_init, blk_init
        )
        mx.eval(*ref_outs)
        np.testing.assert_array_equal(_bits(outs[0]), _bits(ref_outs[0]))
        np.testing.assert_array_equal(_bits(s0), _bits(s_ref))

    info0 = kq.fused_direct_info(h)
    assert info0["state"] == "replay" and info0["plain_runs"] == 0, info0
    replays_before = info0["replays"]

    # Moved bases on both slabs change all pairwise relative stream offsets.
    moved = [
        (s0, 2, 2038, 509, 401),
        (s0, 4, 2040, 510, 402),
        (s1, 0, 2042, 510, 403),
        (s1, 4, 2044, 511, 404),
    ]
    for idx, (slab, bp, off_i, blk_i, seed) in enumerate(moved, start=1):
        s_ref = mx.array(_bits(slab))
        mx.eval(s_ref)
        vs = _mk_views(slab, bp)
        step_ins = _make_step_inputs(seed)
        p_i = mx.array([off_i, blk_i], dtype=mx.int32)
        mx.eval(p_i)
        outs = kq.fused_call(h, [*vs, *step_ins, p_i])
        mx.eval(*outs)
        info_now = kq.fused_direct_info(h)
        assert info_now["state"] == "replay", info_now
        assert info_now["plain_runs"] == 0, info_now
        assert info_now["replays"] == replays_before + idx, info_now
        for o in outs[1:]:
            assert kq.buffer_id(o) == kq.buffer_id(slab)
        ref_outs = graph(
            *_mk_views(s_ref, bp), *step_ins, p_i, off_i, blk_i
        )
        mx.eval(*ref_outs)
        np.testing.assert_array_equal(_bits(outs[0]), _bits(ref_outs[0]))
        np.testing.assert_array_equal(_bits(slab), _bits(s_ref))

    # Bound session replay on a moved base in s1.
    s_bnd_ref = mx.array(_bits(s1))
    mx.eval(s_bnd_ref)
    ses = kq.bound_session()
    try:
        vs_b = _mk_views(s1, 2)
        step_b = _make_step_inputs(505)
        p_b = mx.array([2044, 511], dtype=mx.int32)
        mx.eval(p_b)
        outs_b = kq.bound_call(ses, h, [*vs_b, *step_b, p_b])
        assert isinstance(outs_b, list), f"bound_call refused: {outs_b}"
        copied = kq.bound_copy(ses, [outs_b[0]])
        kq.bound_commit(ses)
        kq.bound_wait(ses)
    finally:
        kq.bound_session_close(ses)
    ref_b = graph(*_mk_views(s_bnd_ref, 2), *step_b, p_b, 2044, 511)
    mx.eval(copied[0], *ref_b)
    np.testing.assert_array_equal(_bits(copied[0]), _bits(ref_b[0]))
    np.testing.assert_array_equal(_bits(s1), _bits(s_bnd_ref))
finally:
    kq.fuse_release(h)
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
