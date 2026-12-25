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
