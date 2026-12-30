"""Direct host-to-slab POSIX disk I/O tests for paged KV pools and sidecars.

Covers crc32c, kv_pool_pwrite_pages, kv_pool_pread_pages, kv_sidecar_pwrite,
and array_pread_new across multi-stream layouts, 1/2/4-byte dtypes, interior
None extent holes, multi-strip > 4 MiB records, sparse > 2 GiB offsets, CRC32C
hardware and software parity, failure reporting, every host input guard, and
Metal shared-event handoff under mx.set_cache_limit(0).
"""

from __future__ import annotations

import array as py_array
import errno
import fcntl
import os
import struct
import threading

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq


def _pid(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _ref_crc32c(data: bytes) -> int:
    """Bitwise Castagnoli CRC32C reference (RFC 3720 polynomial 0x82F63B78)."""
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF


def _bits(a: mx.array) -> np.ndarray:
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16))
    return np.array(a)


def _dtype_nbytes(dtype: mx.Dtype) -> int:
    return {
        mx.bool_: 1,
        mx.uint8: 1,
        mx.int8: 1,
        mx.uint16: 2,
        mx.int16: 2,
        mx.float16: 2,
        mx.bfloat16: 2,
        mx.uint32: 4,
        mx.int32: 4,
        mx.float32: 4,
        mx.uint64: 8,
        mx.int64: 8,
    }[dtype]


def _make_pool(
    layer_streams: list[list[kq.KVStream]],
    extent_pages: list[int],
    pool_page_rows: int,
    *,
    fill_byte: int | None = None,
    rng_seed: int | None = None,
    region_align: int = 128,
):
    """Allocate evaluated base slabs and flat region offsets for a multi-layer pool."""
    rng = np.random.default_rng(rng_seed) if rng_seed is not None else None
    layer_slabs: list[list[mx.array | None]] = []
    layer_region_offsets: list[list[int]] = []

    for streams in layer_streams:
        slabs: list[mx.array | None] = []
        offsets: list[int] = []
        for ep in extent_pages:
            if ep == 0:
                slabs.append(None)
                offsets.extend([0] * len(streams))
                continue
            cur = 0
            for st in streams:
                offsets.append(cur)
                spr = pool_page_rows // st.tokens_per_row
                rbytes = st.heads * ep * spr * st.width * _dtype_nbytes(st.dtype)
                cur = _align_up(cur + rbytes, region_align)
            total = _align_up(max(cur, 8), 8)
            if rng is not None:
                raw = rng.integers(0, 256, size=(total,), dtype=np.uint8)
                slab = mx.array(raw).view(mx.uint64)
            elif fill_byte is not None:
                raw = np.full((total,), fill_byte, dtype=np.uint8)
                slab = mx.array(raw).view(mx.uint64)
            else:
                slab = mx.zeros((total // 8,), dtype=mx.uint64)
            mx.eval(slab)
            slabs.append(slab)
        layer_slabs.append(slabs)
        layer_region_offsets.append(offsets)

    return layer_slabs, layer_region_offsets


def _extract_page_bytes(
    layer_slabs,
    extent_pages,
    layer_region_offsets,
    layer_streams,
    pool_page_rows: int,
    pid: int,
    valid_rows: int,
) -> bytes:
    """Reference Python packer matching PageRecord payload layout."""
    eid = pid >> 20
    slot = pid & ((1 << 20) - 1)
    chunks: list[bytes] = []
    for li, streams in enumerate(layer_streams):
        slab = layer_slabs[li][eid]
        assert slab is not None
        raw = np.array(slab.view(mx.uint8)).tobytes()
        ns = len(streams)
        for si, st in enumerate(streams):
            spr = pool_page_rows // st.tokens_per_row
            srows = valid_rows // st.tokens_per_row
            row_bytes = st.width * _dtype_nbytes(st.dtype)
            head_chunk = srows * row_bytes
            extent_rows = extent_pages[eid] * spr
            roff = layer_region_offsets[li][eid * ns + si]
            for h in range(st.heads):
                off = roff + (h * extent_rows + slot * spr) * row_bytes
                chunks.append(raw[off : off + head_chunk])
    return b"".join(chunks)


def _build_sidecar_header_meta(
    meta: bytes,
    arrays: list[mx.array],
    cache_hash: bytes,
    namespace_hash: bytes = b"N" * 16,
    kind: int = 1,
    format_version: int = 1,
    desc_table_offset_override: int | None = None,
    n_tensors_override: int | None = None,
    meta_bytes_override: int | None = None,
    magic: bytes = b"SD09",
) -> tuple[bytes, int]:
    """Construct a valid 64-byte SD09 header plus 64-byte-padded metadata blob."""
    padded_meta_len = _align_up(len(meta), 64)
    padded_meta = meta + b"\x00" * (padded_meta_len - len(meta))
    cur = 64 + padded_meta_len
    for arr in arrays:
        if arr.nbytes > 0:
            cur += _align_up(arr.nbytes, 64)
    desc_off = cur if desc_table_offset_override is None else desc_table_offset_override
    n_tensors = len(arrays) if n_tensors_override is None else n_tensors_override
    meta_len = len(meta) if meta_bytes_override is None else meta_bytes_override
    hdr_body = struct.pack(
        "<4sIIIQ16s16sI",
        magic,
        kind,
        meta_len,
        n_tensors,
        desc_off,
        cache_hash,
        namespace_hash,
        format_version,
    )
    hdr_crc = _ref_crc32c(hdr_body)
    return hdr_body + struct.pack("<I", hdr_crc) + padded_meta, desc_off


def _open_rw(path, nocache: bool = False) -> int:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    if nocache and hasattr(fcntl, "F_NOCACHE"):
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    return fd


# ---------------------------------------------------------------------------
# Exports, types, and RFC 3720 CRC32C parity
# ---------------------------------------------------------------------------


def test_exports_and_struct_fields():
    for name in (
        "KVPageIOItem",
        "KVPageIOResult",
        "KVSidecarTensorDesc",
        "crc32c",
        "kv_pool_pwrite_pages",
        "kv_pool_pread_pages",
        "kv_sidecar_pwrite",
        "array_pread_new",
    ):
        assert name in kq.__all__
        assert hasattr(kq, name)

    default_item = kq.KVPageIOItem()
    assert (
        default_item.fd,
        default_item.page_id,
        default_item.valid_rows,
        default_item.file_offset,
        default_item.expected_crc,
    ) == (-1, 0, 0, 0, 0)

    item = kq.KVPageIOItem(3, _pid(1, 2), 64, 16384)
    assert (item.fd, item.page_id, item.valid_rows, item.file_offset) == (
        3,
        _pid(1, 2),
        64,
        16384,
    )
    assert item.expected_crc == 0
    item.expected_crc = 0xDEADBEEF
    assert item.expected_crc == 0xDEADBEEF

    desc = kq.KVSidecarTensorDesc(7, 2, 11, 3, [1, 4, 8])
    assert (desc.tensor_tag, desc.layer_idx, desc.dtype_code, desc.ndim) == (
        7,
        2,
        11,
        3,
    )
    assert desc.shape == [1, 4, 8]


@pytest.mark.parametrize("sw_crc", ["0", "1"])
def test_crc32c_api(monkeypatch, sw_crc):
    was_cache = kq.env_cache(False)
    try:
        monkeypatch.setenv("KQ_KV_DISK_SW_CRC32", sw_crc)

        # RFC 3720 check vector and empty buffers.
        assert kq.crc32c(b"123456789") == 0xE3069283
        assert kq.crc32c(b"") == 0
        assert kq.crc32c(b"", 0x12345678) == 0x12345678
        assert kq.crc32c(bytearray()) == 0
        assert kq.crc32c(memoryview(b"")) == 0

        # Incremental init chaining across uneven split sizes.
        sample = bytes((i * 37 + 11) & 0xFF for i in range(257))
        expected = _ref_crc32c(sample)
        assert kq.crc32c(sample) == expected
        for split in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33, 100, 256, 257):
            c1 = kq.crc32c(sample[:split])
            c2 = kq.crc32c(sample[split:], c1)
            assert c2 == expected

        # Buffer protocol types including unaligned slices and C-contiguous ndarray.
        ba = bytearray(sample)
        mv = memoryview(ba)
        assert kq.crc32c(ba) == expected
        assert kq.crc32c(mv) == expected
        assert kq.crc32c(py_array.array("B", sample)) == expected
        for lo, hi in ((1, 256), (3, 4), (5, 7), (7, 10), (1, 16), (3, 20)):
            assert kq.crc32c(mv[lo:hi]) == _ref_crc32c(sample[lo:hi])
        arr_2d = np.frombuffer(sample[:240], dtype=np.uint8).reshape(15, 16)
        assert kq.crc32c(arr_2d) == _ref_crc32c(sample[:240])

        # Large buffer (>= 4096 bytes) exercises GIL release and matches chained halves.
        rng = np.random.default_rng(1337)
        big = rng.integers(0, 256, size=(65536 + 13,), dtype=np.uint8).tobytes()
        big_crc = kq.crc32c(big)
        half = 32771
        assert kq.crc32c(big[half:], kq.crc32c(big[:half])) == big_crc
        assert kq.crc32c(memoryview(big)[1:-1]) == kq.crc32c(big[1:-1])

        # Hardware and software CRC32C match on the same large payload.
        other = "1" if sw_crc == "0" else "0"
        monkeypatch.setenv("KQ_KV_DISK_SW_CRC32", other)
        assert kq.crc32c(big) == big_crc
        monkeypatch.setenv("KQ_KV_DISK_SW_CRC32", sw_crc)

        # Invalid buffer and argument types.
        with pytest.raises(BufferError):
            kq.crc32c(memoryview(bytearray(16))[::2])
        with pytest.raises((BufferError, ValueError)):
            kq.crc32c(np.arange(16, dtype=np.uint8)[::2])
        for bad in ("abc", 123, None):
            with pytest.raises(TypeError):
                kq.crc32c(bad)
        with pytest.raises(TypeError):
            kq.crc32c(b"abc", -1)
        with pytest.raises(TypeError):
            kq.crc32c(b"abc", 1 << 32)
    finally:
        kq.env_cache(was_cache)


@pytest.mark.parametrize("sw_crc", ["0", "1"])
def test_crc32c_rfc3720_vector_and_sw_parity(tmp_path, monkeypatch, sw_crc):
    was_cache = kq.env_cache(False)
    try:
        monkeypatch.setenv("KQ_KV_DISK_SW_CRC32", sw_crc)
        payload = b"123456789"
        assert _ref_crc32c(payload) == 0xE3069283

        arr = mx.array(np.frombuffer(payload, dtype=np.uint8))
        mx.eval(arr)
        cache_hash = bytes(range(16))
        hdr_meta, desc_off = _build_sidecar_header_meta(b'{"k":1}', [arr], cache_hash)
        descs = [kq.KVSidecarTensorDesc(1, 0, 2, 1, [9])]

        path = tmp_path / f"rfc3720_{sw_crc}.kvside"
        fd = _open_rw(path)
        try:
            disk_bytes, payload_crc = kq.kv_sidecar_pwrite(
                fd, hdr_meta, [arr], descs, cache_hash
            )
            assert disk_bytes == 16384
            raw = path.read_bytes()
            assert len(raw) == 16384
            # TensorDescriptor sits at desc_off and crc32c is at bytes [12..16).
            (tensor_crc,) = struct.unpack_from("<I", raw, desc_off + 12)
            (data_off, nbytes) = struct.unpack_from("<QQ", raw, desc_off + 80)
            assert tensor_crc == 0xE3069283
            assert nbytes == 9
            total_payload = desc_off + 96
            assert payload_crc == _ref_crc32c(raw[:total_payload])

            got = kq.array_pread_new([9], mx.uint8, fd, data_off, 0xE3069283, True)
            assert np.array_equal(_bits(got), np.frombuffer(payload, dtype=np.uint8))
            with pytest.raises(ValueError, match="CRC32C"):
                kq.array_pread_new([9], mx.uint8, fd, data_off, 0xE3069282, True)
        finally:
            os.close(fd)
    finally:
        kq.env_cache(was_cache)


# ---------------------------------------------------------------------------
# Multi-stream page pwrite / pread round-trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nocache", [False, True])
@pytest.mark.parametrize("sw_crc", ["0", "1"])
def test_heterogeneous_multistream_roundtrip_and_extent_independence(
    tmp_path, monkeypatch, nocache, sw_crc
):
    """Covers 1/2/4-byte dtypes, tpr in {1, 4, 16, 128}, interior None holes,
    and restoring into different extent sizes and slots."""
    was_cache = kq.env_cache(False)
    try:
        monkeypatch.setenv("KQ_KV_DISK_SW_CRC32", sw_crc)
        P = 128
        layer_streams = [
            # Layer 0: full attention f16/bf16 (2-byte, tpr=1)
            [kq.KVStream(4, 16, 1, mx.float16), kq.KVStream(4, 16, 1, mx.bfloat16)],
            # Layer 1: kv8 6 streams (1-byte codes + 2-byte scales/biases, tpr=1)
            [
                kq.KVStream(2, 16, 1, mx.uint8),
                kq.KVStream(2, 2, 1, mx.float16),
                kq.KVStream(2, 2, 1, mx.float16),
                kq.KVStream(2, 16, 1, mx.uint8),
                kq.KVStream(2, 2, 1, mx.float16),
                kq.KVStream(2, 2, 1, mx.float16),
            ],
            # Layer 2: pooled + kvarn-like (tpr=4, 16, 128, 4-byte u32/i32/f32)
            [
                kq.KVStream(2, 8, 4, mx.float32),
                kq.KVStream(1, 12, 16, mx.int32),
                kq.KVStream(2, 24, 128, mx.uint32),
            ],
        ]
        src_ep = [2, 0, 3, 0, 2]
        src_slabs, src_offs = _make_pool(layer_streams, src_ep, P, rng_seed=42)

        layout_hash = bytes(range(100, 116))
        src_pids = [_pid(0, 1), _pid(2, 0), _pid(2, 2), _pid(4, 1)]
        page_hashes = [bytes([i + 1] * 16) for i in range(len(src_pids))]

        payload_bytes = len(
            _extract_page_bytes(
                src_slabs, src_ep, src_offs, layer_streams, P, src_pids[0], P
            )
        )
        rec_stride = _align_up(payload_bytes + 64, 16384)

        path = tmp_path / f"seg_{int(nocache)}_{sw_crc}.kvseg"
        fd = _open_rw(path, nocache=nocache)
        try:
            w_items = [
                kq.KVPageIOItem(fd, pid, P, 16384 + idx * rec_stride)
                for idx, pid in enumerate(src_pids)
            ]
            wres = kq.kv_pool_pwrite_pages(
                src_slabs,
                src_ep,
                src_offs,
                layer_streams,
                P,
                w_items,
                page_hashes=page_hashes,
                layout_sig_hash=layout_hash,
                num_threads=2,
            )
            assert wres.failed_idx == []
            assert wres.failed_errno == []
            assert wres.bytes_transferred == len(src_pids) * rec_stride
            assert len(wres.crc32c) == len(src_pids)

            # Verify on-disk PG09 footer bytes for every written page.
            raw_file = path.read_bytes()
            for idx, pid in enumerate(src_pids):
                expected_payload = _extract_page_bytes(
                    src_slabs, src_ep, src_offs, layer_streams, P, pid, P
                )
                expected_crc = _ref_crc32c(expected_payload)
                assert wres.crc32c[idx] == expected_crc
                base = 16384 + idx * rec_stride
                assert raw_file[base : base + payload_bytes] == expected_payload
                ftr = raw_file[base + payload_bytes : base + payload_bytes + 64]
                magic, flags, ph, lh, vrows, pbytes, rsvd, pcrc, fcrc = struct.unpack(
                    "<4sI16s16sIIQII", ftr
                )
                assert magic == b"PG09"
                assert flags == 0
                assert ph == page_hashes[idx]
                assert lh == layout_hash
                assert vrows == P
                assert pbytes == payload_bytes
                assert rsvd == 0
                assert pcrc == expected_crc
                assert fcrc == _ref_crc32c(ftr[:60])
                pad = raw_file[base + payload_bytes + 64 : base + rec_stride]
                assert pad == b"\x00" * len(pad)

            # Restore into a pool with different extent sizes and interior holes.
            dst_ep = [0, 5, 0, 4]
            dst_slabs, dst_offs = _make_pool(layer_streams, dst_ep, P, fill_byte=0xA5)
            dst_pids = [_pid(1, 4), _pid(3, 1), _pid(1, 0), _pid(3, 3)]
            r_items = [
                kq.KVPageIOItem(
                    fd, dst_pids[idx], P, 16384 + idx * rec_stride, wres.crc32c[idx]
                )
                for idx in range(len(src_pids))
            ]
            rres = kq.kv_pool_pread_pages(
                dst_slabs,
                dst_ep,
                dst_offs,
                layer_streams,
                P,
                r_items,
                expected_page_hashes=page_hashes,
                layout_sig_hash=layout_hash,
                verify_crc=True,
                num_threads=4,
            )
            assert rres.failed_idx == []
            assert rres.failed_errno == []
            assert rres.bytes_transferred == len(src_pids) * rec_stride
            assert rres.crc32c == wres.crc32c

            for idx in range(len(src_pids)):
                want = _extract_page_bytes(
                    src_slabs, src_ep, src_offs, layer_streams, P, src_pids[idx], P
                )
                got = _extract_page_bytes(
                    dst_slabs, dst_ep, dst_offs, layer_streams, P, dst_pids[idx], P
                )
                assert got == want

            # Untouched slot in destination extent retains 0xA5 sentinel bytes.
            untouched = _extract_page_bytes(
                dst_slabs, dst_ep, dst_offs, layer_streams, P, _pid(1, 2), P
            )
            assert untouched == b"\xa5" * len(untouched)
        finally:
            os.close(fd)
    finally:
        kq.env_cache(was_cache)


def test_16_extents_with_holes_and_partial_valid_rows_preserves_tail(tmp_path):
    P = 64
    layer_streams = [
        [kq.KVStream(2, 8, 1, mx.float16), kq.KVStream(2, 8, 4, mx.uint32)]
    ]
    # 16 extents with alternating interior holes.
    ep = [2 if (e % 3 != 1) else 0 for e in range(16)]
    src_slabs, src_offs = _make_pool(layer_streams, ep, P, rng_seed=7)
    dst_slabs, dst_offs = _make_pool(layer_streams, ep, P, fill_byte=0xFF)

    valid_rows = 24  # divisible by 1 and 4, < P=64
    live_extents = [e for e, n in enumerate(ep) if n > 0]
    pids = [_pid(e, e % 2) for e in live_extents]
    hashes = [struct.pack("<QQ", e, 0xCAFE) for e in live_extents]
    layout_hash = b"L" * 16

    payload_len = len(
        _extract_page_bytes(
            src_slabs, ep, src_offs, layer_streams, P, pids[0], valid_rows
        )
    )
    stride = _align_up(payload_len + 64, 16384)

    path = tmp_path / "ext16.kvseg"
    fd = _open_rw(path)
    try:
        w_items = [
            kq.KVPageIOItem(fd, pid, valid_rows, idx * stride)
            for idx, pid in enumerate(pids)
        ]
        wres = kq.kv_pool_pwrite_pages(
            src_slabs,
            ep,
            src_offs,
            layer_streams,
            P,
            w_items,
            page_hashes=hashes,
            layout_sig_hash=layout_hash,
            num_threads=4,
        )
        assert wres.failed_idx == []

        r_items = [
            kq.KVPageIOItem(fd, pid, valid_rows, idx * stride, wres.crc32c[idx])
            for idx, pid in enumerate(pids)
        ]
        rres = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            r_items,
            expected_page_hashes=hashes,
            layout_sig_hash=layout_hash,
            num_threads=4,
        )
        assert rres.failed_idx == []

        for pid in pids:
            want = _extract_page_bytes(
                src_slabs, ep, src_offs, layer_streams, P, pid, valid_rows
            )
            got = _extract_page_bytes(
                dst_slabs, ep, dst_offs, layer_streams, P, pid, valid_rows
            )
            assert got == want

            # Verify rows [valid_rows, P) in every stream and head stay 0xFF.
            eid = pid >> 20
            slot = pid & ((1 << 20) - 1)
            raw = np.array(dst_slabs[0][eid].view(mx.uint8)).tobytes()
            for si, st in enumerate(layer_streams[0]):
                spr = P // st.tokens_per_row
                v_srows = valid_rows // st.tokens_per_row
                rb = st.width * _dtype_nbytes(st.dtype)
                erows = ep[eid] * spr
                roff = dst_offs[0][eid * len(layer_streams[0]) + si]
                for h in range(st.heads):
                    tail_off = roff + (h * erows + slot * spr + v_srows) * rb
                    tail_len = (spr - v_srows) * rb
                    assert raw[tail_off : tail_off + tail_len] == b"\xff" * tail_len
    finally:
        os.close(fd)


def test_multistrip_large_page_roundtrip_and_bitflip(tmp_path):
    """Payload > 4 MiB exercises multi-strip pwrite and pread and CRC detection."""
    P = 256
    # 2 layers x 2 streams x 16 heads x 256 rows x 160 width x 2 B = 5,242,880 B (5 MiB)
    layer_streams = [
        [kq.KVStream(16, 160, 1, mx.float16), kq.KVStream(16, 160, 1, mx.float16)],
        [kq.KVStream(16, 160, 1, mx.float16), kq.KVStream(16, 160, 1, mx.float16)],
    ]
    ep = [1]
    src_slabs, src_offs = _make_pool(layer_streams, ep, P, rng_seed=99)
    dst_slabs, dst_offs = _make_pool(layer_streams, ep, P, fill_byte=0x00)

    payload_bytes = 2 * 2 * 16 * P * 160 * 2
    assert payload_bytes > 4 * 1024 * 1024
    disk_bytes = _align_up(payload_bytes + 64, 16384)
    ph = [b"P" * 16]
    lh = b"Q" * 16

    path = tmp_path / "big.kvseg"
    fd = _open_rw(path)
    try:
        wres = kq.kv_pool_pwrite_pages(
            src_slabs,
            ep,
            src_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 0), P, 0)],
            page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert wres.failed_idx == []
        assert wres.bytes_transferred == disk_bytes

        rres = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 0), P, 0, wres.crc32c[0])],
            expected_page_hashes=ph,
            layout_sig_hash=lh,
            num_threads=1,
        )
        assert rres.failed_idx == []
        for li in range(2):
            assert np.array_equal(_bits(dst_slabs[li][0]), _bits(src_slabs[li][0]))

        # Flip 1 bit in the second strip (past 4 MiB) and confirm CRC error -1.
        flip_pos = 4 * 1024 * 1024 + 123
        orig_byte = os.pread(fd, 1, flip_pos)
        os.pwrite(fd, bytes([orig_byte[0] ^ 0x01]), flip_pos)

        rres_bad = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 0), P, 0, wres.crc32c[0])],
            expected_page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert rres_bad.failed_idx == [0]
        assert rres_bad.failed_errno == [-1]
        assert rres_bad.bytes_transferred == 0
    finally:
        os.close(fd)


def test_sparse_64bit_file_offsets_past_2gib(tmp_path):
    """Verify 64-bit offsets past 2 GiB on sparse files without large disk usage."""
    P = 32
    layer_streams = [[kq.KVStream(2, 8, 1, mx.float16)]]
    ep = [2]
    src_slabs, src_offs = _make_pool(layer_streams, ep, P, rng_seed=123)
    dst_slabs, dst_offs = _make_pool(layer_streams, ep, P, fill_byte=0x00)

    big_off = (1 << 31) + 16384 * 5  # > 2 GiB, 16 KiB aligned
    ph = [b"H" * 16]
    lh = b"S" * 16

    path = tmp_path / "sparse.kvseg"
    fd = _open_rw(path)
    try:
        wres = kq.kv_pool_pwrite_pages(
            src_slabs,
            ep,
            src_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 1), P, big_off)],
            page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert wres.failed_idx == []

        rres = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 0), P, big_off, wres.crc32c[0])],
            expected_page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert rres.failed_idx == []
        want = _extract_page_bytes(
            src_slabs, ep, src_offs, layer_streams, P, _pid(0, 1), P
        )
        got = _extract_page_bytes(
            dst_slabs, ep, dst_offs, layer_streams, P, _pid(0, 0), P
        )
        assert got == want

        # Also test array_pread_new at > 2 GiB unaligned offset.
        arr_off = (3 << 30) + 192
        arr_bytes = bytes(range(256))
        os.pwrite(fd, arr_bytes, arr_off)
        got_arr = kq.array_pread_new(
            [16, 16], mx.uint8, fd, arr_off, _ref_crc32c(arr_bytes), True
        )
        assert np.array_equal(
            _bits(got_arr), np.frombuffer(arr_bytes, dtype=np.uint8).reshape(16, 16)
        )
    finally:
        os.close(fd)


def test_custom_align_bytes_and_empty_items(tmp_path):
    P = 16
    layer_streams = [[kq.KVStream(1, 8, 1, mx.float16)]]
    ep = [1]
    src_slabs, src_offs = _make_pool(layer_streams, ep, P, rng_seed=5)
    dst_slabs, dst_offs = _make_pool(layer_streams, ep, P, fill_byte=0)
    lh = b"A" * 16

    # Empty items returns empty result.
    empty_w = kq.kv_pool_pwrite_pages(
        src_slabs,
        ep,
        src_offs,
        layer_streams,
        P,
        [],
        page_hashes=[],
        layout_sig_hash=lh,
    )
    assert empty_w.bytes_transferred == 0
    assert empty_w.crc32c == []
    assert empty_w.failed_idx == []
    assert empty_w.failed_errno == []

    empty_r = kq.kv_pool_pread_pages(
        dst_slabs,
        ep,
        dst_offs,
        layer_streams,
        P,
        [],
        expected_page_hashes=[],
        layout_sig_hash=lh,
    )
    assert empty_r.bytes_transferred == 0

    # Exact-alignment boundary: payload_bytes + 64 == 16384 (zero padding bytes).
    exact_streams = [[kq.KVStream(1, 255, 1, mx.uint8)]]  # 64 * 255 = 16320 B
    ex_src, ex_offs = _make_pool(exact_streams, [1], 64, rng_seed=17)
    ex_dst, ex_dst_offs = _make_pool(exact_streams, [1], 64, fill_byte=0)
    ex_path = tmp_path / "exact_boundary.kvseg"
    ex_fd = _open_rw(ex_path)
    try:
        w_ex = kq.kv_pool_pwrite_pages(
            ex_src,
            [1],
            ex_offs,
            exact_streams,
            64,
            [kq.KVPageIOItem(ex_fd, _pid(0, 0), 64, 0)],
            page_hashes=[b"E" * 16],
            layout_sig_hash=lh,
        )
        assert w_ex.failed_idx == []
        assert w_ex.bytes_transferred == 16384
        assert ex_path.stat().st_size == 16384
        r_ex = kq.kv_pool_pread_pages(
            ex_dst,
            [1],
            ex_dst_offs,
            exact_streams,
            64,
            [kq.KVPageIOItem(ex_fd, _pid(0, 0), 64, 0, w_ex.crc32c[0])],
            expected_page_hashes=[b"E" * 16],
            layout_sig_hash=lh,
        )
        assert r_ex.failed_idx == []
        assert _extract_page_bytes(
            ex_dst, [1], ex_dst_offs, exact_streams, 64, _pid(0, 0), 64
        ) == _extract_page_bytes(
            ex_src, [1], ex_offs, exact_streams, 64, _pid(0, 0), 64
        )
    finally:
        os.close(ex_fd)

    # Includes align_bytes=8 MiB (> 4 MiB strip cap) to exercise multi-chunk
    # zero padding and padding drain while keeping 4 MiB / 16 KiB strip buffers.
    for align in (4096, 32768, 8 * 1024 * 1024):
        path = tmp_path / f"align_{align}.kvseg"
        fd = _open_rw(path)
        try:
            wres = kq.kv_pool_pwrite_pages(
                src_slabs,
                ep,
                src_offs,
                layer_streams,
                P,
                [kq.KVPageIOItem(fd, _pid(0, 0), P, align)],
                page_hashes=[b"B" * 16],
                layout_sig_hash=lh,
                align_bytes=align,
            )
            assert wres.failed_idx == []
            assert wres.bytes_transferred == align
            assert path.stat().st_size == 2 * align
            assert os.pread(fd, 64, 2 * align - 64) == b"\x00" * 64
            rres = kq.kv_pool_pread_pages(
                dst_slabs,
                ep,
                dst_offs,
                layer_streams,
                P,
                [kq.KVPageIOItem(fd, _pid(0, 0), P, align, wres.crc32c[0])],
                expected_page_hashes=[b"B" * 16],
                layout_sig_hash=lh,
                align_bytes=align,
            )
            assert rres.failed_idx == []
            assert rres.bytes_transferred == align
            assert _extract_page_bytes(
                dst_slabs, ep, dst_offs, layer_streams, P, _pid(0, 0), P
            ) == _extract_page_bytes(
                src_slabs, ep, src_offs, layer_streams, P, _pid(0, 0), P
            )
        finally:
            os.close(fd)

    # Also verify align_bytes=8 MiB (> 4 MiB strip cap) on kv_sidecar_pwrite.
    sc_align = 8 * 1024 * 1024
    sc_arr = mx.array(np.arange(16, dtype=np.uint8))
    mx.eval(sc_arr)
    sc_ch = b"M" * 16
    sc_hdr, sc_doff = _build_sidecar_header_meta(b"{}", [sc_arr], sc_ch)
    sc_desc = [kq.KVSidecarTensorDesc(1, 0, 2, 1, [16])]
    sc_path = tmp_path / "align_8m.kvside"
    sc_fd = _open_rw(sc_path)
    try:
        disk_bytes, _ = kq.kv_sidecar_pwrite(
            sc_fd, sc_hdr, [sc_arr], sc_desc, sc_ch, align_bytes=sc_align
        )
        assert disk_bytes == sc_align
        assert sc_path.stat().st_size == sc_align
        assert os.pread(sc_fd, 64, sc_align - 64) == b"\x00" * 64
        ent = os.pread(sc_fd, 96, sc_doff)
        (tcrc,) = struct.unpack_from("<I", ent, 12)
        (data_off,) = struct.unpack_from("<Q", ent, 80)
        got = kq.array_pread_new([16], mx.uint8, sc_fd, data_off, tcrc, True)
        assert np.array_equal(_bits(got), np.arange(16, dtype=np.uint8))
    finally:
        os.close(sc_fd)


# ---------------------------------------------------------------------------
# Corruption, truncation, verify_crc=False, and POSIX error reporting
# ---------------------------------------------------------------------------


def test_pread_corruption_truncation_and_errno_codes(tmp_path):
    P = 32
    layer_streams = [[kq.KVStream(2, 16, 1, mx.float16)]]
    ep = [12]
    src_slabs, src_offs = _make_pool(layer_streams, ep, P, rng_seed=31)
    dst_slabs, dst_offs = _make_pool(layer_streams, ep, P, fill_byte=0)
    payload_bytes = 2 * P * 16 * 2  # 2048 B
    stride = 16384
    lh = b"L" * 16
    n_slots = 10
    hashes = [bytes([i + 10] * 16) for i in range(n_slots)]

    def _patch_footer(fd_num: int, slot_idx: int, field_off: int, patch: bytes):
        ftr_off = slot_idx * stride + payload_bytes
        ftr = bytearray(os.pread(fd_num, 64, ftr_off))
        ftr[field_off : field_off + len(patch)] = patch
        ftr[60:64] = struct.pack("<I", _ref_crc32c(bytes(ftr[:60])))
        os.pwrite(fd_num, bytes(ftr), ftr_off)

    path = tmp_path / "corrupt.kvseg"
    fd = _open_rw(path)
    try:
        w_items = [
            kq.KVPageIOItem(fd, _pid(0, i), P, i * stride) for i in range(n_slots)
        ]
        wres = kq.kv_pool_pwrite_pages(
            src_slabs,
            ep,
            src_offs,
            layer_streams,
            P,
            w_items,
            page_hashes=hashes,
            layout_sig_hash=lh,
        )
        assert wres.failed_idx == []

        # Slot 0: intact control
        # Slot 1: 1-bit flip in payload -> -1
        b1 = os.pread(fd, 1, 1 * stride + 50)
        os.pwrite(fd, bytes([b1[0] ^ 0x80]), 1 * stride + 50)
        # Slot 2: 1-bit flip in footer body -> -1
        b2 = os.pread(fd, 1, 2 * stride + payload_bytes + 12)
        os.pwrite(fd, bytes([b2[0] ^ 0x04]), 2 * stride + payload_bytes + 12)
        # Slot 3: corrupt magic -> -2
        os.pwrite(fd, b"XXXX", 3 * stride + payload_bytes)
        # Slot 4: intact on disk, wrong expected_crc -> -1
        # Slot 5: intact on disk, wrong expected_page_hash -> -2
        # Slots 6-9: bad footer metadata with recomputed valid footer_crc32c -> -2
        _patch_footer(fd, 6, 4, struct.pack("<I", 1))  # non-zero f_flags
        _patch_footer(fd, 7, 48, struct.pack("<Q", 1))  # non-zero f_reserved
        _patch_footer(fd, 8, 40, struct.pack("<I", P - 1))  # wrong f_valid_rows
        _patch_footer(
            fd, 9, 44, struct.pack("<I", payload_bytes - 1)
        )  # wrong f_payload_bytes

        read_hashes = list(hashes)
        read_hashes[5] = b"Z" * 16
        expected_crcs = list(wres.crc32c)
        expected_crcs[4] ^= 1

        r_items = [
            kq.KVPageIOItem(fd, _pid(0, i), P, i * stride, expected_crcs[i])
            for i in range(n_slots)
        ]
        rres = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            r_items,
            expected_page_hashes=read_hashes,
            layout_sig_hash=lh,
            num_threads=4,
        )
        assert rres.failed_idx == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert rres.failed_errno == [-1, -1, -2, -1, -2, -2, -2, -2, -2]
        assert rres.bytes_transferred == stride  # only item 0 succeeded

        # Footer metadata fields (flags, reserved, valid_rows, payload_bytes)
        # are still verified when verify_crc=False.
        rres_meta_nocrc = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [
                kq.KVPageIOItem(fd, _pid(0, i), P, i * stride, expected_crcs[i])
                for i in (6, 7, 8, 9)
            ],
            expected_page_hashes=[hashes[i] for i in (6, 7, 8, 9)],
            layout_sig_hash=lh,
            verify_crc=False,
        )
        assert rres_meta_nocrc.failed_idx == [0, 1, 2, 3]
        assert rres_meta_nocrc.failed_errno == [-2, -2, -2, -2]

        # Wrong layout_sig_hash returns -2 on item 0.
        rres_lh = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 0), P, 0, wres.crc32c[0])],
            expected_page_hashes=[hashes[0]],
            layout_sig_hash=b"X" * 16,
        )
        assert rres_lh.failed_idx == [0]
        assert rres_lh.failed_errno == [-2]

        # verify_crc=False skips payload CRC and expected_crc checks on slots 1 & 4.
        rres_nocrc = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [
                kq.KVPageIOItem(fd, _pid(0, 1), P, 1 * stride, 0),
                kq.KVPageIOItem(fd, _pid(0, 4), P, 4 * stride, expected_crcs[4]),
            ],
            expected_page_hashes=[hashes[1], hashes[4]],
            layout_sig_hash=lh,
            verify_crc=False,
        )
        assert rres_nocrc.failed_idx == []
        assert rres_nocrc.bytes_transferred == 2 * stride

        # Truncate inside trailing alignment padding of slot 0 -> short read -2.
        os.ftruncate(fd, payload_bytes + 64 + 100)
        rres_trunc = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 0), P, 0, wres.crc32c[0])],
            expected_page_hashes=[hashes[0]],
            layout_sig_hash=lh,
        )
        assert rres_trunc.failed_idx == [0]
        assert rres_trunc.failed_errno == [-2]

        # Truncate inside payload -> short read -2.
        os.ftruncate(fd, payload_bytes // 2)
        rres_trunc2 = kq.kv_pool_pread_pages(
            dst_slabs,
            ep,
            dst_offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(fd, _pid(0, 0), P, 0, wres.crc32c[0])],
            expected_page_hashes=[hashes[0]],
            layout_sig_hash=lh,
        )
        assert rres_trunc2.failed_idx == [0]
        assert rres_trunc2.failed_errno == [-2]
    finally:
        os.close(fd)


def test_pwrite_and_pread_report_ebadf_on_wrong_mode_fd(tmp_path):
    P = 16
    layer_streams = [[kq.KVStream(1, 8, 1, mx.float16)]]
    ep = [1]
    slabs, offs = _make_pool(layer_streams, ep, P, rng_seed=1)
    lh = b"E" * 16
    ph = [b"F" * 16]

    path = tmp_path / "mode.bin"
    path.write_bytes(b"\x00" * 16384)

    rd_fd = os.open(path, os.O_RDONLY)
    try:
        wres = kq.kv_pool_pwrite_pages(
            slabs,
            ep,
            offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(rd_fd, _pid(0, 0), P, 0)],
            page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert wres.failed_idx == [0]
        assert wres.failed_errno == [errno.EBADF]
        assert wres.bytes_transferred == 0
    finally:
        os.close(rd_fd)

    wr_fd = os.open(path, os.O_WRONLY)
    try:
        rres = kq.kv_pool_pread_pages(
            slabs,
            ep,
            offs,
            layer_streams,
            P,
            [kq.KVPageIOItem(wr_fd, _pid(0, 0), P, 0)],
            expected_page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert rres.failed_idx == [0]
        assert rres.failed_errno == [errno.EBADF]
        assert rres.bytes_transferred == 0
    finally:
        os.close(wr_fd)


# ---------------------------------------------------------------------------
# Sidecar pwrite and array_pread_new tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nocache", [False, True])
def test_sidecar_pwrite_and_array_pread_new_roundtrip(tmp_path, nocache):
    """Covers 0-D, 0-size, 5-D kvarn, 8-D, >4 MiB multi-strip, and mixed dtypes."""
    rng = np.random.default_rng(77)
    arr_0d = mx.array(np.float32(3.25))
    arr_0size = mx.zeros((1, 4, 0, 128), dtype=mx.float16)
    arr_0size_t = mx.zeros((4, 0), dtype=mx.float16).T
    arr_0size_strided = mx.zeros((4, 8), dtype=mx.float16)[::2, ::2][:, :0]
    arr_5d = mx.array(
        rng.standard_normal((1, 2, 3, 6, 32)).astype(np.float16)
    )  # 5-D kvarn axes shape
    arr_8d = mx.array(
        rng.integers(0, 255, size=(1, 2, 1, 2, 1, 2, 3, 4), dtype=np.uint8)
    )
    arr_bf16 = mx.array(rng.standard_normal((3, 5)).astype(np.float32)).astype(
        mx.bfloat16
    )
    # Row-contiguous non-zero-offset slice to verify offset handling.
    arr_base = mx.array(rng.integers(0, 256, size=(6, 16), dtype=np.uint8))
    arr_slice = arr_base[2:5]
    # > 4 MiB tensor to exercise multi-strip sidecar write and bounce read.
    arr_big = mx.array(
        rng.integers(0, 256, size=(4 * 1024 * 1024 + 321,), dtype=np.uint8)
    )
    arrays = [
        arr_0d,
        arr_0size,
        arr_0size_t,
        arr_0size_strided,
        arr_5d,
        arr_8d,
        arr_bf16,
        arr_slice,
        arr_big,
    ]
    mx.eval(arr_base, *arrays)

    descs = [kq.KVSidecarTensorDesc(1, -1, 10, a.ndim, list(a.shape)) for a in arrays]
    meta = b'{"prefix_len": 517, "has_recurrent": true}'
    cache_hash = bytes(range(16, 32))
    hdr_meta, desc_off = _build_sidecar_header_meta(meta, arrays, cache_hash)

    path = tmp_path / f"snap_{int(nocache)}.kvside"
    fd = _open_rw(path, nocache=nocache)
    try:
        disk_bytes, payload_crc = kq.kv_sidecar_pwrite(
            fd, hdr_meta, arrays, descs, cache_hash
        )
        raw = path.read_bytes()
        assert len(raw) == disk_bytes
        assert disk_bytes % 16384 == 0
        total_payload = desc_off + len(arrays) * 96
        assert payload_crc == _ref_crc32c(raw[:total_payload])

        # Verify ST09 trailer fields.
        trl = raw[total_payload : total_payload + 64]
        t_magic, t_nt, t_doff, t_tpb, t_ch, t_rsvd, t_pcrc, t_tcrc = struct.unpack(
            "<4sIQQ16s16sII", trl
        )
        assert t_magic == b"ST09"
        assert t_nt == len(arrays)
        assert t_doff == desc_off
        assert t_tpb == total_payload
        assert t_ch == cache_hash
        assert t_rsvd == b"\x00" * 16
        assert t_pcrc == payload_crc
        assert t_tcrc == _ref_crc32c(trl[:60])
        assert raw[total_payload + 64 :] == b"\x00" * (disk_bytes - total_payload - 64)

        # Read every tensor back via array_pread_new using descriptor metadata.
        for idx, orig in enumerate(arrays):
            ent = raw[desc_off + idx * 96 : desc_off + (idx + 1) * 96]
            tag, li, dc, ndim, flags, tcrc = struct.unpack_from("<IiHBBI", ent, 0)
            shp = list(struct.unpack_from("<8q", ent, 16))
            data_off, nbytes = struct.unpack_from("<QQ", ent, 80)
            assert (tag, li, dc, ndim) == (1, -1, 10, orig.ndim)
            assert shp[:ndim] == list(orig.shape)
            assert shp[ndim:] == [0] * (8 - ndim)
            assert flags == (1 if orig.nbytes == 0 else 0)
            assert data_off % 64 == 0
            assert nbytes == orig.nbytes
            if orig.nbytes == 0:
                assert tcrc == 0

            restored = kq.array_pread_new(
                list(orig.shape), orig.dtype, fd, data_off, tcrc, True
            )
            assert restored.shape == orig.shape
            assert restored.dtype == orig.dtype
            assert np.array_equal(_bits(restored), _bits(orig))
            if orig.nbytes > 0:
                assert kq.buffer_id(restored) != kq.buffer_id(orig)
    finally:
        os.close(fd)


def test_sidecar_pwrite_zero_tensors(tmp_path):
    cache_hash = b"C" * 16
    hdr_meta, desc_off = _build_sidecar_header_meta(b'{"empty": true}', [], cache_hash)
    path = tmp_path / "empty_tensors.kvside"
    fd = _open_rw(path)
    try:
        disk_bytes, payload_crc = kq.kv_sidecar_pwrite(fd, hdr_meta, [], [], cache_hash)
        assert disk_bytes == 16384
        raw = path.read_bytes()
        assert len(raw) == 16384
        assert payload_crc == _ref_crc32c(raw[:desc_off])
        assert raw[desc_off : desc_off + 4] == b"ST09"
    finally:
        os.close(fd)


def test_array_pread_new_unpadded_small_file_and_zero_size(tmp_path):
    # Small unpadded file (< 16 KiB) with unaligned offset.
    rng = np.random.default_rng(19)
    data = rng.integers(0, 256, size=(200,), dtype=np.uint8).tobytes()
    prefix = b"\x11" * 73
    path = tmp_path / "small.bin"
    path.write_bytes(prefix + data)

    fd = os.open(path, os.O_RDONLY)
    try:
        got = kq.array_pread_new([10, 20], mx.uint8, fd, 73, _ref_crc32c(data), True)
        assert np.array_equal(
            _bits(got), np.frombuffer(data, dtype=np.uint8).reshape(10, 20)
        )
        # verify_crc=False ignores mismatched expected_crc.
        got2 = kq.array_pread_new([10, 20], mx.uint8, fd, 73, 0x12345678, False)
        assert np.array_equal(_bits(got2), _bits(got))
        # Short read past EOF raises ValueError.
        with pytest.raises(ValueError, match="short read"):
            kq.array_pread_new([10, 21], mx.uint8, fd, 73, 0, False)
    finally:
        os.close(fd)

    # Zero-size array succeeds without reading fd (even write-only 0-byte file).
    empty_path = tmp_path / "zero.bin"
    empty_path.write_bytes(b"")
    wfd = os.open(empty_path, os.O_WRONLY)
    try:
        z = kq.array_pread_new([2, 0, 4], mx.float16, wfd, 0, 0, True)
        assert z.shape == (2, 0, 4)
        assert z.dtype == mx.float16
        assert z.nbytes == 0
        with pytest.raises(ValueError, match="CRC32C"):
            kq.array_pread_new([2, 0, 4], mx.float16, wfd, 0, 1, True)
        with pytest.raises(RuntimeError, match="pread failed"):
            kq.array_pread_new([4], mx.uint8, wfd, 0, 0, False)
    finally:
        os.close(wfd)


# ---------------------------------------------------------------------------
# Host input guards (every guard tested in each way it can fail)
# ---------------------------------------------------------------------------


def test_kv_pool_io_host_guards(tmp_path):
    P = 16
    st = kq.KVStream(2, 8, 4, mx.float16)
    layer_streams = [[st]]
    ep = [2, 0, 2]
    slabs, offs = _make_pool(layer_streams, ep, P, rng_seed=3)
    lh = b"L" * 16
    ph = [b"P" * 16]

    path1 = tmp_path / "g1.kvseg"
    path2 = tmp_path / "g2.kvseg"
    fd1 = _open_rw(path1)
    fd2 = _open_rw(path2)
    try:
        good_item = kq.KVPageIOItem(fd1, _pid(0, 0), P, 0)

        for fn_name in ("kv_pool_pwrite_pages", "kv_pool_pread_pages"):
            fn = getattr(kq, fn_name)
            hash_kw = (
                "page_hashes"
                if fn_name == "kv_pool_pwrite_pages"
                else "expected_page_hashes"
            )

            def call(
                ls=slabs,
                e=ep,
                lo=offs,
                lst=layer_streams,
                ppr=P,
                items=None,
                hashes=ph,
                layout=lh,
                align=16384,
                threads=1,
                _fn=fn,
                _hash_kw=hash_kw,
            ):
                if items is None:
                    items = [good_item]
                return _fn(
                    ls,
                    e,
                    lo,
                    lst,
                    ppr,
                    items,
                    **{_hash_kw: hashes},
                    layout_sig_hash=layout,
                    align_bytes=align,
                    num_threads=threads,
                )

            # Structural dimensions
            with pytest.raises(ValueError, match="layer_slabs"):
                call(ls=[], lo=[], lst=[])
            with pytest.raises(ValueError, match="extent_pages"):
                call(ls=[[]], e=[], lo=[[]])
            with pytest.raises(ValueError, match="1 to 16"):
                call(ls=[[slabs[0][0]] * 17], e=[2] * 17, lo=[[0] * 17])
            with pytest.raises(ValueError, match="extent_pages"):
                call(e=[-1, 0, 2])
            with pytest.raises(ValueError, match="extent_pages"):
                call(e=[1048577, 0, 2])
            with pytest.raises(ValueError, match="layer_region_offsets"):
                call(lo=[])
            with pytest.raises(ValueError, match="layer_streams"):
                call(lst=[])
            with pytest.raises(ValueError, match="match extent_pages"):
                call(ls=[[slabs[0][0]]])
            with pytest.raises(ValueError, match="layer_streams"):
                call(lst=[[]], lo=[[]])
            with pytest.raises(ValueError, match="layer_region_offsets"):
                call(lo=[[0, 0]])

            # Stream validation (items=[] keeps item guards from masking stream checks)
            with pytest.raises(ValueError, match="pool_page_rows must be positive"):
                call(ppr=0, items=[], hashes=[])
            with pytest.raises(ValueError, match="positive"):
                call(lst=[[kq.KVStream(0, 8, 4, mx.float16)]], items=[], hashes=[])
            with pytest.raises(ValueError, match="positive"):
                call(lst=[[kq.KVStream(2, 0, 4, mx.float16)]], items=[], hashes=[])
            with pytest.raises(ValueError, match="positive"):
                call(lst=[[kq.KVStream(2, 8, 0, mx.float16)]], items=[], hashes=[])
            with pytest.raises(ValueError, match="pool_page_rows must be divisible"):
                call(
                    ppr=6,
                    lst=[[kq.KVStream(2, 8, 4, mx.float16)]],
                    items=[],
                    hashes=[],
                )
            with pytest.raises(ValueError, match="1, 2 or 4"):
                call(lst=[[kq.KVStream(2, 8, 4, mx.uint64)]], items=[], hashes=[])

            # Hole consistency
            with pytest.raises(ValueError, match="None"):
                call(ls=[[slabs[0][0], slabs[0][0], slabs[0][2]]], e=[2, 0, 2])
            with pytest.raises(ValueError, match="None"):
                call(ls=[[slabs[0][0], None, slabs[0][2]]], e=[2, 2, 2])
            with pytest.raises(ValueError, match="non-negative"):
                call(lo=[[0, -1, 0]])

            # Slab state, contiguity, alignment, bounds
            lazy_slab = slabs[0][0] + 0
            with pytest.raises(ValueError, match="evaluated"):
                call(ls=[[lazy_slab, None, slabs[0][2]]])
            strided_slab = slabs[0][0][::2]
            mx.eval(strided_slab)
            with pytest.raises(ValueError, match="row-contiguous"):
                call(ls=[[strided_slab, None, slabs[0][2]]])
            with pytest.raises(ValueError, match="region_offset must be non-negative"):
                call(lo=[[-2, 0, 0]])
            with pytest.raises(
                ValueError, match="region_offset must be aligned to stream itemsize"
            ):
                call(lo=[[1, 0, 0]])  # odd offset for float16
            unaligned_slab = slabs[0][0].view(mx.uint8)[1:]
            mx.eval(unaligned_slab)
            with pytest.raises(ValueError, match="slab byte offset"):
                call(ls=[[unaligned_slab, None, slabs[0][2]]])
            tiny_slab = mx.zeros((8,), dtype=mx.uint8)
            mx.eval(tiny_slab)
            with pytest.raises(ValueError, match="exceeds slab"):
                call(ls=[[tiny_slab, None, slabs[0][2]]])

            # Overflow in stream_region_bytes and roff + rbytes (int64)
            with pytest.raises(ValueError, match="overflows int64"):
                call(
                    ls=[[slabs[0][0]]],
                    e=[1048576],
                    lo=[[0]],
                    lst=[[kq.KVStream(1024, 1048576, 1, mx.float32)]],
                    ppr=1048576,
                    items=[],
                    hashes=[],
                )
            with pytest.raises(ValueError, match="overflows int64"):
                call(
                    ls=[[slabs[0][0]]],
                    e=[2],
                    lo=[[(1 << 63) - 2]],
                    lst=[[st]],
                    items=[],
                    hashes=[],
                )

            # Overlapping stream regions within one slab
            ov_stream_slab = mx.zeros((512,), dtype=mx.uint8)
            mx.eval(ov_stream_slab)
            with pytest.raises(ValueError, match="overlapping stream regions"):
                call(
                    ls=[[ov_stream_slab]],
                    e=[2],
                    lo=[[0, 16]],
                    lst=[[st, st]],
                    items=[],
                    hashes=[],
                )

            # Hashes, align_bytes, num_threads
            with pytest.raises(ValueError, match="16 bytes"):
                call(layout=b"short")
            with pytest.raises(ValueError, match="16 bytes"):
                call(layout=b"x" * 17)
            with pytest.raises(ValueError, match="match items"):
                call(hashes=[])
            with pytest.raises(ValueError, match="16 bytes"):
                call(hashes=[b"short"])
            with pytest.raises(ValueError, match="16 bytes"):
                call(hashes=[b"x" * 17])
            with pytest.raises(ValueError, match="align_bytes"):
                call(align=2048)
            with pytest.raises(ValueError, match="align_bytes"):
                call(align=12288)
            with pytest.raises(ValueError, match="align_bytes"):
                call(align=128 * 1024 * 1024)
            with pytest.raises(ValueError, match="num_threads must be positive"):
                call(threads=0)
            with pytest.raises(ValueError, match="num_threads must be positive"):
                call(threads=-1)

            # Per-item guards
            with pytest.raises(ValueError, match="fd must be non-negative"):
                call(items=[kq.KVPageIOItem()])
            with pytest.raises(ValueError, match="fd must be non-negative"):
                call(items=[kq.KVPageIOItem(-1, _pid(0, 0), P, 0)])
            with pytest.raises(ValueError, match=r"in \[1, pool_page_rows\]"):
                call(items=[kq.KVPageIOItem(fd1, _pid(0, 0), 0, 0)])
            with pytest.raises(ValueError, match=r"in \[1, pool_page_rows\]"):
                call(items=[kq.KVPageIOItem(fd1, _pid(0, 0), P + 4, 0)])
            with pytest.raises(ValueError, match="tokens_per_row"):
                call(items=[kq.KVPageIOItem(fd1, _pid(0, 0), 6, 0)])
            with pytest.raises(ValueError, match="page_id"):
                call(items=[kq.KVPageIOItem(fd1, -1, P, 0)])
            with pytest.raises(ValueError, match="page_id"):
                call(items=[kq.KVPageIOItem(fd1, 1 << 32, P, 0)])
            with pytest.raises(ValueError, match="out of bounds"):
                call(items=[kq.KVPageIOItem(fd1, _pid(3, 0), P, 0)])
            with pytest.raises(ValueError, match="None extent hole"):
                call(items=[kq.KVPageIOItem(fd1, _pid(1, 0), P, 0)])
            with pytest.raises(ValueError, match="exceeds extent_pages"):
                call(items=[kq.KVPageIOItem(fd1, _pid(0, 2), P, 0)])
            with pytest.raises(ValueError, match="file_offset must be non-negative"):
                call(items=[kq.KVPageIOItem(fd1, _pid(0, 0), P, -16384)])
            with pytest.raises(
                ValueError, match="file_offset must be a multiple of align_bytes"
            ):
                call(items=[kq.KVPageIOItem(fd1, _pid(0, 0), P, 4096)])
            huge_off = ((1 << 63) - 16384) & ~16383
            with pytest.raises(ValueError, match="overflows"):
                call(items=[kq.KVPageIOItem(fd1, _pid(0, 0), P, huge_off)])

        # payload_bytes > UINT32_MAX guard (260 layers sharing one 16 MiB slab).
        slab_16m = mx.zeros((16 * 1024 * 1024,), dtype=mx.uint8)
        mx.eval(slab_16m)
        st_16m = kq.KVStream(1, 16 * 1024 * 1024, 1, mx.uint8)
        with pytest.raises(ValueError, match="uint32 footer limit"):
            kq.kv_pool_pwrite_pages(
                [[slab_16m]] * 260,
                [1],
                [[0]] * 260,
                [[st_16m]] * 260,
                1,
                [kq.KVPageIOItem(fd1, _pid(0, 0), 1, 0)],
                page_hashes=ph,
                layout_sig_hash=lh,
            )

        # pwrite-specific: overlapping output ranges on same fd rejected
        # (both exact duplicate offset and partial overlap of a >16 KiB record).
        with pytest.raises(ValueError, match="overlapping"):
            kq.kv_pool_pwrite_pages(
                slabs,
                ep,
                offs,
                layer_streams,
                P,
                [
                    kq.KVPageIOItem(fd1, _pid(0, 0), P, 0),
                    kq.KVPageIOItem(fd1, _pid(0, 1), P, 0),
                ],
                page_hashes=[b"A" * 16, b"B" * 16],
                layout_sig_hash=lh,
            )

        big_streams = [[kq.KVStream(1, 20000, 1, mx.uint8)]]  # 20000 B -> 32768 B
        big_slabs, big_offs = _make_pool(big_streams, [2], 1, rng_seed=12)
        with pytest.raises(ValueError, match="overlapping"):
            kq.kv_pool_pwrite_pages(
                big_slabs,
                [2],
                big_offs,
                big_streams,
                1,
                [
                    kq.KVPageIOItem(fd1, _pid(0, 0), 1, 0),
                    kq.KVPageIOItem(fd1, _pid(0, 1), 1, 16384),
                ],
                page_hashes=[b"A" * 16, b"B" * 16],
                layout_sig_hash=lh,
            )

        # Same offset on two different fds is allowed on pwrite.
        w_two = kq.kv_pool_pwrite_pages(
            slabs,
            ep,
            offs,
            layer_streams,
            P,
            [
                kq.KVPageIOItem(fd1, _pid(0, 0), P, 0),
                kq.KVPageIOItem(fd2, _pid(0, 0), P, 0),
            ],
            page_hashes=[b"A" * 16, b"A" * 16],
            layout_sig_hash=lh,
        )
        assert w_two.failed_idx == []

        # pread-specific: overlapping destination slab memory across layers
        # or extents is rejected, while disjoint slices of one buffer succeed.
        with pytest.raises(ValueError, match="overlapping destination slab"):
            kq.kv_pool_pread_pages(
                [slabs[0], slabs[0]],
                ep,
                [offs[0], offs[0]],
                [layer_streams[0], layer_streams[0]],
                P,
                [],
                expected_page_hashes=[],
                layout_sig_hash=lh,
            )

        slice_bytes = int(slabs[0][0].nbytes)
        parent = mx.zeros((slice_bytes * 2 + 128,), dtype=mx.uint8)
        mx.eval(parent)
        ov_a = parent[: slice_bytes + 64]
        ov_b = parent[slice_bytes : slice_bytes * 2]
        disj_a = parent[:slice_bytes]
        disj_b = parent[slice_bytes : slice_bytes * 2]
        mx.eval(ov_a, ov_b, disj_a, disj_b)
        with pytest.raises(ValueError, match="overlapping destination slab"):
            kq.kv_pool_pread_pages(
                [[ov_a, ov_b]],
                [2, 2],
                [[0, 0]],
                layer_streams,
                P,
                [],
                expected_page_hashes=[],
                layout_sig_hash=lh,
            )
        ok_disj = kq.kv_pool_pread_pages(
            [[disj_a, disj_b]],
            [2, 2],
            [[0, 0]],
            layer_streams,
            P,
            [],
            expected_page_hashes=[],
            layout_sig_hash=lh,
        )
        assert ok_disj.bytes_transferred == 0

        # pread-specific: duplicate destination page_id rejected.
        with pytest.raises(ValueError, match="duplicate destination"):
            kq.kv_pool_pread_pages(
                slabs,
                ep,
                offs,
                layer_streams,
                P,
                [
                    kq.KVPageIOItem(fd1, _pid(0, 0), P, 0, w_two.crc32c[0]),
                    kq.KVPageIOItem(fd2, _pid(0, 0), P, 0, w_two.crc32c[1]),
                ],
                expected_page_hashes=[b"A" * 16, b"A" * 16],
                layout_sig_hash=lh,
            )

        # Reading the same (fd, file_offset) into two distinct destination pages works.
        r_dup_src = kq.kv_pool_pread_pages(
            slabs,
            ep,
            offs,
            layer_streams,
            P,
            [
                kq.KVPageIOItem(fd1, _pid(0, 1), P, 0, w_two.crc32c[0]),
                kq.KVPageIOItem(fd1, _pid(2, 0), P, 0, w_two.crc32c[0]),
            ],
            expected_page_hashes=[b"A" * 16, b"A" * 16],
            layout_sig_hash=lh,
        )
        assert r_dup_src.failed_idx == []
    finally:
        os.close(fd1)
        os.close(fd2)


def test_kv_sidecar_pwrite_and_array_pread_new_host_guards(tmp_path):
    arr = mx.ones((2, 4), dtype=mx.float16)
    mx.eval(arr)
    desc = kq.KVSidecarTensorDesc(1, 0, 1, 2, [2, 4])
    ch = b"K" * 16
    hdr_meta, _ = _build_sidecar_header_meta(b"{}", [arr], ch)

    path = tmp_path / "sc_guards.kvside"
    fd = _open_rw(path)
    try:
        with pytest.raises(ValueError, match="fd"):
            kq.kv_sidecar_pwrite(-1, hdr_meta, [arr], [desc], ch)
        with pytest.raises(ValueError, match="align_bytes"):
            kq.kv_sidecar_pwrite(fd, hdr_meta, [arr], [desc], ch, align_bytes=1024)
        with pytest.raises(ValueError, match="16 bytes"):
            kq.kv_sidecar_pwrite(fd, hdr_meta, [arr], [desc], b"short")
        with pytest.raises(ValueError, match="16 bytes"):
            kq.kv_sidecar_pwrite(fd, hdr_meta, [arr], [desc], b"x" * 17)
        with pytest.raises(ValueError, match="at least 64"):
            kq.kv_sidecar_pwrite(fd, b"", [], [], ch)
        with pytest.raises(ValueError, match="multiple of 64"):
            kq.kv_sidecar_pwrite(fd, hdr_meta[:32], [arr], [desc], ch)
        with pytest.raises(ValueError, match="multiple of 64"):
            kq.kv_sidecar_pwrite(fd, hdr_meta + b"\x00", [arr], [desc], ch)

        bad_magic, _ = _build_sidecar_header_meta(b"{}", [arr], ch, magic=b"XXXX")
        with pytest.raises(ValueError, match="SD09"):
            kq.kv_sidecar_pwrite(fd, bad_magic, [arr], [desc], ch)

        bad_meta, _ = _build_sidecar_header_meta(
            b"{}", [arr], ch, meta_bytes_override=128
        )
        with pytest.raises(ValueError, match="meta_bytes"):
            kq.kv_sidecar_pwrite(fd, bad_meta, [arr], [desc], ch)

        bad_nt, _ = _build_sidecar_header_meta(b"{}", [arr], ch, n_tensors_override=2)
        with pytest.raises(ValueError, match="n_tensors"):
            kq.kv_sidecar_pwrite(fd, bad_nt, [arr], [desc], ch)

        bad_ver, _ = _build_sidecar_header_meta(b"{}", [arr], ch, format_version=2)
        with pytest.raises(ValueError, match="format_version"):
            kq.kv_sidecar_pwrite(fd, bad_ver, [arr], [desc], ch)

        bad_ch, _ = _build_sidecar_header_meta(b"{}", [arr], b"Z" * 16)
        with pytest.raises(ValueError, match="cache_hash"):
            kq.kv_sidecar_pwrite(fd, bad_ch, [arr], [desc], ch)

        bad_doff, _ = _build_sidecar_header_meta(
            b"{}", [arr], ch, desc_table_offset_override=64
        )
        with pytest.raises(ValueError, match="desc_table_offset"):
            kq.kv_sidecar_pwrite(fd, bad_doff, [arr], [desc], ch)

        bad_hcrc = bytearray(hdr_meta)
        bad_hcrc[60] ^= 0x01
        with pytest.raises(ValueError, match="header_crc32c"):
            kq.kv_sidecar_pwrite(fd, bytes(bad_hcrc), [arr], [desc], ch)

        with pytest.raises(ValueError, match="tensor_descs length"):
            kq.kv_sidecar_pwrite(fd, hdr_meta, [arr], [], ch)

        arr_9d = mx.zeros((1,) * 9, dtype=mx.uint8)
        mx.eval(arr_9d)
        hdr_9d, _ = _build_sidecar_header_meta(b"{}", [arr_9d], ch)
        with pytest.raises(ValueError, match=r"in \[0, 8\]"):
            kq.kv_sidecar_pwrite(
                fd,
                hdr_9d,
                [arr_9d],
                [kq.KVSidecarTensorDesc(1, 0, 2, 9, [1] * 9)],
                ch,
            )
        with pytest.raises(ValueError, match=r"in \[0, 8\]"):
            kq.kv_sidecar_pwrite(
                fd,
                hdr_meta,
                [arr],
                [kq.KVSidecarTensorDesc(1, 0, 1, -1, [])],
                ch,
            )
        with pytest.raises(ValueError, match="shape length"):
            kq.kv_sidecar_pwrite(
                fd,
                hdr_meta,
                [arr],
                [kq.KVSidecarTensorDesc(1, 0, 1, 2, [2])],
                ch,
            )
        with pytest.raises(ValueError, match="ndim"):
            kq.kv_sidecar_pwrite(
                fd,
                hdr_meta,
                [arr],
                [kq.KVSidecarTensorDesc(1, 0, 1, 1, [8])],
                ch,
            )
        with pytest.raises(ValueError, match="shape"):
            kq.kv_sidecar_pwrite(
                fd,
                hdr_meta,
                [arr],
                [kq.KVSidecarTensorDesc(1, 0, 1, 2, [2, 5])],
                ch,
            )

        lazy_arr = arr + 1
        with pytest.raises(ValueError, match="evaluated"):
            kq.kv_sidecar_pwrite(fd, hdr_meta, [lazy_arr], [desc], ch)

        noncontig = mx.ones((4, 8), dtype=mx.float16)[::2, ::2]
        mx.eval(noncontig)
        with pytest.raises(ValueError, match="row-contiguous"):
            kq.kv_sidecar_pwrite(fd, hdr_meta, [noncontig], [desc], ch)

        # array_pread_new guards
        with pytest.raises(ValueError, match="fd must be non-negative"):
            kq.array_pread_new([4], mx.uint8, -1, 0)
        with pytest.raises(ValueError, match="file_offset must be non-negative"):
            kq.array_pread_new([4], mx.uint8, fd, -1)
        with pytest.raises(ValueError, match="file_offset must be non-negative"):
            kq.array_pread_new([0], mx.uint8, fd, -1)
        with pytest.raises(ValueError, match="non-negative"):
            kq.array_pread_new([-1, 4], mx.uint8, fd, 0)
        with pytest.raises(ValueError, match="int32"):
            kq.array_pread_new([1 << 31], mx.uint8, fd, 0)
        with pytest.raises(ValueError, match="stride overflows int64"):
            kq.array_pread_new([1 << 30, 1 << 30, 1 << 30], mx.uint8, fd, 0)
        with pytest.raises(ValueError, match="stride overflows int64"):
            kq.array_pread_new([0, 1 << 30, 1 << 30, 1 << 30], mx.uint8, fd, 0)
        with pytest.raises(ValueError, match="byte size overflows size_t"):
            kq.array_pread_new([1 << 30, 1 << 30, 4], mx.float32, fd, 0)
        with pytest.raises(ValueError, match="byte size overflows int64"):
            kq.array_pread_new([1 << 30, 1 << 30, 4], mx.float16, fd, 0)
        with pytest.raises(ValueError, match=r"file_offset \+ nbytes overflows"):
            kq.array_pread_new([16], mx.uint8, fd, (1 << 63) - 16)
        with pytest.raises(ValueError, match=r"file_offset \+ nbytes overflows"):
            kq.array_pread_new([16], mx.uint8, fd, (1 << 63) - 32)
    finally:
        os.close(fd)

    # Read-only fd on kv_sidecar_pwrite raises RuntimeError.
    rd_fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(RuntimeError, match="pwrite failed"):
            kq.kv_sidecar_pwrite(rd_fd, hdr_meta, [arr], [desc], ch)
    finally:
        os.close(rd_fd)


# ---------------------------------------------------------------------------
# Metal shared-event handoff and cache-limit=0 GPU parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="shared event + GPU SDPA handoff requires Metal",
)
def test_gpu_event_signal_disk_roundtrip_cache_limit_zero(tmp_path):
    """Multi-stream, multi-iteration GPU write -> event_signal ->
    shared_event_wait -> pwrite -> pread -> sdpa_decode_gqa_pool bit-exactness
    under mx.set_cache_limit(0)."""
    old_limit = None
    evt_a = None
    evt_b = None
    fd = None
    try:
        old_limit = mx.set_cache_limit(0)
        evt_a = kq.shared_event_create()
        evt_b = kq.shared_event_create()
        s_a = mx.default_stream(mx.gpu)
        s_b = mx.new_stream(mx.gpu)

        P = 32
        H_q, H_k, D = 4, 2, 64
        streams = [
            kq.KVStream(H_k, D, 1, mx.float16),
            kq.KVStream(H_k, D, 1, mx.float16),
        ]
        layer_streams = [streams, streams]
        ep = [2, 2]
        src_slabs, src_offs = _make_pool(layer_streams, ep, P, fill_byte=0)
        dst_slabs, dst_offs = _make_pool(layer_streams, ep, P, fill_byte=0)

        rng = np.random.default_rng(2026)
        table = mx.array([[_pid(0, 1), _pid(1, 0)]], dtype=mx.int32)
        dst_table = mx.array([[_pid(1, 1), _pid(0, 0)]], dtype=mx.int32)
        params = mx.array([0, 2 * P], dtype=mx.int32)
        mx.eval(table, dst_table, params)

        path = tmp_path / "gpu_roundtrip.kvseg"
        fd = _open_rw(path, nocache=True)
        layout_hash = b"G" * 16
        payload_bytes = 2 * 2 * H_k * P * D * 2
        stride = _align_up(payload_bytes + 64, 16384)
        scale = float(D**-0.5)

        for it in range(1, 4):
            k0 = mx.array(rng.standard_normal((1, H_k, 2 * P, D)).astype(np.float16))
            v0 = mx.array(rng.standard_normal((1, H_k, 2 * P, D)).astype(np.float16))
            k1 = mx.array(rng.standard_normal((1, H_k, 2 * P, D)).astype(np.float16))
            v1 = mx.array(rng.standard_normal((1, H_k, 2 * P, D)).astype(np.float16))
            q_data = mx.array(rng.standard_normal((1, H_q, 1, D)).astype(np.float16))
            mx.eval(k0, v0, k1, v1, q_data)

            src_pool0 = kq.KVPoolRef(
                src_slabs[0], ep, src_offs[0], table, P, streams, params, 0, 1
            )
            src_pool1 = kq.KVPoolRef(
                src_slabs[1], ep, src_offs[1], table, P, streams, params, 0, 1
            )
            upd0 = kq.kv_pool_scatter(src_pool0, [k0, v0], 0, stream=s_a)
            upd1 = kq.kv_pool_scatter(src_pool1, [k1, v1], 0, stream=s_b)
            anc0 = mx.depends([mx.zeros((1,), dtype=mx.uint8, stream=s_a)], upd0)[0]
            anc1 = mx.depends([mx.zeros((1,), dtype=mx.uint8, stream=s_b)], upd1)[0]
            sig0 = kq.event_signal(anc0, evt_a, it, stream=s_a)
            sig1 = kq.event_signal(anc1, evt_b, it, stream=s_b)
            mx.async_eval(sig0, sig1)

            page_hashes = [bytes([it, 1] * 8), bytes([it, 2] * 8)]
            base_off = (it - 1) * 2 * stride
            w_holder: dict[str, object] = {}
            err_holder: list[BaseException] = []

            def writer_thread(
                _it=it,
                _base_off=base_off,
                _hashes=page_hashes,
                _fd=fd,
                _w_holder=w_holder,
                _err_holder=err_holder,
            ):
                try:
                    assert kq.shared_event_wait(evt_a, _it, 5000)
                    assert kq.shared_event_wait(evt_b, _it, 5000)
                    _w_holder["res"] = kq.kv_pool_pwrite_pages(
                        src_slabs,
                        ep,
                        src_offs,
                        layer_streams,
                        P,
                        [
                            kq.KVPageIOItem(_fd, _pid(0, 1), P, _base_off),
                            kq.KVPageIOItem(_fd, _pid(1, 0), P, _base_off + stride),
                        ],
                        page_hashes=_hashes,
                        layout_sig_hash=layout_hash,
                        num_threads=2,
                    )
                except BaseException as exc:
                    _err_holder.append(exc)

            t = threading.Thread(target=writer_thread)
            t.start()
            t.join()
            if err_holder:
                raise err_holder[0]
            mx.eval(sig0, sig1)

            wres = w_holder["res"]
            assert isinstance(wres, kq.KVPageIOResult)
            assert wres.failed_idx == []

            rres = kq.kv_pool_pread_pages(
                dst_slabs,
                ep,
                dst_offs,
                layer_streams,
                P,
                [
                    kq.KVPageIOItem(fd, _pid(1, 1), P, base_off, wres.crc32c[0]),
                    kq.KVPageIOItem(
                        fd, _pid(0, 0), P, base_off + stride, wres.crc32c[1]
                    ),
                ],
                expected_page_hashes=page_hashes,
                layout_sig_hash=layout_hash,
                num_threads=2,
            )
            assert rres.failed_idx == []

            for li in range(2):
                src_ref = kq.KVPoolRef(
                    src_slabs[li], ep, src_offs[li], table, P, streams, params, 0, 1
                )
                dst_ref = kq.KVPoolRef(
                    dst_slabs[li], ep, dst_offs[li], dst_table, P, streams, params, 0, 1
                )
                out_src = kq.sdpa_decode_gqa_pool(
                    q_data, src_ref, scale, max_kv_len=2 * P
                )
                out_dst = kq.sdpa_decode_gqa_pool(
                    q_data, dst_ref, scale, max_kv_len=2 * P
                )
                mx.eval(out_src, out_dst)
                assert np.array_equal(_bits(out_src), _bits(out_dst))
    finally:
        if fd is not None:
            os.close(fd)
        if evt_a is not None:
            kq.shared_event_destroy(evt_a)
        if evt_b is not None:
            kq.shared_event_destroy(evt_b)
        if old_limit is not None:
            mx.set_cache_limit(old_limit)


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="shared event + async_eval status checks require Metal",
)
def test_gpu_async_eval_available_promotion_and_inflight_rejection(tmp_path):
    """Completed async_eval arrays promote safely under the GIL before off-GIL
    C++ runs, while still-in-flight Status::evaluated arrays are rejected."""
    evt_gate = None
    evt_done = None
    sc_fd = None
    pg_fd = None
    gated_arr = None
    gated_slab = None
    try:
        evt_gate = kq.shared_event_create()
        evt_done = kq.shared_event_create()
        ch = b"A" * 16
        lh = b"L" * 16
        ph = [b"P" * 16]
        sc_path = tmp_path / "async.kvside"
        pg_path = tmp_path / "async.kvseg"
        sc_fd = _open_rw(sc_path)
        pg_fd = _open_rw(pg_path)

        # 1. Still-in-flight Status::evaluated arrays (gated behind unsignaled
        #    event_wait) must be rejected by kv_sidecar_pwrite,
        #    kv_pool_pwrite_pages, and kv_pool_pread_pages.
        base_arr = mx.ones((2, 4), dtype=mx.float16)
        base_slab = mx.zeros((1024,), dtype=mx.uint64)
        mx.eval(base_arr, base_slab)

        gated_arr = kq.event_wait(base_arr, evt_gate, 1)
        gated_slab = kq.event_wait(base_slab, evt_gate, 1)
        mx.async_eval(gated_arr, gated_slab)

        desc = kq.KVSidecarTensorDesc(1, 0, 1, 2, [2, 4])
        hdr_meta, _ = _build_sidecar_header_meta(b"{}", [base_arr], ch)
        with pytest.raises(ValueError, match="evaluated"):
            kq.kv_sidecar_pwrite(sc_fd, hdr_meta, [gated_arr], [desc], ch)

        st = kq.KVStream(1, 8, 1, mx.float16)
        with pytest.raises(ValueError, match="evaluated"):
            kq.kv_pool_pwrite_pages(
                [[gated_slab]],
                [1],
                [[0]],
                [[st]],
                16,
                [kq.KVPageIOItem(pg_fd, _pid(0, 0), 16, 0)],
                page_hashes=ph,
                layout_sig_hash=lh,
            )
        with pytest.raises(ValueError, match="evaluated"):
            kq.kv_pool_pread_pages(
                [[gated_slab]],
                [1],
                [[0]],
                [[st]],
                16,
                [kq.KVPageIOItem(pg_fd, _pid(0, 0), 16, 0)],
                expected_page_hashes=ph,
                layout_sig_hash=lh,
            )

        # Unblock gated work before testing completed async_eval promotion.
        kq.shared_event_set(evt_gate, 1)
        mx.eval(gated_arr, gated_slab)

        # 2. Completed async_eval arrays (not mx.eval'd) promote under the GIL
        #    for kv_sidecar_pwrite, kv_pool_pwrite_pages, and kv_pool_pread_pages.
        computed = mx.arange(16, dtype=mx.float32).reshape(4, 4) * 3.0
        sig1 = kq.event_signal(computed, evt_done, 1)
        mx.async_eval(computed, sig1)
        assert kq.shared_event_wait(evt_done, 1, 5000)
        mx.synchronize()

        c_desc = kq.KVSidecarTensorDesc(2, 0, 5, 2, [4, 4])
        c_hdr, c_doff = _build_sidecar_header_meta(b"{}", [computed], ch)
        disk_bytes, _ = kq.kv_sidecar_pwrite(sc_fd, c_hdr, [computed], [c_desc], ch)
        assert disk_bytes == 16384
        raw = sc_path.read_bytes()
        (tcrc,) = struct.unpack_from("<I", raw, c_doff + 12)
        (data_off,) = struct.unpack_from("<Q", raw, c_doff + 80)
        got = kq.array_pread_new([4, 4], mx.float32, sc_fd, data_off, tcrc, True)
        want = np.arange(16, dtype=np.float32).reshape(4, 4) * 3.0
        assert np.array_equal(_bits(got), want)

        async_src_slab = mx.arange(128, dtype=mx.uint64) + 7
        sig2 = kq.event_signal(async_src_slab, evt_done, 2)
        mx.async_eval(async_src_slab, sig2)
        assert kq.shared_event_wait(evt_done, 2, 5000)
        mx.synchronize()

        wres = kq.kv_pool_pwrite_pages(
            [[async_src_slab]],
            [1],
            [[0]],
            [[st]],
            16,
            [kq.KVPageIOItem(pg_fd, _pid(0, 0), 16, 0)],
            page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert wres.failed_idx == []

        async_dst_slab = mx.zeros((128,), dtype=mx.uint64) + 0
        sig3 = kq.event_signal(async_dst_slab, evt_done, 3)
        mx.async_eval(async_dst_slab, sig3)
        assert kq.shared_event_wait(evt_done, 3, 5000)
        mx.synchronize()

        rres = kq.kv_pool_pread_pages(
            [[async_dst_slab]],
            [1],
            [[0]],
            [[st]],
            16,
            [kq.KVPageIOItem(pg_fd, _pid(0, 0), 16, 0, wres.crc32c[0])],
            expected_page_hashes=ph,
            layout_sig_hash=lh,
        )
        assert rres.failed_idx == []
        # 16 rows * 8 width * 2 bytes = 256 bytes = 32 uint64 elements.
        assert np.array_equal(_bits(async_dst_slab)[:32], _bits(async_src_slab)[:32])
    finally:
        if evt_gate is not None:
            kq.shared_event_set(evt_gate, 1)
        if gated_arr is not None and gated_slab is not None:
            mx.eval(gated_arr, gated_slab)
        if sc_fd is not None:
            os.close(sc_fd)
        if pg_fd is not None:
            os.close(pg_fd)
        if evt_gate is not None:
            kq.shared_event_destroy(evt_gate)
        if evt_done is not None:
            kq.shared_event_destroy(evt_done)
