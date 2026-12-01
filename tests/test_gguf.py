#!/usr/bin/env python3
"""Smoke test for kq.load_gguf - the only coverage of kquant_gguf.cpp (gguflib
mmap + KV-metadata decode + tensor packing + shape reversal).

Mint a tiny GGUF with gguf-py (which can ENCODE the flat codecs q8_0/q4_0/q4_1
and F32 - all we need to exercise the loader's quantized and native-dtype paths),
load it through the C++ loader, and verify tensors, codecs, shapes and metadata
round-trip.

Runs under pytest; skipped automatically when the extension is unavailable.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

kq = pytest.importorskip("mlx_kquant")
import mlx.core as mx  # noqa: E402
from gguf import GGMLQuantizationType as GT  # noqa: E402
from gguf import GGUFWriter, quants  # noqa: E402


def _mint(path) -> tuple:
    """Write plain.f32 + three flat-codec tensors + scalar metadata; return refs."""
    rng = np.random.default_rng(0)
    w = GGUFWriter(str(path), "smoke")
    w.add_uint32("smoke.answer", 42)
    w.add_string("smoke.name", "hello")
    f32 = np.arange(64, dtype=np.float32).reshape(4, 16) * 0.01
    w.add_tensor("plain.f32", f32, raw_dtype=GT.F32)
    src = {}
    for name, gt in (
        ("layer.q8", GT.Q8_0),
        ("layer.q4", GT.Q4_0),
        ("layer.q41", GT.Q4_1),
    ):
        s = rng.standard_normal((8, 64)).astype(np.float32) * 0.1
        w.add_tensor(name, quants.quantize(s, gt), raw_dtype=gt)
        src[name] = (gt, s)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return f32, src


def test_load_gguf(tmp_path):
    f32, src = _mint(tmp_path / "smoke.gguf")
    arrays, codecs, metadata, shapes = kq.load_gguf(str(tmp_path / "smoke.gguf"))

    # metadata round-trips (uint, string) + the writer's architecture key.
    assert metadata["smoke.answer"] == 42
    assert metadata["smoke.name"] == "hello"
    assert metadata["general.architecture"] == "smoke"

    # F32 tensor: native passthrough, bit-exact, MLX axis order; the shapes dict
    # reports GGUF-native innermost-first order (reversed), per the loader's API.
    assert np.array_equal(np.array(arrays["plain.f32"]).astype(np.float32), f32)
    assert list(shapes["plain.f32"]) == [16, 4]

    # Quantized tensors: correct codec name, a [1] scales placeholder, wire bytes
    # that dequantize (gguf reference) back to the encoder input within tol, and
    # the reversed logical shape.
    for name, (gt, s) in src.items():
        assert codecs[name] == gt.name.lower()
        assert tuple(np.array(arrays[f"{name}.scales"]).shape) == (1,)
        wire = np.array(arrays[name]).astype(np.uint8)
        back = quants.dequantize(np.ascontiguousarray(wire), gt).astype(np.float32)
        rel = float(np.linalg.norm(back - s) / (np.linalg.norm(s) + 1e-6))
        assert rel < 0.2, f"{name} dequant rel={rel:.3e}"
        assert list(shapes[name]) == [64, 8]


@pytest.mark.parametrize("name", ["STQ1_0", "PQ2_0", "PTQ1_0", "Q2_0"])
def test_load_gguf_codecs_newer_than_gguf_py(tmp_path, name):
    """A tensor of a ggml type gguf-py has no member for loads with its
    codec name, its wire bytes and its logical shape, as a zero-copy view
    and as a copy. The parser sizes the tensor from its own type table, so a
    type missing there fails the load."""
    from kqref import SENTINELS, synth_wire

    ((sent, (wpb, bpb, _, _)),) = [
        (s, v) for s, v in SENTINELS.items() if s.name == name
    ]
    codec = name.lower()
    rows, k = 6, 4 * 256
    wire = synth_wire(np.random.default_rng(1), codec, bpb, rows * k // wpb)
    wire = wire.reshape(rows, k // wpb * bpb)
    path = str(tmp_path / f"{codec}.gguf")
    w = GGUFWriter(path, "smoke")
    w.add_tensor("pad.f32", np.zeros((3,), dtype=np.float32), raw_dtype=GT.F32)
    w.add_tensor("layer.w", wire, raw_dtype=sent)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    for zero_copy in (True, False):
        arrays, codecs, _, shapes = kq.load_gguf(path, zero_copy=zero_copy)
        assert codecs["layer.w"] == codec
        assert list(shapes["layer.w"]) == [k, rows]
        got = arrays["layer.w"]
        assert got.dtype == mx.uint8
        assert np.array_equal(np.array(got), wire)
        aliases = kq.verify_zero_copy_views([("layer.w", got)], ["layer.w"])
        # a build without Metal has no zero-copy view: every load is a copy
        assert bool(aliases) == (zero_copy and mx.metal.is_available())
        del arrays, got


def test_load_gguf_stq1_0_as_type_44(tmp_path):
    """The Hy4 llama.cpp tree stores STQ1_0 as type 44 (43 is F8_E4M3
    there): the tensor loads as stq1_0 with its wire bytes and shape."""
    from kqref import STQ1_0_44, synth_wire

    rows, k = 6, 4 * 256
    wire = synth_wire(np.random.default_rng(2), "stq1_0", 42, rows * k // 256)
    wire = wire.reshape(rows, k // 256 * 42)
    path = str(tmp_path / "stq44.gguf")
    _write_gguf(
        path,
        [
            ("pad.f32", np.zeros((3,), dtype=np.float32), GT.F32),
            ("layer.w", wire, STQ1_0_44),
            ("tail.f32", np.ones((5,), dtype=np.float32), GT.F32),
        ],
    )
    for zero_copy in (True, False):
        arrays, codecs, _, shapes = kq.load_gguf(path, zero_copy=zero_copy)
        assert codecs["layer.w"] == "stq1_0"
        assert list(shapes["layer.w"]) == [k, rows]
        assert np.array_equal(np.array(arrays["layer.w"]), wire)
        assert np.array_equal(np.array(arrays["tail.f32"]), np.ones(5))
        del arrays


def _write_gguf(path, tensors, alignment=None):
    w = GGUFWriter(str(path), "smoke")
    if alignment is not None:
        w.add_custom_alignment(alignment)
    for name, arr, dtype in tensors:
        w.add_tensor(name, arr, raw_dtype=dtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _type_43_tensors(stq_rows=6, mx8_rows=12):
    """An STQ1_0 weight (rows of 1024) and an MXFP8 table (rows of 256), the
    two formats that share ggml type 43, as (name, wire, sentinel, codec)."""
    from kqref import MXFP8, STQ1_0, synth_wire

    rng = np.random.default_rng(2)
    stq = synth_wire(rng, "stq1_0", 42, stq_rows * 4).reshape(stq_rows, 4 * 42)
    mx8 = synth_wire(rng, "mxfp8", 33, mx8_rows * 8).reshape(mx8_rows, 8 * 33)
    return {
        "blk.0.ffn_up.weight": (stq, STQ1_0, "stq1_0", 1024),
        "per_layer_token_embd.weight": (mx8, MXFP8, "mxfp8", 256),
    }


def _check_type_43_load(path, want):
    from kqref import quants

    for zero_copy in (True, False):
        arrays, codecs, _, shapes = kq.load_gguf(str(path), zero_copy=zero_copy)
        for name, (wire, sent, codec, k) in want.items():
            assert codecs[name] == codec, name
            assert list(shapes[name]) == [k, wire.shape[0]]
            got = arrays[name]
            assert got.dtype == mx.uint8 and np.array_equal(np.array(got), wire)
            scales = arrays[name.removesuffix(".weight") + ".scales"]
            out = kq.dequantize(got, scales, codec, dtype=mx.float32)
            assert np.array_equal(np.array(out), quants.dequantize(wire, sent.name))
        del arrays, got, out


@pytest.mark.parametrize("layout", ["stq1_0_first", "mxfp8_first", "mxfp8_only"])
def test_load_gguf_type_43_resolves_by_span(tmp_path, layout):
    """Type 43 is STQ1_0 in ternary QAT GGUFs and MXFP8 in DeepSeek-V4.1
    engram tables, and one file can hold both. Each tensor resolves to its
    format by the bytes it spans, up to the next tensor or, for the last
    one, the end of the file (a standalone table file holds the table only).
    A skipped tensor reports its codec too: the caller reads it itself."""
    t = _type_43_tensors()
    stq, mx8 = "blk.0.ffn_up.weight", "per_layer_token_embd.weight"
    pad = ("pad.f32", np.arange(5, dtype=np.float32), GT.F32)
    order = {
        "stq1_0_first": [stq, "pad.f32", mx8],
        "mxfp8_first": [mx8, "pad.f32", stq],
        "mxfp8_only": [mx8],
    }[layout]
    tensors = [pad if n == "pad.f32" else (n, t[n][0], t[n][1]) for n in order]
    path = tmp_path / "type43.gguf"
    _write_gguf(path, tensors)

    _check_type_43_load(path, {n: t[n] for n in order if n in t})

    arrays, codecs, _, _ = kq.load_gguf(str(path), True, [mx8])
    assert mx8 not in arrays and codecs[mx8] == "mxfp8"


def test_load_gguf_type_43_span_uses_file_alignment(tmp_path):
    """At general.alignment 64 a tensor carries up to 63 bytes of padding.
    Both tensors here carry more than 32, the default alignment."""
    t = _type_43_tensors(stq_rows=2, mx8_rows=3)
    stq, mx8 = "blk.0.ffn_up.weight", "per_layer_token_embd.weight"
    assert -t[stq][0].nbytes % 64 > 32 and -t[mx8][0].nbytes % 64 > 32
    path = tmp_path / "align64.gguf"
    _write_gguf(
        path,
        [
            (stq, t[stq][0], t[stq][1]),
            (mx8, t[mx8][0], t[mx8][1]),
            ("pad.f32", np.arange(5, dtype=np.float32), GT.F32),
        ],
        alignment=64,
    )
    _check_type_43_load(path, t)


def test_load_gguf_type_43_stq1_0_with_trailing_bytes(tmp_path):
    """Bytes after the last tensor (here 32 zeros) leave an STQ1_0 tensor
    STQ1_0: its span holds its size and is far short of the MXFP8 size."""
    t = _type_43_tensors()
    stq = "blk.0.ffn_up.weight"
    path = tmp_path / "stq_tail.gguf"
    _write_gguf(path, [(stq, t[stq][0], t[stq][1])])
    with open(path, "ab") as f:
        f.write(bytes(32))

    _check_type_43_load(path, {stq: t[stq]})
    arrays, codecs, _, _ = kq.load_gguf(str(path), True, [stq])
    assert stq not in arrays and codecs[stq] == "stq1_0"


def test_load_gguf_type_43_small_mxfp8_at_page_alignment(tmp_path):
    """At a page-sized alignment a one-row table's padding has room for
    either format's size. It is MXFP8, the larger size that fits."""
    from kqref import MXFP8, synth_wire

    wire = synth_wire(np.random.default_rng(4), "mxfp8", 33, 8).reshape(1, 8 * 33)
    pad = ("pad.f32", np.arange(5, dtype=np.float32), GT.F32)
    path = tmp_path / "small43.gguf"
    _write_gguf(path, [("small.weight", wire, MXFP8), pad], alignment=4096)
    _check_type_43_load(path, {"small.weight": (wire, MXFP8, "mxfp8", 256)})


@pytest.mark.parametrize(
    "rows, cols, cut",
    [
        # 2^21 values: the span lands between the STQ1_0 size plus 1 MiB and
        # the MXFP8 size, where an STQ1_0 reading would load silently.
        pytest.param(8192, 256, 2**21 // 32 * 33 // 4, id="past-stq1_0-slack"),
        # 288 values are not whole STQ1_0 blocks: any short span is cut.
        pytest.param(3, 96, 100, id="not-stq1_0-blocks"),
    ],
)
def test_load_gguf_type_43_cut_short_mxfp8_raises(tmp_path, rows, cols, cut):
    """A file cut inside its last tensor, an MXFP8 table, fails the load,
    skipped or not, rather than read the table as STQ1_0 weights."""
    from kqref import MXFP8

    wire = np.zeros((rows, cols // 32 * 33), dtype=np.uint8)
    pad = ("pad.f32", np.arange(5, dtype=np.float32), GT.F32)
    path = tmp_path / "cut43.gguf"
    _write_gguf(path, [pad, ("table.weight", wire, MXFP8)])
    size = path.stat().st_size
    os.truncate(path, size - cut)

    n, mx8 = rows * cols, wire.nbytes
    span = -(-mx8 // 32) * 32 - cut
    assert span < mx8
    if n % 256 == 0:
        assert span >= n // 256 * 42 + 2**20
    msg = (
        rf"table\.weight has type 43 and is the last tensor in the file\. It "
        rf"reads as mxfp8, which needs {mx8} bytes for its {n} elements, but "
        rf"its byte span to the end of the file is {span}: the file looks cut"
    )
    with pytest.raises(RuntimeError, match=msg):
        kq.load_gguf(str(path))
    with pytest.raises(RuntimeError, match=msg):
        kq.load_gguf(str(path), True, ["table.weight"])


@pytest.mark.parametrize(
    "block, rows, cols, span, last",
    [
        pytest.param((256, 32), 4, 1024, 512, False, id="short"),
        pytest.param((256, 32), 4, 1024, 512, True, id="short-last"),
        pytest.param((16, 40), 3, 48, 384, False, id="partial-block"),
        pytest.param((32, 20), 3, 96, 192, False, id="short-not-stq1_0-blocks"),
    ],
)
def test_load_gguf_type_43_fitting_neither_raises(
    tmp_path, monkeypatch, block, rows, cols, span, last
):
    """A type-43 tensor that is neither format fails the load, skipped or
    not, naming the tensor, its span and both sizes: a span short of the
    STQ1_0 size (32-byte blocks of 256 weights), a count that is not whole
    blocks of either (40-byte blocks of 16 weights), or, before the last
    tensor, a span short of the MXFP8 size on a count that is not whole
    STQ1_0 blocks (20-byte blocks of 32 weights)."""
    from gguf.constants import GGML_QUANT_SIZES
    from kqref import MXFP8

    odd = type(MXFP8)("TYPE43_ODD", 43)
    monkeypatch.setitem(GGML_QUANT_SIZES, odd, block)
    wpb, bpb = block
    shape = (rows, cols // wpb * bpb)
    wire = np.random.default_rng(3).integers(0, 256, shape, dtype=np.uint8)
    tensors = [("odd.weight", wire, odd)]
    pad = ("pad.f32", np.arange(5, dtype=np.float32), GT.F32)
    tensors = [pad, *tensors] if last else [*tensors, pad]
    path = tmp_path / "odd43.gguf"
    _write_gguf(path, tensors)

    n = rows * cols
    msg = (
        rf"odd\.weight has type 43.* fits neither: its {n} elements span "
        rf"{span} bytes, where stq1_0 needs whole 256-element blocks "
        rf"\({-(-n // 256) * 42} bytes\) and mxfp8 whole 32-element blocks "
        rf"\({-(-n // 32) * 33} bytes\)"
    )
    with pytest.raises(RuntimeError, match=msg):
        kq.load_gguf(str(path))
    with pytest.raises(RuntimeError, match=msg):
        kq.load_gguf(str(path), True, ["odd.weight"])


_LOAD_CUT_FILE = """
import sys
import mlx_kquant as kq
path, skip = sys.argv[1], sys.argv[2:]
for zero_copy in (True, False):
    try:
        kq.load_gguf(path, zero_copy, skip)
    except RuntimeError as e:
        print("raised", e)
    else:
        print("loaded")
"""


def _pad32(n):
    return -(-n // 32) * 32


@pytest.mark.parametrize(
    "layout, skip",
    [
        pytest.param("table-then-f32", [], id="table-then-f32"),
        pytest.param("table-then-f32", ["table.weight"], id="table-then-f32-skip"),
        pytest.param("f32-last", [], id="f32-last"),
    ],
)
def test_load_gguf_cut_inside_a_tensor_raises(tmp_path, layout, skip):
    """A file cut inside a tensor fails the load in both zero_copy modes,
    rather than read past the end of the file (a crash, or garbage values).
    Here an MXFP8 table followed by an f32 tensor is cut 600 KB into the
    table, whose span in the header still holds the full table, or an f32
    last tensor loses its final 1000 bytes. The loads run in a child
    process, so a read past the end fails the test rather than the run."""
    from kqref import MXFP8

    rng = np.random.default_rng(8)
    table = np.zeros((4096, 8 * 33), dtype=np.uint8)
    f32 = rng.standard_normal(16384).astype(np.float32)
    if layout == "table-then-f32":
        tensors = [("table.weight", table, MXFP8), ("after.f32", f32, GT.F32)]
        name, nbytes, cut = "table.weight", table.nbytes, 600_000
        tail = _pad32(table.nbytes) + _pad32(f32.nbytes)
    else:
        tensors = [("pad.f32", np.arange(5, dtype=np.float32), GT.F32)]
        tensors.append(("last.f32", f32, GT.F32))
        name, nbytes, cut = "last.f32", f32.nbytes, 1000
        tail = _pad32(f32.nbytes)
    path = tmp_path / "cut.gguf"
    _write_gguf(path, tensors)
    size = path.stat().st_size
    os.truncate(path, size - cut)

    r = subprocess.run(
        [sys.executable, "-c", _LOAD_CUT_FILE, str(path), *skip],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    end = size - tail + nbytes
    msg = (
        f"raised [load_gguf] tensor {name} ends at byte {end}, past the end of "
        f"the file at byte {size - cut}: the file looks cut short."
    )
    assert r.stdout.splitlines() == [msg, msg]


def test_zero_copy_matches_copy(tmp_path):
    """zero_copy=True (no-copy mmap views) must be byte-identical to zero_copy=
    False (eager memcpy). Mints its own GGUF, compares kq-vs-kq.
    The small tensors here exercise the real no-copy path (each sits in a single
    page-aligned window), not just the >INT32 / unaligned fallback."""
    _mint(tmp_path / "zc.gguf")
    path = str(tmp_path / "zc.gguf")
    cp_arr, cp_cod, cp_meta, cp_shp = kq.load_gguf(path, zero_copy=False)
    zc_arr, zc_cod, zc_meta, zc_shp = kq.load_gguf(path, zero_copy=True)

    # Everything but the arrays is plain Python -> compare directly.
    assert zc_cod == cp_cod
    assert zc_meta == cp_meta
    assert zc_shp == cp_shp
    assert set(zc_arr) == set(cp_arr)

    for name in cp_arr:
        a, b = cp_arr[name], zc_arr[name]
        assert a.shape == b.shape and a.dtype == b.dtype, name
        # raw-byte compare (reinterpret non-uint8 as bytes; no flatten so a >2GB
        # tensor wouldn't overflow the int32 shape - moot at this size).
        au = a if a.dtype == mx.uint8 else mx.view(a, mx.uint8)
        bu = b if b.dtype == mx.uint8 else mx.view(b, mx.uint8)
        assert bool(mx.all(au == bu)), f"byte mismatch in {name}"


def test_verify_zero_copy_views(tmp_path):
    """Donation-tripwire red/green: mapped views must keep their wire dtype,
    no_alias names must not alias the mapping at all, owned arrays are exempt.
    """
    path = str(tmp_path / "views.gguf")
    w = GGUFWriter(path, "smoke")
    f16 = np.arange(64, dtype=np.float16).reshape(4, 16) * np.float16(0.25)
    f32 = np.arange(32, dtype=np.float32).reshape(2, 16)
    w.add_tensor("t.f16", f16, raw_dtype=GT.F16)
    w.add_tensor("t.f32", f32, raw_dtype=GT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    arrays, _, _, _ = kq.load_gguf(path)
    a16, a32 = arrays["t.f16"], arrays["t.f32"]
    mx.eval(a16, a32)
    if not mx.metal.is_available():
        # CPU-only builds have no no-copy Metal wrap: every tensor falls back
        # to the memcpy path, so the checker must be inert by construction.
        assert kq.zero_copy_view_count() == 0
        assert kq.verify_zero_copy_views([("a", a16)], no_alias=["a"]) == []
        pytest.skip("zero-copy mmap views need the Metal allocator")
    assert kq.zero_copy_view_count() >= 2

    owned = mx.array(np.ones(8, dtype=np.float32))
    mx.eval(owned)

    # Green: untouched views carry their wire dtype; owned buffers are skipped.
    assert kq.verify_zero_copy_views([("a", a16), ("b", a32), ("c", owned)]) == []

    # Red: a same-itemsize reinterpret aliasing the mapping is exactly the
    # footprint a donated dtype-changing cast leaves behind.
    fake = mx.view(a16, mx.bfloat16)
    mx.eval(fake)
    (prob,) = kq.verify_zero_copy_views([("bad", fake)])
    assert "bad" in prob and "float16" in prob and "bfloat16" in prob

    # Red: names in no_alias must own their buffers even at matching dtype.
    (prob,) = kq.verify_zero_copy_views([("t", a32)], no_alias=["t"])
    assert "aliases" in prob
    assert kq.verify_zero_copy_views([("t", owned)], no_alias=["t"]) == []

    # Unevaluated arrays are reported, not silently skipped.
    (prob,) = kq.verify_zero_copy_views([("z", a32 + 0.0)])
    assert "unevaluated" in prob


@pytest.mark.skipif(
    not __import__("os").environ.get("KQUANT_BIG_TESTS"),
    reason="writes a >2 GiB GGUF; set KQUANT_BIG_TESTS=1 to run",
)
def test_load_gguf_wire_over_int32(tmp_path):
    """A quantized tensor whose wire bytes exceed INT32_MAX must still load
    zero-copy (wide-dtype window slice + view back), not fall back to the
    eager per-tensor memcpy - which OOMs a many-hundred-expert MoE at load."""
    import resource
    import sys

    rows, k = 247_000, 8192  # 34-byte q8_0 blocks -> 8704 B/row, ~2.15 GB
    row_bytes = k // 32 * 34
    nbytes = rows * row_bytes
    assert nbytes > 2**31

    rng = np.random.default_rng(0)
    wire = rng.integers(0, 256, size=nbytes, dtype=np.uint8)
    path = str(tmp_path / "big.gguf")
    w = GGUFWriter(path, "smoke")
    # add_tensor takes the byte shape; the writer derives the logical shape.
    w.add_tensor("big.q8", wire.reshape(rows, row_bytes), raw_dtype=GT.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss units
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    arrays, codecs, _meta, _shapes = kq.load_gguf(path, True)
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale

    a = arrays["big.q8"]
    assert a.dtype == mx.uint8 and a.shape == (rows, row_bytes)
    assert dict(codecs)["big.q8"] == "q8_0"
    # The regression signature: the pre-fix path memcpy'd the wire eagerly.
    assert rss1 - rss0 < 512 * 1024 * 1024, "load copied the wire bytes"

    for i in (0, 1, rows // 2, rows - 1):
        got = np.array(a[i])
        assert np.array_equal(got, wire[i * row_bytes : (i + 1) * row_bytes]), i


@pytest.mark.skipif(
    not __import__("os").environ.get("KQUANT_BIG_TESTS"),
    reason="writes a >4 GiB GGUF; set KQUANT_BIG_TESTS=1 to run",
)
def test_load_gguf_wire_over_widest_window(tmp_path):
    """A tensor too large for a 1-D window at any width must still load
    zero-copy through a 2-D window. 34-byte q8_0 rows divide by 2 only, so the
    widest 1-D window is uint16 and the ceiling is INT32_MAX * 2 bytes. An odd
    row count leaves the tensor no power-of-two stride either, and the filler
    ahead of it puts the data section off a 34-byte boundary, so only the
    window base walking back page by page can align the rows."""
    import resource
    import sys

    rows, row_bytes = 127_000_001, 34  # k=32 q8_0 blocks, ~4.32 GB
    nbytes = rows * row_bytes
    assert nbytes > 2 * 2**31 and rows % 2 == 1

    # Zero fill keeps the pages untouched; a few marked rows carry the check.
    wire = np.zeros((rows, row_bytes), dtype=np.uint8)
    marks = (0, 1, rows // 2, rows - 1)
    for i in marks:
        wire[i] = np.arange(row_bytes, dtype=np.uint8) + (i % 251)

    path = str(tmp_path / "wide.gguf")
    w = GGUFWriter(path, "smoke")
    w.add_tensor(
        "filler.q8", np.zeros((32_768, row_bytes), dtype=np.uint8), raw_dtype=GT.Q8_0
    )
    w.add_tensor("wide.q8", wire, raw_dtype=GT.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss units
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    arrays, codecs, _meta, _shapes = kq.load_gguf(path, True)
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale

    a = arrays["wide.q8"]
    assert a.dtype == mx.uint8 and a.shape == (rows, row_bytes)
    assert dict(codecs)["wide.q8"] == "q8_0"
    assert rss1 - rss0 < 512 * 1024 * 1024, "load copied the wire bytes"

    for i in marks:
        assert np.array_equal(np.array(a[i]), wire[i]), i


@pytest.mark.skipif(
    not __import__("os").environ.get("KQUANT_BIG_TESTS"),
    reason="writes a >4 GiB GGUF; set KQUANT_BIG_TESTS=1 to run",
)
def test_load_gguf_wire_over_widest_window_at_file_head(tmp_path):
    """The same oversize tensor as the first one in its file. Its data starts
    in the first page, off a 34-byte boundary, so the window base has no pages
    to walk back over and the rows cannot align. The row count divides by 64,
    so a power-of-two stride carries the window instead."""
    import resource
    import sys

    from gguf import GGUFReader

    rows, row_bytes = 127_000_064, 34  # k=32 q8_0 blocks, ~4.32 GB
    nbytes = rows * row_bytes
    assert nbytes > 2 * 2**31 and rows % 64 == 0

    wire = np.zeros((rows, row_bytes), dtype=np.uint8)
    marks = (0, 1, rows // 2, rows - 1)
    for i in marks:
        wire[i] = np.arange(row_bytes, dtype=np.uint8) + (i % 251)

    path = str(tmp_path / "head.gguf")
    w = GGUFWriter(path, "smoke")
    w.add_tensor("head.q8", wire, raw_dtype=GT.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    del wire

    start = int(GGUFReader(path).tensors[0].data_offset)
    assert start < 16384 and start % row_bytes != 0

    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss units
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    arrays, codecs, _meta, _shapes = kq.load_gguf(path, True)
    a = arrays["head.q8"]
    assert a.dtype == mx.uint8 and a.shape == (rows, row_bytes)
    assert dict(codecs)["head.q8"] == "q8_0"

    for i in marks:
        want = np.arange(row_bytes, dtype=np.uint8) + (i % 251)
        assert np.array_equal(np.array(a[i]), want), i
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    assert rss1 - rss0 < 512 * 1024 * 1024, "load copied the wire bytes"


def test_load_gguf_skip(tmp_path):
    """A skipped tensor gets no array but keeps its shape and codec."""
    _f32, _src = _mint(tmp_path / "smoke.gguf")
    arrays, codecs, _meta, shapes = kq.load_gguf(
        str(tmp_path / "smoke.gguf"), True, ["layer.q8", "plain.f32"]
    )

    assert "layer.q8" not in arrays and "layer.q8.scales" not in arrays
    assert "plain.f32" not in arrays
    assert codecs["layer.q8"] == "q8_0"
    assert list(shapes["layer.q8"]) == [64, 8]
    assert list(shapes["plain.f32"]) == [16, 4]

    # Everything else loads as usual.
    assert arrays["layer.q4"].shape == (8, 64 // 2 + 2 * 2)
    assert codecs["layer.q4"] == "q4_0"
    assert arrays["layer.q41"].shape == (8, 64 // 32 * 20)
    assert codecs["layer.q41"] == "q4_1"

    # Default: nothing skipped.
    arrays, _c, _m, _s = kq.load_gguf(str(tmp_path / "smoke.gguf"))
    assert "layer.q8" in arrays and "plain.f32" in arrays


_TABLE = "per_layer_token_embd.weight"


def _write_table(path):
    """An iq4_nl table of 4096 rows of 512 weights (288 bytes a row, 1.2 MB),
    alone in its file. Returns its wire bytes."""
    from kqref import synth_wire

    rows, blocks = 4096, 512 // 32
    wire = synth_wire(np.random.default_rng(9), "iq4_nl", 18, rows * blocks)
    wire = wire.reshape(rows, blocks * 18)
    _write_gguf(path, [(_TABLE, wire, GT.IQ4_NL)])
    return wire


def _until(check):
    # The last reference to a freed array can sit in a stream's completion
    # callback for a moment after mx.eval or mx.synchronize returns.
    for _ in range(100):
        gc.collect()
        if check():
            return True
        time.sleep(0.01)
    return False


def test_load_gguf_untracked_view(tmp_path):
    """A tensor named in untracked loads as a no-copy view over the mapping
    whose Metal buffer MLX's allocator never tracks: MLX's active-memory
    count stays flat, where the tracked load first shows the count sees a
    wrap of this size. The residency sets are checked by
    test_untracked_views_join_no_residency_set. Rows
    gathered from the view on a CPU stream, as a streamed table reads them,
    and on the GPU match a copy of the same bytes. Freeing the view, after
    its gathers or while they are queued, gives back nothing it did not
    take, and work after the mapping is gone still runs."""
    path = str(tmp_path / "table.gguf")
    wire = _write_table(path)
    if not mx.metal.is_available():
        # No Metal, no no-copy view: the load fails rather than copy the
        # table into a buffer the allocator tracks.
        with pytest.raises(RuntimeError, match="untracked"):
            kq.load_gguf(path, untracked=[_TABLE])
        pytest.skip("untracked views need the Metal backend")
    if os.environ.get("KQUANT_FORCE_CPU"):
        pytest.skip("runs GPU gathers; skipped under KQUANT_FORCE_CPU")

    mx.default_stream(mx.cpu)  # a new stream made first would be the default
    cpu = mx.new_stream(mx.cpu)
    idx = mx.array([0, 1, 7, 2048, 4095, 7], dtype=mx.int32)
    want = wire[np.array(idx)]
    copy, _, _, _ = kq.load_gguf(path, zero_copy=False)
    ref, scales = copy[_TABLE], copy["per_layer_token_embd.scales"]
    mx.eval(idx, ref, scales)
    views = kq.zero_copy_view_count()
    slack = wire.nbytes // 16

    def settled():
        assert _until(lambda: kq.zero_copy_view_count() == views)
        mx.synchronize(cpu)
        mx.synchronize(mx.default_stream(mx.gpu))
        return mx.get_active_memory()

    # Control: the tracked view of the same tensor adds its window to the
    # active-memory count.
    m0 = settled()
    tracked = kq.load_gguf(path)[0][_TABLE]
    mx.eval(tracked)
    assert mx.get_active_memory() - m0 >= wire.nbytes
    del tracked
    m0 = settled()

    arrays, codecs, _, _ = kq.load_gguf(path, untracked=[_TABLE])
    table = arrays[_TABLE]
    mx.eval(table)
    assert codecs[_TABLE] == "iq4_nl" and table.shape == wire.shape
    assert mx.get_active_memory() - m0 < slack
    # A view over the mapped bytes, not a copy of them.
    assert kq.zero_copy_view_count() == views + 1
    (prob,) = kq.verify_zero_copy_views([(_TABLE, table)], no_alias=[_TABLE])
    assert "aliases" in prob

    got = [mx.take(table, idx, axis=0, stream=s) for s in (cpu, mx.gpu)]
    rows = mx.take(ref, idx, axis=0, stream=cpu)
    mx.eval(*got, rows)
    for g in got:
        assert np.array_equal(np.array(g), want)
    # A streamed table's decode: rows gathered on the CPU stream, then
    # dequantized on the default stream.
    deq = kq.dequantize(got[0], scales, "iq4_nl", dtype=mx.float32)
    deq_ref = kq.dequantize(rows, scales, "iq4_nl", dtype=mx.float32)
    assert np.array_equal(np.array(deq), np.array(deq_ref))

    # A release through the allocator would drop the count by the window, or
    # wrap it past zero.
    del table, arrays, got, rows, deq, deq_ref
    assert m0 - 16384 <= settled() < m0 + slack

    # Freed while its gathers are queued: the last reference drops on
    # whichever thread finishes with the view last.
    arrays, _, _, _ = kq.load_gguf(path, untracked=[_TABLE])
    table = arrays.pop(_TABLE)
    del arrays
    got = [mx.take(table, idx, axis=0, stream=s) for s in (cpu, mx.gpu)]
    del table
    mx.eval(*got)
    for g in got:
        assert np.array_equal(np.array(g), want)
    del got
    assert m0 - 16384 <= settled() < m0 + slack

    for s in (cpu, mx.gpu):
        assert np.array_equal(np.array(mx.take(ref, idx, axis=0, stream=s)), want)


def test_load_gguf_untracked_names(tmp_path):
    """untracked needs zero_copy. A name the file lacks is ignored, since
    every shard of a split GGUF gets the same list, and skip wins over it."""
    path = str(tmp_path / "table.gguf")
    wire = _write_table(path)
    with pytest.raises(ValueError, match="untracked"):
        kq.load_gguf(path, False, untracked=[_TABLE])
    arrays, _, _, _ = kq.load_gguf(path, untracked=["blk.0.missing.weight"])
    assert np.array_equal(np.array(arrays[_TABLE]), wire)
    arrays, codecs, _, _ = kq.load_gguf(path, True, [_TABLE], untracked=[_TABLE])
    assert _TABLE not in arrays and codecs[_TABLE] == "iq4_nl"


_MIB = 1 << 20


def _write_f32(path, n, mib):
    """n float32 tensors of `mib` MiB each, tensor i filled with i + 1."""
    rows = mib * _MIB // (4 * 1024)
    tensors = [
        (f"blk.{i}.w", np.full((rows, 1024), i + 1, dtype=np.float32), GT.F32)
        for i in range(n)
    ]
    _write_gguf(path, tensors)
    return [t[0] for t in tensors], n * mib * _MIB


def _residency_or_skip():
    if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
        pytest.skip("residency sets are a Metal path")
    from mlx_kquant._ext import _mlx_residency

    if _mlx_residency()[0] < 0:
        pytest.skip("MLX keeps no residency sets on this GPU or OS")
    limit = mx.get_active_memory() + (1 << 30)
    if limit > mx.device_info()["max_recommended_working_set_size"]:
        pytest.skip("no room for a raised wired limit")
    return _mlx_residency, limit


# A zero-copy load in a fresh process under a wired limit with 1 GiB of room,
# as a server loads a model. Prints MLX's wired bytes and the machine's, as
# vm_stat reports them: before the load, once it is evaluated, and once it is
# freed, and the number of MLX's residency sets. The GPU does not read the
# tensors: a command buffer that reads a no-copy buffer wires its pages too,
# residency set or not. With "untracked" the tensors are listed there, the
# machine's wired bytes are read once, right after the load, and a tracked
# load of the same file follows as a control.
_WIRED_CHILD = """
import gc, json, re, subprocess, sys, time
import mlx.core as mx
import mlx_kquant as kq
from mlx_kquant._ext import _mlx_residency

path, nbytes, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
names = sys.argv[4:]


def system():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of ([0-9]+) bytes", out).group(1))
    return page * int(re.search(r"Pages wired down: +([0-9]+)", out).group(1))


def system_until(check, timeout):
    # The kernel wires and unwires the pages of a committed residency set a
    # moment after the commit.
    deadline = time.monotonic() + timeout
    while not check(w := system()) and time.monotonic() < deadline:
        time.sleep(0.05)
    return w


def free(arrays):
    arrays.clear()
    while kq.zero_copy_view_count():
        gc.collect()
        time.sleep(0.01)
    mx.synchronize()
    mx.clear_cache()


mx.set_wired_limit(mx.get_active_memory() + (1 << 30))
mx.eval(mx.add(mx.array(1.0), 1.0, stream=mx.gpu))
time.sleep(0.2)
wired, sets, _ = _mlx_residency()
mlx, sys_ = [wired], [system()]
half = nbytes // 2
arrays = kq.load_gguf(path, untracked=names if mode == "untracked" else [])[0]
mx.eval(*arrays.values())
mlx.append(_mlx_residency()[0])
if mode == "untracked":
    sys_.append(system())
    free(arrays)
    mlx.append(_mlx_residency()[0])
    arrays = kq.load_gguf(path)[0]
    mx.eval(*arrays.values())
    mlx.append(_mlx_residency()[0])
else:
    sys_.append(system_until(lambda w: w - sys_[0] >= half, 10))
    free(arrays)
    mlx.append(_mlx_residency()[0])
    sys_.append(system_until(lambda w: sys_[1] - w >= half, 10))
free(arrays)
print(json.dumps({"mlx": mlx, "system": sys_, "sets": sets}))
"""


@pytest.fixture(scope="module")
def wired_gguf(tmp_path_factory):
    """Two 256 MiB tensors, so the change in the machine's wired bytes
    stands well clear of what other processes wire meanwhile."""
    path = str(tmp_path_factory.mktemp("wired") / "w.gguf")
    names, nbytes = _write_f32(path, 2, 256)
    return path, names, nbytes


def _wired_in_child(wired_gguf, mode):
    _residency_or_skip()
    path, names, nbytes = wired_gguf
    r = subprocess.run(
        [sys.executable, "-c", _WIRED_CHILD, path, str(nbytes), mode, *names],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    # MLX keeps set 0 from its start, so a check that a load is in no set
    # means something.
    assert out["sets"] >= 1
    return out["mlx"], out["system"], nbytes


# The tests below wire hundreds of MiB and read the machine's wired bytes, so
# under xdist they run one after another on one worker.
_residency_group = pytest.mark.xdist_group("residency")


@_residency_group
def test_zero_copy_views_join_mlx_residency_sets(wired_gguf):
    """Under a raised wired limit a zero-copy load's buffers join MLX's
    residency sets, as MLX's own buffers do: MLX wires them, and the
    machine's wired bytes rise by about their size. Freed, they leave the
    sets, and the wired bytes come back."""
    mlx, system, nbytes = _wired_in_child(wired_gguf, "tracked")
    # Each tensor is its own buffer over a page window.
    assert nbytes <= mlx[1] - mlx[0] < nbytes + _MIB
    assert abs(mlx[2] - mlx[0]) < _MIB
    assert system[1] - system[0] >= nbytes // 2
    assert system[1] - system[2] >= nbytes // 2


@_residency_group
def test_untracked_views_join_no_residency_set(wired_gguf):
    """Tensors named in untracked stay out of MLX's residency sets under the
    same raised limit, so nothing of them is wired, where a tracked load of
    the same file after them joins the sets."""
    mlx, system, nbytes = _wired_in_child(wired_gguf, "untracked")
    assert abs(mlx[1] - mlx[0]) < _MIB
    assert system[1] - system[0] < nbytes // 2
    assert abs(mlx[2] - mlx[0]) < _MIB
    assert nbytes <= mlx[3] - mlx[0] < nbytes + _MIB


@_residency_group
def test_zero_copy_views_fill_new_residency_sets(tmp_path):
    """A view too large for any residency set at the per-set cap gets a set of
    its own, which kq adds as MLX would, and the GPU reads it with the set
    attached. Freed, the views leave their sets."""
    residency, limit = _residency_or_skip()
    path = str(tmp_path / "w.gguf")
    names, nbytes = _write_f32(path, 3, 8)
    views = kq.zero_copy_view_count()
    old = mx.set_wired_limit(limit)
    _, _, cap = residency(4 * _MIB)  # each 8 MiB window needs its own set
    try:
        w0, sets, _ = residency()
        assert sets >= 1
        arrays = kq.load_gguf(path)[0]
        mx.eval(*arrays.values())
        wired, sets, _ = residency()
        assert nbytes <= wired - w0 < nbytes + _MIB
        # Set 0 and one set for each window, unless at Metal's limit of 32.
        assert sets >= 4 or sets == 32
        for i, name in enumerate(names):
            assert mx.min(arrays[name], stream=mx.gpu).item() == i + 1
        del arrays
        assert _until(lambda: kq.zero_copy_view_count() == views)
        mx.synchronize()
        mx.clear_cache()
        assert abs(residency()[0] - w0) < _MIB
    finally:
        residency(cap)
        mx.set_wired_limit(old)
