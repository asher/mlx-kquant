"""Streaming converter from GGUF (float or kq codec, except nvfp4) to Planar INT8 GGUF.

Produces a standard GGUF v3 file (``general.alignment = 64``) where each
quantized linear / MoE expert weight ``<base>.weight`` is stored as
``GGML_TYPE_I8`` (symmetric codes strictly in ``[-127, 127]``) alongside a
sibling scale tensor ``<base>.qscale``:

- ``group_size == 0`` (per-channel): ``F32`` of shape ``[N]`` or ``[E, N]``.
- ``group_size > 0`` (grouped, multiple of 32): ``F16`` (or ``F32``) of shape
  ``[N, K // group_size]`` or ``[E, N, K // group_size]``.

Small control tensors (norms, routers, biases, conv1d, hyper-connections,
indexer weights, SSM decay/gate tensors, lookup tables) and optionally the
token embedding / LM head stay in their source dtype verbatim.

Processes one tensor at a time in 8,192-row chunks and buffers each full
converted output tensor in host RAM before writing it.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx

from . import _ext as kq

_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

# Substrings identifying tensors that stay in their original dtype verbatim
# (norms, routers, convs, biases, SSM scalars, hyper-connections, QSA indexer,
# streamed lookup tables).
_DEFAULT_KEEP_SUBSTRINGS = (
    "norm",
    "bias",
    ".scale",
    ".qscale",
    "ffn_gate_inp",
    "ssm_conv1d",
    "ssm_a",
    "ssm_dt",
    "ssm_beta_alpha",
    "ssm_beta",
    "ssm_alpha",
    "hc_",
    "output_hc_",
    "attn_sinks",
    "rope_freqs",
    "indexer.",
    "per_layer_token_embd",
    "ple_conv1d",
)

# GGML type names supported for GPU/CPU dequantization when re-quantizing from
# an existing K-quant / legacy / IQ GGUF.
_FLOAT_TYPES = frozenset({"F32", "F16", "BF16"})


def _find_shards(path: str) -> list[str]:
    path = os.path.expanduser(path)
    m = _SPLIT_RE.search(path)
    if not m:
        return [path]
    total = int(m.group(2))
    prefix = path[: m.start()]
    shards = [f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    missing = [p for p in shards if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"missing {len(missing)}/{total} split GGUF shard(s): {missing[0]}"
        )
    return shards


def _should_quantize(
    name: str,
    logical_shape: tuple[int, ...],
    type_name: str,
    *,
    group_size: int,
    keep_embed: bool,
    keep_lm_head: bool,
    keep_re: re.Pattern[str] | None,
    known_codecs: set[str],
) -> bool:
    if not name.endswith(".weight"):
        return False
    if len(logical_shape) not in (2, 3):
        return False
    k = logical_shape[-1]
    if k < 32 or k % 32 != 0:
        return False
    if group_size > 0 and k % group_size != 0:
        return False
    if keep_embed and name == "token_embd.weight":
        return False
    if keep_lm_head and name == "output.weight":
        return False
    for sub in _DEFAULT_KEEP_SUBSTRINGS:
        if sub in name:
            return False
    if keep_re is not None and keep_re.search(name):
        return False
    if type_name in _FLOAT_TYPES:
        return True
    return type_name.lower() in known_codecs


def _dequant_chunk_to_f32(
    raw_rows,
    type_name: str,
    k: int,
    use_gpu: bool,
) -> mx.array:
    """Convert a chunk of rows [R, ...] from GGUF reader data to float32."""
    import numpy as np

    stream = mx.gpu if use_gpu else mx.cpu
    if type_name == "F32":
        return mx.array(np.ascontiguousarray(raw_rows, dtype=np.float32))
    if type_name == "F16":
        return mx.array(np.ascontiguousarray(raw_rows, dtype=np.float16)).astype(
            mx.float32, stream=stream
        )
    if type_name == "BF16":
        u16 = np.ascontiguousarray(raw_rows).view(np.uint16).reshape(-1, k)
        return mx.array(u16).view(mx.bfloat16).astype(mx.float32, stream=stream)
    codec = type_name.lower()
    wire = mx.array(np.ascontiguousarray(raw_rows, dtype=np.uint8))
    dummy_s = mx.zeros((1,), dtype=mx.uint8)
    return kq.dequantize(wire, dummy_s, codec, mx.float32, stream=stream)


def _quantize_chunk_int8(
    chunk_f32: mx.array,
    group_size: int,
    scale_np_dtype,
    use_gpu: bool,
):
    """Symmetric int8 quantization in [-127, 127], returning numpy (q8, sc)."""
    import numpy as np

    if use_gpu:
        gs_opt = group_size if group_size > 0 else None
        q8, sc = kq.int8_quantize_rows(chunk_f32, group_size=gs_opt, stream=mx.gpu)
        if group_size == 0:
            sc = sc.squeeze(-1)
        if scale_np_dtype == np.float16:
            sc = sc.astype(mx.float16)
        mx.eval(q8, sc)
        return np.array(q8, dtype=np.int8), np.array(sc, dtype=scale_np_dtype)

    x = np.array(chunk_f32, dtype=np.float32)
    rows, k = x.shape
    tiny = np.finfo(np.float32).tiny
    if group_size == 0:
        m = np.max(np.abs(x), axis=-1)
        sc = np.where(m > 0.0, np.maximum(m / 127.0, tiny), 1.0 / 127.0).astype(
            np.float32
        )
        q8 = np.clip(np.rint(x / sc[:, None]), -127.0, 127.0).astype(np.int8)
        return q8, sc.astype(scale_np_dtype)
    g = k // group_size
    xr = x.reshape(rows, g, group_size)
    m = np.max(np.abs(xr), axis=-1)
    sc = np.where(m > 0.0, np.maximum(m / 127.0, tiny), 1.0 / 127.0).astype(np.float32)
    q8 = np.clip(np.rint(xr / sc[..., None]), -127.0, 127.0).astype(np.int8)
    return q8.reshape(rows, k), sc.astype(scale_np_dtype)


def _quantize_tensor_streaming(
    tensor,
    logical_shape: tuple[int, ...],
    group_size: int,
    scale_np_dtype,
    use_gpu: bool,
    chunk_rows: int = 8192,
):
    """Quantize a 2D [N, K] or 3D [E, N, K] GGUF tensor in bounded chunks."""
    import numpy as np

    k = logical_shape[-1]
    lead = logical_shape[:-1]
    total_rows = 1
    for d in lead:
        total_rows *= d
    type_name = tensor.tensor_type.name
    raw = tensor.data.reshape(total_rows, -1)

    q_out = np.empty((total_rows, k), dtype=np.int8)
    s_shape = (total_rows,) if group_size == 0 else (total_rows, k // group_size)
    s_out = np.empty(s_shape, dtype=scale_np_dtype)

    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        f32 = _dequant_chunk_to_f32(raw[r0:r1], type_name, k, use_gpu)
        qc, sc = _quantize_chunk_int8(f32, group_size, scale_np_dtype, use_gpu)
        q_out[r0:r1] = qc
        s_out[r0:r1] = sc
        del f32
    if use_gpu:
        mx.clear_cache()

    q_final = q_out.reshape(logical_shape)
    s_final = s_out.reshape(lead if group_size == 0 else (*lead, k // group_size))
    return q_final, s_final


def _copy_kv_metadata(reader, writer, *, group_size: int, alignment: int) -> None:
    import gguf

    skip_prefixes = ("GGUF.", "split.", "quantization.int8.")
    skip_exact = {
        "general.architecture",
        "general.alignment",
        "general.file_type",
        "general.quantization_version",
    }
    for key, field in reader.fields.items():
        if key in skip_exact or key.startswith(skip_prefixes):
            continue
        val = field.contents()
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            if len(val) == 0:
                continue
            sub = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(key, val, vtype, sub_type=sub)
        else:
            writer.add_key_value(key, val, vtype)

    writer.add_custom_alignment(alignment)
    writer.add_uint32("quantization.int8.version", 1)
    writer.add_string("quantization.int8.layout", "planar")
    writer.add_uint32("quantization.int8.group_size", group_size)
    writer.add_bool("quantization.int8.symmetric", True)


def convert_gguf_to_planar_int8(
    src_path: str | os.PathLike[str],
    dst_path: str | os.PathLike[str],
    *,
    group_size: int = 0,
    keep_embed: bool = True,
    keep_lm_head: bool = False,
    keep_regex: str | None = None,
    keep_codecs: Sequence[str] | None = None,
    scale_dtype: str | None = None,
    alignment: int = 64,
    split_max_size: int = 0,
    progress: bool = True,
) -> dict[str, int]:
    """Convert a GGUF model (single or split) to a Planar INT8 GGUF file.

    Returns a summary dict with tensor counts and output byte size.
    """
    import gguf
    import numpy as np

    if group_size != 0 and (group_size < 32 or group_size % 32 != 0):
        raise ValueError(
            f"group_size must be 0 (per-channel) or a positive multiple of 32, "
            f"got {group_size}"
        )
    if alignment < 32 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a power of 2 >= 32, got {alignment}")

    if scale_dtype is None:
        scale_np_dtype = np.float32 if group_size == 0 else np.float16
    elif scale_dtype == "f32":
        scale_np_dtype = np.float32
    elif scale_dtype == "f16":
        scale_np_dtype = np.float16
    else:
        raise ValueError(f"scale_dtype must be 'f32' or 'f16', got {scale_dtype!r}")
    scale_ggml = (
        gguf.GGMLQuantizationType.F32
        if scale_np_dtype == np.float32
        else gguf.GGMLQuantizationType.F16
    )

    shards = _find_shards(str(src_path))
    readers = [gguf.GGUFReader(s) for s in shards]
    if any(getattr(r, "byte_order", "I") == "S" for r in readers):
        raise ValueError(
            "Big-endian (byte-swapped) GGUF inputs are not supported by convert_int8"
        )
    arch_field = readers[0].fields.get("general.architecture")
    if arch_field is None:
        raise ValueError(f"{shards[0]}: missing general.architecture KV key")
    arch = str(arch_field.contents())

    keep_re = re.compile(keep_regex) if keep_regex else None
    # nvfp4 carries an external per-tensor .scale; leave it untouched rather than
    # dequantizing without its sibling scale.
    known_codecs = set(kq.codecs()) - {"nvfp4"}
    if keep_codecs:
        valid_codecs = set(kq.codecs())
        drop = {c.strip().lower() for c in keep_codecs if c.strip()}
        unknown = sorted(drop - valid_codecs)
        if unknown:
            raise ValueError(
                f"Unknown codec(s) in keep_codecs: {', '.join(unknown)}. "
                f"Valid codecs: {', '.join(sorted(valid_codecs))}."
            )
        known_codecs -= drop
    use_gpu = mx.metal.is_available() and not os.environ.get("KQUANT_FORCE_CPU")

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(
        str(dst),
        arch,
        split_max_size=split_max_size,
    )
    _copy_kv_metadata(readers[0], writer, group_size=group_size, alignment=alignment)

    # Pass 1: plan all tensors and register tensor infos before opening file.
    plan: list[tuple[object, tuple[int, ...], bool]] = []
    n_quant = 0
    n_kept = 0
    for r in readers:
        for t in r.tensors:
            logical_shape = tuple(int(x) for x in reversed(t.shape))
            do_q = _should_quantize(
                t.name,
                logical_shape,
                t.tensor_type.name,
                group_size=group_size,
                keep_embed=keep_embed,
                keep_lm_head=keep_lm_head,
                keep_re=keep_re,
                known_codecs=known_codecs,
            )
            plan.append((t, logical_shape, do_q))
            if do_q:
                n_quant += 1
                n_elems = 1
                for d in logical_shape:
                    n_elems *= d
                writer.add_tensor_info(
                    t.name,
                    logical_shape,
                    np.dtype(np.int8),
                    n_elems,
                    raw_dtype=gguf.GGMLQuantizationType.I8,
                )
                s_name = t.name[: -len(".weight")] + ".qscale"
                s_shape = (
                    logical_shape[:-1]
                    if group_size == 0
                    else (*logical_shape[:-1], logical_shape[-1] // group_size)
                )
                s_elems = 1
                for d in s_shape:
                    s_elems *= d
                writer.add_tensor_info(
                    s_name,
                    s_shape,
                    np.dtype(scale_np_dtype),
                    s_elems * np.dtype(scale_np_dtype).itemsize,
                    raw_dtype=scale_ggml,
                )
            else:
                n_kept += 1
                writer.add_tensor_info(
                    t.name,
                    t.data.shape,
                    t.data.dtype,
                    t.data.nbytes,
                    raw_dtype=t.tensor_type,
                )

    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()

        # Pass 2: stream tensor data in exact plan order.
        t0 = time.perf_counter()
        done_q = 0
        for idx, (t, logical_shape, do_q) in enumerate(plan, 1):
            if do_q:
                q_arr, s_arr = _quantize_tensor_streaming(
                    t, logical_shape, group_size, scale_np_dtype, use_gpu
                )
                writer.write_tensor_data(q_arr)
                writer.write_tensor_data(s_arr)
                done_q += 1
                if progress and (done_q % 50 == 0 or done_q == n_quant):
                    dt = time.perf_counter() - t0
                    print(
                        f"[convert_int8] quantized {done_q}/{n_quant} tensors "
                        f"({idx}/{len(plan)} total, {dt:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                writer.write_tensor_data(t.data)
    finally:
        writer.close()
    out_paths = writer.format_shard_names(dst) if split_max_size > 0 else [dst]
    out_bytes = sum(p.stat().st_size for p in out_paths if p.is_file())
    return {
        "quantized": n_quant,
        "kept": n_kept,
        "total_out_tensors": n_quant * 2 + n_kept,
        "bytes": out_bytes,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Convert a GGUF model (float or kq codec, except nvfp4) into a "
            "Planar INT8 GGUF (GGML_TYPE_I8 + .qscale)."
        )
    )
    ap.add_argument("src", help="Source GGUF path (or first shard of a split GGUF)")
    ap.add_argument("dst", help="Destination Planar INT8 GGUF path")
    ap.add_argument(
        "--group-size",
        type=int,
        default=0,
        help="Weight scale group size: 0 for per-channel (default), or 128/256.",
    )
    ap.add_argument(
        "--scale-dtype",
        choices=("f32", "f16"),
        default=None,
        help="Scale tensor dtype (default: f32 for group-size 0, f16 for grouped).",
    )
    ap.add_argument(
        "--quantize-embed",
        action="store_true",
        help="Also quantize token_embd.weight (default: keep source dtype).",
    )
    ap.add_argument(
        "--keep-lm-head",
        action="store_true",
        help="Keep output.weight in source dtype (default: quantize to planar int8).",
    )
    ap.add_argument(
        "--keep-regex",
        default=None,
        help="Additional regex of tensor names to keep in source dtype.",
    )
    ap.add_argument(
        "--keep-codecs",
        default=None,
        help=(
            "Comma-separated GGML codec names to keep verbatim instead of "
            "re-quantizing to planar int8 (e.g. 'mxfp4' or 'mxfp4,q3_k')."
        ),
    )
    ap.add_argument(
        "--alignment",
        type=int,
        default=64,
        help="GGUF tensor data alignment in bytes (default: 64).",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    args = ap.parse_args(argv)
    keep_codecs = args.keep_codecs.split(",") if args.keep_codecs else None
    stats = convert_gguf_to_planar_int8(
        args.src,
        args.dst,
        group_size=args.group_size,
        keep_embed=not args.quantize_embed,
        keep_lm_head=args.keep_lm_head,
        keep_regex=args.keep_regex,
        keep_codecs=keep_codecs,
        scale_dtype=args.scale_dtype,
        alignment=args.alignment,
        progress=not args.quiet,
    )
    if not args.quiet:
        gb = stats["bytes"] / 1e9
        print(
            f"[convert_int8] wrote {args.dst}: {stats['quantized']} planar I8 "
            f"weights, {stats['kept']} kept verbatim ({gb:.2f} GB)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
