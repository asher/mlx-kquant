"""kquant-aware ``nn.Module`` subclasses.

Each module stores GGUF K-quant wire bytes directly as a ``uint8`` ``weight`` and
dispatches through the ``kq.dequantize`` / ``kq.quantized_matmul`` /
``kq.gather_qmm`` ops.

Importing this module needs only ``mlx`` + the built extension - no ``mlx-lm``.
The leaf-swap installer that wires these into a constructed mlx-lm model lives in
``mlx_kquant._install`` (which lazily imports ``mlx-lm``).

Each class carries ``mode = "kquant"`` plus ``kquant_type`` / ``group_size`` /
``bits`` / ``biases`` attributes so it duck-types with mlx-lm's affine
``QuantizedLinear`` family - that is what lets the LoRA tuner recognise and adapt
a kquant base (see ``mlx_kquant.mlx_lm_patch``).
"""

from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import mlx_kquant as kq

from .codec_geometry import CODEC_GEOMETRY, GATHER_ONLY_CODECS, bytes_per_row


def _host_tile_maps(counts, tile_rows=64):
    """Host-built equivalent of kq.expert_tile_map from per-expert counts:
    (map, counts) uint32 arrays. Segments tile into tile_rows-row tiles;
    only the last tile of a segment can be partial (the kernel skips its
    dead row fragments)."""
    tiles = []
    row = 0
    for e in np.flatnonzero(counts):
        c = int(counts[e])
        for off in range(0, c, tile_rows):
            tiles.append((e, row + off, min(tile_rows, c - off)))
        row += c
    m = np.asarray(tiles or [(0, 0, 0)], dtype=np.uint32)
    cnt = np.asarray([len(tiles)], dtype=np.uint32)
    return mx.array(m), mx.array(cnt)


class KQuantEmbedding(nn.Module):
    """Embedding backed by GGUF kquant wire bytes.

    ``__call__`` gathers per-token wire-byte rows then dequantizes - small output
    sizes only, so it avoids dequantizing the full embedding table (which can
    exceed INT_MAX elements and overflow the dispatch grid). ``as_linear`` runs a
    full kquant matmul for tied lm_head projection (gemma / qwen3 etc. tie
    ``embed_tokens`` to ``lm_head``).
    """

    def __init__(
        self,
        num_embeddings: int,
        dims: int,
        codec: str,
        out_dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        gs, bits, _, _ = CODEC_GEOMETRY[codec]
        self.mode = "kquant"
        self.group_size = gs
        self.bits = bits
        self.kquant_type = codec
        self.biases = None
        self.num_embeddings = num_embeddings
        self.dims = dims
        self.out_dtype = out_dtype
        # Placeholders - overwritten by load_weights with the GGUF wire bytes.
        bpr = bytes_per_row(codec, dims)
        self.weight = mx.zeros((num_embeddings, bpr), dtype=mx.uint8)
        self.scales = mx.zeros((1,), dtype=mx.uint8)
        self.freeze()

    def decode_dtype(self):
        """The ``kq.dequantize`` dtype for this table's rows. A gather-only
        codec's values can sit past the float16 range (e8m0 scales reach
        2^127), so it decodes straight to ``out_dtype``; the others decode at
        the float16 default."""
        return self.out_dtype if self.kquant_type in GATHER_ONLY_CODECS else None

    def __call__(self, x):
        gathered = self["weight"][x]  # [*, bytes_per_row]
        flat = gathered.reshape(-1, gathered.shape[-1])
        deq = kq.dequantize(
            flat, self["scales"], self.kquant_type, dtype=self.decode_dtype()
        )
        # emit compute dtype (bf16) so a bf16 stream isn't promoted to f32
        return deq.reshape(*gathered.shape[:-1], self.dims).astype(self.out_dtype)

    def as_linear(self, x):
        return kq.quantized_matmul(
            x, self["weight"], self["scales"], self.kquant_type, transpose=True
        )

    def _extra_repr(self):
        return f"{self.num_embeddings}, {self.dims}, kquant_type={self.kquant_type}"


class KQuantLinear(nn.Module):
    """Linear layer backed by GGUF kquant wire bytes.

    Stores ``weight`` as uint8 wire bytes shaped ``(output_dims, bytes_per_row)``
    and dispatches via ``kq.quantized_matmul(..., transpose=True)``. An
    ``out_scale`` set on an nvfp4 layer (float32, shape ``(1,)`` or
    ``(output_dims,)``) scales the product before the bias:
    ``out_scale * (x @ W.T) + bias``.
    """

    def __init__(self, in_dims: int, out_dims: int, bias: bool, codec: str):
        super().__init__()
        gs, bits, _, _ = CODEC_GEOMETRY[codec]
        self.mode = "kquant"
        self.group_size = gs
        self.bits = bits
        self.kquant_type = codec
        self.biases = None
        # Placeholders - overwritten by load_weights with the GGUF wire bytes.
        bpr = bytes_per_row(codec, in_dims)
        self.weight = mx.zeros((out_dims, bpr), dtype=mx.uint8)
        self.scales = mx.zeros((1,), dtype=mx.uint8)
        if bias:
            self.bias = mx.zeros((out_dims,))
        self.freeze()

    def __call__(self, x, lora=None):
        # ``lora``: ``(a_t, b_t)``, ``(a_t, b_t, rows)`` or ``(a_t, b_t, rows,
        # ids[, table])`` for the in-op LoRA epilogue (quantized_matmul's
        # lora_a / lora_b / lora_rows / lora_ids / lora_table): the adapter
        # delta rides the base matmul's own primitive, so a live GGUF LoRA
        # adds no graph ops at decode. Tables in the activation dtype; with
        # ids they are stacks, [S, K, r] and [S, r, N].
        lkw = {}
        if lora is not None:
            lkw = {"lora_a": lora[0], "lora_b": lora[1]}
            for i, key in ((2, "lora_rows"), (3, "lora_ids"), (4, "lora_table")):
                if len(lora) > i and lora[i] is not None:
                    lkw[key] = lora[i]
        # Decode (M=1) with a real bias: fuse the add into the qmv/qmv_fast
        # dispatch instead of a separate elementwise op -- see
        # quantized_matmul_qmv_bias's docstring for the exact shape contract.
        # Only q8_0 is wired so far; every other codec/shape (prefill,
        # verify/MTP) falls through to the plain matmul-then-add below.
        # KQ_DISABLE_QMV_BIAS=1 forces the unfused path (A/B lever); read live
        # so a single process can toggle between calls.
        if (
            "bias" in self
            and self.kquant_type == "q8_0"
            and x.size // x.shape[-1] == 1
            and os.environ.get("KQ_DISABLE_QMV_BIAS") != "1"
        ):
            return kq.quantized_matmul_qmv_bias(
                x, self["weight"], self["scales"], self["bias"], self.kquant_type, **lkw
            )
        if "out_scale" in self:
            lkw["out_scale"] = self["out_scale"]
        if (
            not lkw
            and x.ndim >= 2
            and x.size >= 512 * 1024
            and x.dtype in (mx.float16, mx.bfloat16)
            and self["weight"].ndim == 2
            and os.environ.get("KQ_NAX_PREFILL_A8") == "1"
            and os.environ.get("KQ_DISABLE_NAX") != "1"
            and mx.metal.is_available()
            and mx.default_device() == mx.Device(mx.gpu)
            and hasattr(kq, "int8_matmul")
            and kq.nax_available()
        ):
            k_dim = int(x.shape[-1])
            m_rows = int(x.size) // k_dim if k_dim else 0
            n_out = int(self["weight"].shape[0])
            if (
                m_rows >= 512
                and k_dim >= 1024
                and k_dim % 32 == 0
                and k_dim <= 133120
                and n_out >= 1024
                and n_out * k_dim <= (128 << 20)
            ):
                # Opt-in W8A8 NAX prefill with int8 activations and per-row
                # int8 weights, no resident weight copy, off by default.
                wd = kq.dequantize(
                    self["weight"], self["scales"], self.kquant_type, dtype=x.dtype
                )
                w8, ws = kq.int8_quantize_rows(wd)
                x8, xs = kq.int8_quantize_rows(x)
                y = kq.int8_matmul(x8, xs, w8, ws.reshape(-1), out_dtype=x.dtype)
                if "bias" in self:
                    y = y + self["bias"]
                return y
        y = kq.quantized_matmul(
            x, self["weight"], self["scales"], self.kquant_type, transpose=True, **lkw
        )
        if "bias" in self:
            y = y + self["bias"]
        return y

    def _extra_repr(self):
        out_dims, bpr = self.weight.shape
        return (
            f"output_dims={out_dims}, bytes_per_row={bpr}, "
            f"kquant_type={self.kquant_type}"
        )


class KQuantSwitchLinear(nn.Module):
    """MoE expert linear layer backed by GGUF kquant wire bytes.

    Counterpart to mlx_lm's QuantizedSwitchLinear (mode="affine"), but for kquant
    codecs. Stores ``weight`` as uint8 wire bytes shaped
    ``(n_experts, output_dims, bytes_per_row)`` and dispatches via
    ``kq.gather_qmm(..., transpose=True)``. An ``out_scale`` set on an nvfp4
    layer (float32, shape ``(1,)``, ``(output_dims,)``, ``(n_experts, 1)`` or
    ``(n_experts, output_dims)``) scales each expert's product before the
    bias.
    """

    def __init__(
        self,
        num_experts: int,
        output_dims: int,
        input_dims: int,
        bias: bool,
        codec: str,
    ):
        super().__init__()
        gs, bits, _, _ = CODEC_GEOMETRY[codec]
        self.mode = "kquant"
        self.group_size = gs
        self.bits = bits
        self.kquant_type = codec
        self.biases = None
        bpr = bytes_per_row(codec, input_dims)
        self.weight = mx.zeros((num_experts, output_dims, bpr), dtype=mx.uint8)
        self.scales = mx.zeros((1,), dtype=mx.uint8)
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))
        self.freeze()

    # __call__ takes x_rows: x unsorted, row i of the sorted call is
    # x[x_rows[i]].
    takes_x_rows = True
    # __call__ accepts tile_maps: a per-call dict caching (E, tile_rows) ->
    # expert_tile_map(indices, E, tile_rows) across gate, up and down.
    takes_tile_maps = True

    def __call__(self, x, indices, sorted_indices=False, x_rows=None, tile_maps=None):
        # Prefill-shaped sorted calls (mlx-lm SwitchGLU's _gather_sort layout:
        # x [B,1,K], indices [B] ascending) run one GEMM per expert segment
        # instead of gather_qmm (its rhs GEMM, or its per-row matvec under 4
        # rows per expert) from the width _seg_arm sets. With x_rows ([B]
        # integers), x is the unsorted rows (any leading shape, last dim K);
        # the segment GEMM reads them through the map, and every other path
        # gathers them.
        if x_rows is not None:
            xf = x.reshape(-1, x.shape[-1])
            if sorted_indices and indices.ndim == 1 and x_rows.size == indices.size:
                if self._seg_arm(indices.size, xf.shape[-1]) and not (
                    self._nax_gather_preferred(indices.size, xf.shape[-1])
                ):
                    y = (
                        self._sorted_expert_gemm(xf, indices, x_rows)
                        if tile_maps is None
                        else self._sorted_expert_gemm(xf, indices, x_rows, tile_maps)
                    )
                    if "bias" in self:
                        y = y + mx.expand_dims(self["bias"][indices], -2)
                    return y
            x = mx.take(xf, x_rows.reshape(-1), axis=0)[:, None, :]
        if (
            sorted_indices
            and indices.ndim == 1
            and x.ndim == 3
            and x.shape[0] == indices.size
            and x.shape[1] == 1
        ):
            if self._seg_arm(indices.size, x.shape[-1]) and not (
                self._nax_gather_preferred(indices.size, x.shape[-1])
            ):
                y = (
                    self._sorted_expert_gemm(x, indices)
                    if tile_maps is None
                    else self._sorted_expert_gemm(x, indices, None, tile_maps)
                )
                if "bias" in self:
                    y = y + mx.expand_dims(self["bias"][indices], -2)
                return y
        x = kq.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.kquant_type,
            rhs_indices=indices,
            transpose=True,
            sorted_indices=sorted_indices,
            out_scale=self.get("out_scale"),
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x

    def _seg_arm(self, rows, k):
        """Whether a sorted call of ``rows`` routed rows takes the segment
        GEMM. Where gather_qmm_seg runs its NAX kernel (kq.seg_nax_enabled
        on a GPU default device), from 1.75 rows per expert: under that
        gather_qmm's per-row matvec is faster, and above it the segment GEMM
        also beats the rhs GEMM. Elsewhere (the steel kernel, the CPU loop),
        from 512 rows. KQ_SWITCH_GEMM_MIN_ROWS, when set (read live), is the
        row floor on every route; 0 keeps gather_qmm."""
        pinned = os.environ.get("KQ_SWITCH_GEMM_MIN_ROWS")
        if pinned:
            floor = int(pinned)
            return floor > 0 and rows >= floor
        if mx.default_device() == mx.Device(mx.gpu) and kq.seg_nax_enabled(
            self.kquant_type, k
        ):
            return 4 * rows >= 7 * self.weight.shape[0]
        return rows >= 512

    def _nax_gather_preferred(self, rows, k):
        """Mirror gather_qmm's sorted-rhs NAX GEMM gate. On NAX GPUs the
        sorted arm defaults to the expert-major seg kernel (gather_qmm_seg
        picks its NAX variant): one dequant and one MMA pass per tile,
        where the rhs leaf's fixed row tiles straddle expert boundaries and
        repeat both per segment. KQ_GATHER_SEG_NAX=0 (read live, A/B lever)
        defers to the rhs leaf instead whenever it is reachable."""
        if not (
            hasattr(kq, "nax_gather_enabled")
            and kq.nax_gather_enabled(self.kquant_type)
        ):
            return False
        if os.environ.get("KQ_GATHER_SEG_NAX", "1") != "0":
            return False
        return k % 64 == 0 and rows >= 16 and rows >= 4 * self.weight.shape[0]

    def _sorted_expert_gemm(self, x, indices, x_rows=None, tile_maps=None):
        xf = x.reshape(indices.size if x_rows is None else -1, x.shape[-1])
        w, s, codec = self["weight"], self["scales"], self.kquant_type
        os_ = self.get("out_scale")
        if (
            hasattr(kq, "gather_qmm_seg")
            and mx.metal.is_available()
            and mx.default_device() == mx.Device(mx.gpu)
        ):
            # tile map built on GPU: no host sync, layers stay pipelined.
            # expert_tile_map/gather_qmm_seg are Metal-only; a CPU default
            # device (KQUANT_FORCE_CPU) must take the loop below even when
            # the Metal backend exists.
            if indices.dtype != mx.uint32:
                indices = indices.astype(mx.uint32)
            tr = kq.seg_tile_rows(indices.size, w.shape[0], xf.shape[-1], codec)
            key = (w.shape[0], tr)
            maps = tile_maps.get(key) if tile_maps is not None else None
            if maps is None:
                maps = kq.expert_tile_map(indices, w.shape[0], tile_rows=tr)
                if tile_maps is not None:
                    tile_maps[key] = maps
            y = kq.gather_qmm_seg(
                xf, w, s, codec, *maps, tile_rows=tr, x_rows=x_rows, out_scale=os_
            )
            return y[:, None, :]
        if x_rows is not None:
            xf = mx.take(xf, x_rows, axis=0)
        counts = np.bincount(np.array(indices), minlength=self.weight.shape[0])
        outs = []
        start = 0
        for e in np.flatnonzero(counts):
            c = int(counts[e])
            os_e = None if os_ is None else (os_ if os_.ndim == 1 else os_[int(e)])
            outs.append(
                kq.quantized_matmul(
                    xf[start : start + c],
                    w[e],
                    s,
                    codec,
                    transpose=True,
                    out_scale=os_e,
                )
            )
            start += c
        y = mx.concatenate(outs) if len(outs) > 1 else outs[0]
        return y[:, None, :]

    def _extra_repr(self):
        n, m, b = self.weight.shape
        return (
            f"num_experts={n}, output_dims={m}, bytes_per_row={b}, "
            f"kquant_type={self.kquant_type}"
        )


class KQuantMultiLinear(nn.Module):
    """Per-head batched linear backed by GGUF kquant wire bytes.

    Counterpart to mlx_lm's absorbed-MLA ``MultiLinear`` (and its affine
    ``QuantizedMultiLinear``), used by deepseek_v3-family attention for the
    ``embed_q`` / ``unembed_out`` up-projections. Each of ``num_heads`` heads has
    its own ``(output_dims, input_dims)`` weight; the GGUF stores these stacked,
    so the wire bytes arrive shaped ``(num_heads, output_dims, bytes_per_row)`` -
    identical to a SwitchLinear's expert stack, dispatched the same way through
    ``kq.gather_qmm``.

    Called in two modes (mlx_lm deepseek_v3 attention):
      * ``transpose=True``  - ``x[..., h, :, :] @ W[h].T`` (decode q_nope; and
        unembed_out always). Contracts over the quantized axis.
      * ``transpose=False`` - ``x @ W[h]`` (prefill ``embed_q(kv_latent)``),
        contracting over the *non-quantized* axis.
    In the ``transpose=False`` case ``x`` carries a singleton head axis
    (``kv_latent`` is shared across heads) which is broadcast to ``num_heads`` via
    the gather's ``lhs_indices``.
    """

    def __init__(self, input_dims: int, output_dims: int, num_heads: int, codec: str):
        super().__init__()
        gs, bits, _, _ = CODEC_GEOMETRY[codec]
        self.mode = "kquant"
        self.group_size = gs
        self.bits = bits
        self.kquant_type = codec
        self.biases = None
        self.num_heads = num_heads
        bpr = bytes_per_row(codec, input_dims)
        self.weight = mx.zeros((num_heads, output_dims, bpr), dtype=mx.uint8)
        self.scales = mx.zeros((1,), dtype=mx.uint8)
        self.freeze()

    def call_folded(self, xf, transpose: bool = True):
        """Project a pre-folded activation ``xf`` of shape ``(num_heads, M, D)``
        or ``(1, M, D)`` without transposing on entry, returning
        ``(num_heads, M, out_dim)``."""
        if xf.ndim != 3:
            raise ValueError(
                f"KQuantMultiLinear.call_folded expects 3D input (H, M, D), "
                f"got shape {xf.shape}"
            )
        nh = self.num_heads
        Hx = xf.shape[0]
        if Hx != nh and Hx != 1:
            raise ValueError(
                f"KQuantMultiLinear.call_folded: head axis {Hx} is neither 1 "
                f"nor num_heads={nh} (xf.shape={xf.shape})"
            )
        cached = getattr(self, "_gather_idx_fold", None)
        if cached is not None and cached[0] == Hx:
            lhs, rhs = cached[1], cached[2]
        else:
            rhs = mx.arange(nh, dtype=mx.uint32)
            lhs = rhs if Hx == nh else mx.zeros((nh,), dtype=mx.uint32)
            mx.eval(lhs, rhs)
            self._gather_idx_fold = (Hx, lhs, rhs)
        return kq.gather_qmm(
            xf,
            self["weight"],
            self["scales"],
            self.kquant_type,
            lhs_indices=lhs,
            rhs_indices=rhs,
            transpose=transpose,
        )

    def __call__(self, x, transpose: bool = True):
        # x: (B, Hx, L, D) where Hx is num_heads (per-head activation) or 1
        # (a head-shared activation broadcast across heads, transpose=False).
        # At B > 1, fold (B, L) into M = B * L per head so each head weight
        # matrix is read once across the batch instead of B times.
        nh = self.num_heads
        B, Hx = x.shape[0], x.shape[1]
        if B > 1 and x.ndim == 4:
            L, D = x.shape[2], x.shape[3]
            if Hx == nh:
                xf = mx.contiguous(x.transpose(1, 0, 2, 3)).reshape(nh, B * L, D)
            elif Hx == 1:
                xf = mx.contiguous(x).reshape(1, B * L, D)
            else:
                raise ValueError(
                    f"KQuantMultiLinear: head axis {Hx} is neither 1 nor "
                    f"num_heads={nh} (x.shape={x.shape})"
                )
            out = self.call_folded(xf, transpose=transpose)
            return out.reshape(nh, B, L, out.shape[-1]).transpose(1, 0, 2, 3)

        # The gather index arrays depend only on (B, Hx); memoize them so a
        # decode loop reuses one constant pair instead of rebuilding
        # arange/broadcast graph nodes every layer every token (underscored
        # attr: excluded from Module parameters).
        cached = getattr(self, "_gather_idx", None)
        if cached is not None and cached[0] == (B, Hx):
            lhs, rhs = cached[1], cached[2]
        else:
            rhs = mx.broadcast_to(
                mx.arange(nh, dtype=mx.uint32).reshape(1, nh), (B, nh)
            )
            if Hx == nh:
                lhs = mx.arange(B * nh, dtype=mx.uint32).reshape(B, nh)
            elif Hx == 1:
                lhs = mx.broadcast_to(
                    mx.arange(B, dtype=mx.uint32).reshape(B, 1), (B, nh)
                )
            else:
                raise ValueError(
                    f"KQuantMultiLinear: head axis {Hx} is neither 1 nor "
                    f"num_heads={nh} (x.shape={x.shape})"
                )
            mx.eval(lhs, rhs)
            self._gather_idx = ((B, Hx), lhs, rhs)
        return kq.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.kquant_type,
            lhs_indices=lhs,
            rhs_indices=rhs,
            transpose=transpose,
        )

    def _extra_repr(self):
        nh, out_dims, bpr = self.weight.shape
        return (
            f"num_heads={nh}, output_dims={out_dims}, "
            f"bytes_per_row={bpr}, kquant_type={self.kquant_type}"
        )


# Re-exported here (after the classes are defined) so callers have a single
# public import site, e.g. ``from mlx_kquant.nn import install_kquant_modules``.
from ._install import install_kquant_modules  # noqa: E402

__all__ = [
    "KQuantEmbedding",
    "KQuantLinear",
    "KQuantMultiLinear",
    "KQuantSwitchLinear",
    "install_kquant_modules",
]
