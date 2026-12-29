#include <array>
#include <cstring>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "kquant.h"
#include "kquant_codec.h"
#include "kquant_cpu_neon.h"
#include "kquant_gguf.h"
#include "kquant_internal.h"
#include "mlx/version.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// Convert a decoded GGUF metadata value to a Python object: scalars to
// int/float/bool/str, arrays to lists, monostate to None.
nb::object meta_to_py(const mlx_kquant::GgufMetaValue& v) {
  return std::visit(
      [](auto&& x) -> nb::object {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return nb::none();
        } else {
          return nb::cast(x);
        }
      },
      v);
}

// Map a KVarN tile-orientation string to the vside flag.
bool kvarn_kind_is_v(const std::string& kind, const char* op) {
  if (kind == "v") {
    return true;
  }
  if (kind == "k") {
    return false;
  }
  throw std::invalid_argument(
      std::string("[mlx_kquant.") + op +
      "] kind must be \"k\" or \"v\", got \"" + kind + "\".");
}

struct PyBufferGuard {
  Py_buffer view{};
  bool acquired{false};

  explicit PyBufferGuard(PyObject* obj) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) {
      throw nb::python_error();
    }
    acquired = true;
  }
  ~PyBufferGuard() {
    if (acquired) {
      PyBuffer_Release(&view);
    }
  }
  PyBufferGuard(const PyBufferGuard&) = delete;
  PyBufferGuard& operator=(const PyBufferGuard&) = delete;
};

std::array<uint8_t, 16>
bytes_to_hash16(const nb::bytes& b, const char* op, const char* field) {
  if (b.size() != 16) {
    throw std::invalid_argument(
        std::string("[mlx_kquant.") + op + "] " + field +
        " must be 16 bytes, got " + std::to_string(b.size()) + ".");
  }
  std::array<uint8_t, 16> out{};
  std::memcpy(out.data(), b.data(), 16);
  return out;
}

} // namespace

static std::vector<std::shared_ptr<const mlx_kquant::FusedTape>>&
kq_fused_table() {
  static std::vector<std::shared_ptr<const mlx_kquant::FusedTape>> tab;
  return tab;
}

static std::vector<std::shared_ptr<mlx_kquant::FusedBinding>>&
kq_binding_table() {
  static std::vector<std::shared_ptr<mlx_kquant::FusedBinding>> tab;
  return tab;
}

static std::vector<std::shared_ptr<mlx_kquant::BoundSession>>&
kq_session_table() {
  static std::vector<std::shared_ptr<mlx_kquant::BoundSession>> table;
  return table;
}

NB_MODULE(_ext, m) {
  m.doc() =
      "mlx-kquant: standalone GGUF K-quant ops for MLX (custom Metal kernels).";

  // --- toolchain self-checks ---
  m.def(
      "_mlx_build_version",
      []() {
        return std::make_tuple(
            MLX_VERSION_MAJOR, MLX_VERSION_MINOR, MLX_VERSION_PATCH);
      },
      "The (major, minor, patch) of the mlx headers this extension was "
      "built against.");

  m.def(
      "codecs",
      &mlx_kquant::codec_names,
      "Return the list of supported K-quant codec names.");

  m.def(
      "metallib_dir",
      &mlx_kquant::metallib_dir,
      "Directory holding the bundled mlx_kquant.metallib.");

  m.def(
      "metallib_loads",
      &mlx_kquant::metallib_loads,
      "Load the bundled metallib via the Metal device (toolchain self-check).");

  m.def(
      "metallib_kernels",
      &mlx_kquant::metallib_kernels,
      "Sorted names of the kernels in the bundled metallib (empty on builds "
      "without Metal). Tile overrides select from these names.");

  m.def(
      "cpu_neon_available",
      &mlx_kquant::kq_cpu_neon_available,
      "True when the arm64 NEON int8 CPU GEMV kernels can run here (arm64 "
      "build with the dotprod extension, not disabled via KQ_CPU_NEON=0).");

  m.def(
      "nax_available",
      &mlx_kquant::nax_available,
      "True when the GPU supports the NAX (tensor-core) matmul kernels.");

  m.def(
      "gpu_core_count",
      &mlx_kquant::gpu_core_count,
      "GPU core count from IOKit (KQ_GPU_CORES overrides it); 0 when unknown.");

  m.def(
      "max_threadgroup_memory",
      &mlx_kquant::max_threadgroup_memory,
      "The GPU's threadgroup memory limit in bytes; 0 without Metal.");

  m.def(
      "_probe_kernels",
      &mlx_kquant::probe_kernels,
      "True in a build with the CMake option KQ_PROBE_KERNELS=ON, for the "
      "kernel name tests.");

  m.def(
      "_split_kernel_names",
      &mlx_kquant::split_kernel_names,
      "Every kernel name the split-K dispatchers can build, for the kernel "
      "name tests (empty without Metal).");

  m.def(
      "_nax_large_row",
      &mlx_kquant::nax_large_row,
      "kquant_type"_a,
      "The codec's NAX qmm_t large-M row as [bm, bn, wm, wn, swizzle_log, "
      "min_m, min_n, max_k, inherited], for the policy tests (empty without "
      "Metal).");

  m.def(
      "_alu_dequantize_row",
      &mlx_kquant::alu_dequantize_row,
      "arch"_a,
      "nax"_a,
      "kquant_type"_a,
      "M"_a,
      "N"_a,
      "K"_a,
      "The row that runs a plain transposed quantized_matmul as dequantize "
      "then the stock matmul by default, for an architecture string, NAX, "
      "codec, rows of x, N and K, as [min_m, min_k, max_k, min_n, max_n]; "
      "empty where the qmm_t kernel runs.");

  m.def(
      "_moe_c32_nx",
      &mlx_kquant::moe_c32_nx,
      "arch"_a,
      "The K-lanes per output row (8 or 16) of the c32 MoE GLU gathers "
      "for an architecture string, unless KQ_MOE_NX forces one.");

  m.def(
      "_moe_c32_on",
      &mlx_kquant::moe_c32_on,
      "arch"_a,
      "codec"_a,
      "Whether the MoE gathers of a codec take the c32 kernels at t = 1 by "
      "default for an architecture string, unless KQ_MOE_C32 forces it.");

  m.def(
      "_qmv_c32_on",
      &mlx_kquant::qmv_c32_on,
      "arch"_a,
      "codec"_a,
      "Whether the one-row quantized_matmul of a codec takes the c32 kernel "
      "by default for an architecture string, unless KQ_QMV_C32 forces it.");

  m.def(
      "_dequantize_route_takes",
      &mlx_kquant::dequantize_route_takes,
      "arch"_a,
      "nax"_a,
      "mode"_a,
      "pinned"_a,
      "kquant_type"_a,
      "M"_a,
      "N"_a,
      "K"_a,
      "Whether a plain transposed quantized_matmul on a 2-D weight on a GPU "
      "stream takes the dequantize route, for an architecture string, NAX, "
      "the KQ_DEQUANT_ROUTE mode, a pinned KQ_QMM_TILE, codec, rows of x, N "
      "and K.");

  m.def(
      "qmv_fine_max_n",
      &mlx_kquant::qmv_fine_max_n,
      "kquant_type"_a,
      "Largest N at which the single-row mat-vec takes the fine tiling for "
      "this codec on this GPU; 0 means coarse.");

  m.def(
      "nax_gather_enabled",
      &mlx_kquant::nax_gather_enabled,
      "kquant_type"_a,
      "True when gather_qmm's sorted-rhs NAX GEMM leaf can serve this codec "
      "here: NAX hardware present, the codec ships NAX kernels, and "
      "KQ_DISABLE_NAX is unset (read live). Sorted-prefill callers defer to "
      "gather_qmm when this holds.");

  m.def(
      "seg_nax_enabled",
      &mlx_kquant::seg_nax_enabled,
      "kquant_type"_a,
      "k"_a,
      "True when gather_qmm_seg runs its NAX kernel for this codec at input "
      "width k: nax_gather_enabled holds, k is a multiple of 64, and "
      "KQ_DISABLE_GATHER_SEG_NAX is unset (read once; any value sets it). "
      "KQuantSwitchLinear's sorted arm takes its rows-per-expert rule here.");

  m.def(
      "codec_has_moe_glu",
      &mlx_kquant::codec_has_moe_glu,
      "kquant_type"_a,
      "True when this codec has the fused MoE GLU/gather kernel family "
      "(kq.moe_glu_gather_kq and friends).");

  m.def(
      "moe_qf_kernels",
      &mlx_kquant::moe_qf_kernels,
      "kquant_type"_a,
      "True when the fused MoE gathers on this codec run its tuned mat-vec "
      "loops (the qf kernels) instead of the generic kernels. KQ_MOE_QF=0 "
      "or a forced KQ_MOE_NX keeps the generic kernels; both are read live "
      "once set. False on a build without Metal.");

  m.def(
      "shexp_glu_combo_has_kernel",
      &mlx_kquant::shexp_glu_combo_has_kernel,
      "kquant_type"_a,
      "shexp_gate_type"_a,
      "shexp_up_type"_a,
      "shared_slots"_a = 1,
      "True when moe_glu_gather_shexp_kq has a kernel for expert stacks in "
      "kquant_type with the shared expert's gate and up tensors in these "
      "two codecs, the shared expert shared_slots routed experts wide.");

  m.def(
      "moe_glu_pair_has_kernel",
      &mlx_kquant::moe_glu_pair_has_kernel,
      "gate_type"_a,
      "up_type"_a,
      "shexp_gate_type"_a = "",
      "shexp_up_type"_a = "",
      "shared_slots"_a = 1,
      "True when the routed GLU gathers have a kernel for a gate stack in "
      "gate_type and an up stack in up_type (up_kquant_type): "
      "moe_glu_gather_kq with no shared expert given, else "
      "moe_glu_gather_shexp_kq with the shared expert's gate and up tensors "
      "in these codecs ('' up = the gate's), shared_slots routed experts "
      "wide. One codec for gate and up answers as codec_has_moe_glu and "
      "shexp_glu_combo_has_kernel.");

  m.def(
      "shexp_mix_combo_has_kernel",
      &mlx_kquant::shexp_mix_combo_has_kernel,
      "kquant_type"_a,
      "shexp_type"_a,
      "shared_slots"_a = 1,
      "slot_width"_a = 0,
      "True when gather_qmv_mix_kq has a kernel for expert stacks in "
      "kquant_type with the shared expert's down tensor in shexp_type, the "
      "shared expert shared_slots routed experts wide. slot_width is the "
      "routed expert width; shared_slots > 1 needs it, and each shared slot "
      "must start on a whole shexp_type block.");

  m.def(
      "shexp_mix_slot_parallel",
      &mlx_kquant::shexp_mix_slot_parallel,
      "kquant_type"_a,
      "shexp_type"_a,
      "shared_slots"_a = 1,
      "slot_width"_a = 0,
      "True when gather_qmv_mix_kq runs that codec combination on its "
      "slot-parallel kernel at decode and verify widths.");

  m.def(
      "codec_has_matmul",
      [](const std::string& kquant_type) {
        const auto* codec = mlx_kquant::codec_by_name(kquant_type);
        return codec != nullptr && codec->has_matmul_kernel;
      },
      "kquant_type"_a,
      "True when this codec has matmul kernels (qmv/qmm/gather). A "
      "gather-only lookup-table codec (mxfp8) returns False: it has no "
      "matmul on any device, and the matmul ops reject it.");

  // --- ops ---
  m.def(
      "dequantize",
      &mlx_kquant::dequantize,
      "w"_a,
      "scales"_a,
      "kquant_type"_a,
      "dtype"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Dequantize GGUF K-quant wire bytes to a float array.

        Args:
            w (array): uint8 wire bytes; last dim a multiple of the codec's
                bytes_per_block.
            scales (array): vestigial placeholder (K-quant scales live inside
                ``w``); ignored by the kernel.
            kquant_type (str): codec name, e.g. ``"q4_k"``, ``"q8_0"``.
            dtype (Dtype, optional): output float dtype. Default ``float16``.
                ``mxfp8`` values can pass the float16 range (its e8m0 scales
                reach 2^127), so decode it to ``bfloat16`` or ``float32``.

        Returns:
            array: the dequantized weights.
      )");

  m.def(
      "quantized_matmul",
      &mlx_kquant::quantized_matmul,
      "x"_a,
      "w"_a,
      "scales"_a,
      "kquant_type"_a,
      "transpose"_a = true,
      nb::kw_only(),
      "lora_a"_a = nb::none(),
      "lora_b"_a = nb::none(),
      "lora_rows"_a = nb::none(),
      "lora_ids"_a = nb::none(),
      "lora_table"_a = nb::none(),
      "out_scale"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Quantized matmul: ``x @ dequant(w)`` for GGUF K-quant weights.

        Args:
            x (array): float activations.
            w (array): uint8 K-quant wire bytes (laid out [N, K] when
                transpose=True).
            scales (array): vestigial placeholder; ignored by the kernel.
            kquant_type (str): codec name, e.g. ``"q4_k"``.
            transpose (bool): whether ``w`` is transposed ([N, K]). Default True.
            lora_a (array, optional): LoRA A^T [K, r] in the activation
                dtype. With ``lora_b``, adds ``lora_rows * (x @ lora_a) @
                lora_b`` to the output inside the same op (any codec, any
                shape), instead of separate matmul and add ops.
            lora_b (array, optional): LoRA B^T [r, N] (fold the adapter
                scale in here).
            lora_rows (array, optional): float32 per-row scale [rows] over
                the flattened leading dims of ``x``; 0 skips a row.
            lora_ids (array, optional): uint32 [rows], the adapter of each
                row from a stack: ``lora_a`` [S, K, r] and ``lora_b`` [S, r,
                N]. Row i adds ``(x_i @ lora_a[e]) @ lora_b[e]`` with ``e =
                lora_ids[i]``. Every id must index the stack (or
                ``lora_table``); the kernel does not check.
            lora_table (array, optional): int32 1-D remap applied to
                ``lora_ids``: ``e = lora_table[lora_ids[i]]``, and an entry
                below 0 skips the row. Needs ``lora_ids``.
            out_scale (array, optional): float32 scale of the product, shape
                (1,) or (N,): the result is ``out_scale * (x @ dequant(w).T)``,
                with the LoRA delta added after it. nvfp4 with
                ``transpose=True`` only (the per-tensor ``.scale`` of an
                NVFP4 GGUF).

        Returns:
            array: the matmul result (x.dtype, float32 promoted to bfloat16).
      )");

  m.def(
      "quantized_matmul_qmv_bias",
      &mlx_kquant::quantized_matmul_qmv_bias,
      "x"_a,
      "w"_a,
      "scales"_a,
      "bias"_a,
      "kquant_type"_a,
      nb::kw_only(),
      "lora_a"_a = nb::none(),
      "lora_b"_a = nb::none(),
      "lora_rows"_a = nb::none(),
      "lora_ids"_a = nb::none(),
      "lora_table"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Bias-fused quantized matmul: ``x @ dequant(w) + bias`` for GGUF
        K-quant weights, fusing the add into the matmul kernel dispatch.

        Decode-only: ``x`` must carry exactly one row (``x.shape[-2] == 1``
        after flattening leading batch dims) -- raises otherwise. Only
        ``kquant_type="q8_0"`` is wired so far. ``transpose`` is always True
        (the only regime this is used for). For any other shape or codec, use
        ``quantized_matmul`` followed by a separate ``+ bias``.

        Args:
            x (array): float activations, exactly one row.
            w (array): uint8 K-quant wire bytes, laid out [N, K].
            scales (array): vestigial placeholder; ignored by the kernel.
            bias (array): 1D, length N (the output dim).
            kquant_type (str): codec name; only ``"q8_0"`` is wired so far.
            lora_a (array, optional): LoRA A^T [K, r] in the activation
                dtype. With ``lora_b``, adds ``lora_rows * (x @ lora_a) @
                lora_b`` to the output inside the same op (any codec, any
                shape), instead of separate matmul and add ops.
            lora_b (array, optional): LoRA B^T [r, N] (fold the adapter
                scale in here).
            lora_rows (array, optional): float32 per-row scale [rows] over
                the flattened leading dims of ``x``; 0 skips a row.
            lora_ids (array, optional): uint32 [rows], the adapter of each
                row from a stack: ``lora_a`` [S, K, r] and ``lora_b`` [S, r,
                N]. Row i adds ``(x_i @ lora_a[e]) @ lora_b[e]`` with ``e =
                lora_ids[i]``. Every id must index the stack (or
                ``lora_table``); the kernel does not check.
            lora_table (array, optional): int32 1-D remap applied to
                ``lora_ids``: ``e = lora_table[lora_ids[i]]``, and an entry
                below 0 skips the row. Needs ``lora_ids``.

        Returns:
            array: the matmul-plus-bias result (x.dtype, float32 promoted to
            bfloat16).
      )");

  m.def(
      "sdpa_vector",
      &mlx_kquant::sdpa_vector,
      "q"_a,
      "k"_a,
      "v"_a,
      "scale"_a,
      "causal"_a = true,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Vector scaled-dot-product attention for large head dims (256, 512) that
        stock MLX's fused vector allowlist excludes.

        Args:
            q (array): queries [B, n_q_heads, qL, D], float16/bfloat16.
            k (array): keys [B, n_kv_heads, kL, D]; head/seq strided is fine
                (read in place), D dim must be contiguous.
            v (array): values [B, n_kv_heads, kL, D].
            scale (float): query scale (typically 1/sqrt(D)).
            causal (bool): apply an offset causal mask. Default True.

        Returns:
            array: attention output [B, n_q_heads, qL, D].
      )");

  m.def(
      "sdpa_decode_gqa",
      [](mx::array q,
         mx::array k,
         mx::array v,
         float scale,
         const std::optional<mx::array>& sinks,
         int splits,
         int tile_c,
         const std::optional<mx::array>& starts,
         const std::optional<mx::array>& k_scales,
         const std::optional<mx::array>& k_biases,
         const std::optional<mx::array>& v_scales,
         const std::optional<mx::array>& v_biases,
         const std::optional<mx::array>& ends,
         bool return_lse,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_decode_gqa_lse(
              std::move(q),
              std::move(k),
              std::move(v),
              scale,
              sinks,
              splits,
              tile_c,
              starts,
              k_scales,
              k_biases,
              v_scales,
              v_biases,
              ends,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_decode_gqa(
            std::move(q),
            std::move(k),
            std::move(v),
            scale,
            sinks,
            splits,
            tile_c,
            starts,
            k_scales,
            k_biases,
            v_scales,
            v_biases,
            ends,
            s));
      },
      "q"_a,
      "k"_a,
      "v"_a,
      "scale"_a,
      "sinks"_a = nb::none(),
      "splits"_a = 0,
      "tile_c"_a = 0,
      "starts"_a = nb::none(),
      "k_scales"_a = nb::none(),
      "k_biases"_a = nb::none(),
      "v_scales"_a = nb::none(),
      "v_biases"_a = nb::none(),
      nb::kw_only(),
      "ends"_a = nb::none(),
      "return_lse"_a = false,
      "stream"_a = nb::none(),
      R"(
        Decode/verify GQA attention tuned for long KV caches: the key axis
        is split into a fixed number of coarse contiguous chunks and each
        chunk is streamed through threadgroup-staged K/V tiles shared by the
        whole GQA group, so device memory reads the KV once per kv-head. At
        qL 2..4 (speculative-verify width) every query also shares the staged
        tiles, causally clamped to its own trailing position. With `starts`,
        batch row b attends keys [starts[b], kL) -- a left-padded batched KV
        cache -- and fully padded-out key chunks are skipped, not staged.
        With k_scales/k_biases/v_scales/v_biases (all four), k and v are
        mlx affine-quantized wire (uint32, bits 8, group 64) and dequant is
        fused into the tile stage.

        Args:
            q (array): queries [B, n_q_heads, qL, D], float16/bfloat16;
                qL in 1..4, D in {64, 128, 256, 512}.
            k (array): keys [B, n_kv_heads, kL, D]; head/seq strided is fine
                (read in place), the head_dim must be contiguous.
            v (array): values [B, n_kv_heads, kL, D].
            scale (float): query scale (typically 1/sqrt(D)).
            sinks (array, optional): per-q-head attention sinks, shape
                [n_q_heads] -- an extra softmax logit with no value row.
            splits (int): key-axis split count; 0 picks the default.
            tile_c (int): staged tile height, 8/16/32; 0 (default) picks by
                head_dim (32 up to D=128, 16 at D=256, 8 at D=512), and 16
                for one query of one row of unquantized KV at D=128.
            starts (array, optional): per-batch-row key start offsets,
                int32 [B], each in [0, kL - qL]; row b attends [starts[b],
                kL). Out-of-range values read as an empty row (zero output).
            ends (array, optional): per-batch-row key ends, int32 [B]; row b
                attends [starts[b], ends[b]) with its causal block ending at
                ends[b], and kL is then only the capacity every row fits in,
                so batched rows may differ in length without
                right-justification. Values are clamped to [0, kL]; a row
                needs at least qL keys above its start, and a row with none
                reads as empty (zero output).

        Returns:
            array: attention output [B, n_q_heads, qL, D]. With
            ``return_lse=True``, a tuple ``(out, lse)`` where lse
            [B, n_q_heads, qL] float32 is the natural-log softmax
            normalizer per query row (the merge weight for combining
            attention over disjoint key regions).
      )");

  m.def(
      "sdpa_paged_rows",
      &mlx_kquant::sdpa_paged_rows,
      "q"_a,
      "k"_a,
      "v"_a,
      "scale"_a,
      "pages"_a,
      "ends"_a = nb::none(),
      "k_tail"_a = nb::none(),
      "v_tail"_a = nb::none(),
      "base_len"_a = 0,
      "splits"_a = 0,
      "page_rows"_a = 0,
      "tail_page"_a = false,
      "window"_a = -1,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "params"_a = nb::none(),
      "base_len_slot"_a = 0,
      R"(
        Paged attention for several queries with a page list each (the
        verify block of a block-sparse attention model). Query l attends
        only the key rows of the pages in pages[b, l] that lie below
        ends[b, l]. K and V are read in place, from a base and an optional
        tail segment.

        Args:
            q (array): queries [B, n_q_heads, L, D], float16/bfloat16; D
                64, 128, 256 or 512.
            k (array): keys [B, n_kv_heads, S, D].
            v (array): values [B, n_kv_heads, S, D].
            scale (float): query scale (typically 1/sqrt(D)).
            pages (array): int32 [B, L, n_pages], or
                [B, n_kv_heads, L, n_pages] for a list per kv head. A
                negative entry is skipped. A page counts once however often
                the list holds it (or holds the tail page); a list in
                ascending order is the fast case of the per-query walk.
            ends (array, optional): int32 [B, L]; query l attends key rows
                below ends[b, l]. Without it every listed row counts.
            k_tail, v_tail (array, optional): [B, n_kv_heads, T, D]. Key
                row r reads k, v when r < base_len and row r - base_len of
                the tails otherwise.
            base_len (int): first key row of the tails.
            splits (int): runs each query's page list is cut into; 0
                buckets by the listed key count.
            page_rows (int): key rows per page; 0 picks the head dim's
                tile (32 at 64/128, 16 at 256, 8 at 512). 4 is
                instantiated at head_dim 256 only.
            tail_page (bool): give each query one more page,
                ends[b, l] // page_rows: the partial page its end falls in,
                so the caller need not append it to the list.
            window (int): 0 walks every query's pages in its own
                threadgroups. n > 0 (at most 32) has each window of n
                queries walk the union of their pages once, staging a key
                tile once for all of them; at head_dim 512 the per-query
                walk runs. -1 picks by query count, and the
                KQ_PAGED_ROWS_WINDOW environment variable replaces the pick.
            params (array, optional): an evaluated int32 parameter block
                (see fuse_graph): base_len is read from
                params[base_len_slot] when the kernel is encoded. Needs the
                tails and ends.

        Returns:
            array: attention output [B, n_q_heads, L, D].
      )");

  m.def(
      "sdpa_prefill_block_sparse",
      &mlx_kquant::sdpa_prefill_block_sparse,
      "q"_a,
      "k"_a,
      "v"_a,
      "scale"_a,
      "pages"_a,
      "pmask"_a,
      "counts"_a,
      "offset"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Block-sparse FA prefill over QSA-selected 4-row key pages. Queries
        fold into windows of 4 (with the GQA group); window w walks ONLY
        pages[w, :counts[w]] through a simdgroup-matrix FA tile. A key
        counts for a query when its page's pmask bit for that query is set
        (the builder sets bits only for blocks complete at the query), or
        when it lies in the query's own incomplete tail block (causal).
        The page list must include each window's tail-span blocks.

        Args:
            q (array): queries [1, n_q_heads, L, D]; n_q_heads must be
                12 * n_kv_heads, D must be 256, L a multiple of 4.
            k (array): keys [1, n_kv_heads, S, D] (full cache view).
            v (array): values [1, n_kv_heads, S, D].
            scale (float): query scale (typically 1/sqrt(D)).
            pages (array): int32 [L / 4, max_pages] page indices per
                window, padded with -1 past counts[w].
            pmask (array): uint16 [L / 4, max_pages] membership bits
                (bit i = query i of the window selected the page).
            counts (array): int32 [L / 4] live page count per window.
            offset (int): global position of query row 0 (S - L for a
                standard prefill chunk).

        Returns:
            array: attention output [1, n_q_heads, L, D].
      )");

  m.def(
      "sdpa_prefill_window",
      &mlx_kquant::sdpa_prefill_window,
      "q"_a,
      "k"_a,
      "v"_a,
      "scale"_a,
      "window"_a,
      "sinks"_a = nb::none(),
      "starts"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Sliding-window causal prefill attention on the tensor-op units.
        The queries are the last qL of the kL key positions; query row i
        sees the keys at positions p with p <= i + kL - qL and
        p > i + kL - qL - window. Only the key blocks inside each query
        block's window are read, where a dense masked attention reads every
        block up to the diagonal. Needs a NAX GPU (M5 and later).

        Args:
            q (array): queries [B, n_q_heads, qL, D], float16/bfloat16,
                D in {64, 128, 256}. Batch, head and row strided is fine;
                the head_dim must be contiguous.
            k (array): keys [B, n_kv_heads, kL, D] in position order, kL
                >= qL; n_kv_heads must divide n_q_heads.
            v (array): values [B, n_kv_heads, kL, D].
            scale (float): query scale (typically 1/sqrt(D)).
            window (int): keys each query sees, itself included; >= 1.
            sinks (array, optional): per-q-head attention sinks, shape
                [n_q_heads]; an extra softmax logit with no value row.
            starts (array, optional): int32 [B]; batch row b skips the keys
                below starts[b] (a left-padded batch), clamped to [0, kL].
                A query row below its start reads zeros.

        Returns:
            array: attention output [B, n_q_heads, qL, D].
      )");

  m.def(
      "sdpa_qk8_inputs",
      &mlx_kquant::sdpa_qk8_inputs,
      "q"_a,
      "k"_a,
      "scale"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Quantizes q and k to the int8 operands of sdpa_qk8. Each row of
        q * scale becomes 128 int8 codes and a float32 scale, max |x| / 127,
        with codes rounded to nearest. Each row of k minus k's mean over its
        kL rows becomes codes and a scale the same way; the shift leaves the
        softmax unchanged. The mean is taken in bfloat16, whose rounding
        depends on k's layout, so k8 and k_scale repeat their bits only for
        the same layout of k. Runs on any Metal GPU.

        Args:
            q (array): queries [B, n_q_heads, qL, 128], bfloat16. Batch,
                head and row strided is fine.
            k (array): keys [B, n_kv_heads, kL, 128], bfloat16;
                n_kv_heads must divide n_q_heads.
            scale (float): query scale (typically 1/sqrt(128)), finite.

        Returns:
            tuple(array, array, array, array): q8 int8 [B, n_q_heads, qL,
            128], q_scale float32 [B, n_q_heads, qL], k8 int8 [B,
            n_kv_heads, kL, 128] and k_scale float32 [B, n_kv_heads, kL].
      )");

  m.def(
      "sdpa_qk8",
      &mlx_kquant::sdpa_qk8,
      "q8"_a,
      "q_scale"_a,
      "k8"_a,
      "k_scale"_a,
      "v"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Attention with int8 Q K^T and bfloat16 P V on the tensor-op units,
        without a mask: softmax(Q K^T) V with Q and K the dequantized
        q8 and k8 (the query scale is in q8). Lossy: the error against
        bfloat16 attention is that of the int8 rows. A call on a slice of
        the query rows returns the bits of those rows of the whole call,
        so the rows can run in chunks with K quantized once. Needs a NAX
        GPU (M5 and later).

        Args:
            q8 (array): int8 [B, n_q_heads, qL, 128] from sdpa_qk8_inputs,
                or a slice of its rows such as q8[:, :, a:b]. Batch, head
                and row strided is fine; it is read in place.
            q_scale (array): float32 [B, n_q_heads, qL], sliced as q8,
                positive as sdpa_qk8_inputs returns it. Strided is fine;
                it is copied when not row-major.
            k8 (array): int8 [B, n_kv_heads, kL, 128], strided as q8.
            k_scale (array): float32 [B, n_kv_heads, kL], as q_scale.
            v (array): values [B, n_kv_heads, kL, 128], bfloat16. Batch,
                head and row strided is fine.

        Returns:
            array: attention output [B, n_q_heads, qL, 128], bfloat16,
            laid out as [B, qL, n_q_heads, 128].
      )");

  m.def(
      "int8_quantize_rows",
      &mlx_kquant::int8_quantize_rows,
      "x"_a,
      nb::kw_only(),
      "group_size"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Quantizes the rows of x to int8 codes and float32 scales, the
        operands of int8_matmul, for activations and weights alike. Each
        row splits into groups of group_size columns (the whole row when
        group_size is None; the last group may be short). For each group,
        m = max |x|, s = max(m / 127, FLT_MIN) (1 / 127 when m is 0), and
        codes = clamp(rint(x / s), -127, 127), ties to even. A weight
        [N, K] gives one scale per output channel, [N, 1]. x must be
        finite: an inf or NaN codes as -127 and a NaN does not reach the
        output. At most 2^27 - 8 groups a call. Runs on any Metal GPU.

        Args:
            x (array): bfloat16, float16 or float32 [..., K], K >= 1. A
                non row-major x is copied; a strided view of more than
                2^32 elements is refused at eval.
            group_size (int, optional): columns per scale, a multiple of
                32. None, or a value of at least K, means one scale a row.

        Returns:
            tuple(array, array): codes int8 of x's shape and scales
            float32 [..., G], G = ceil(K / group_size), 1 without a group.
      )");

  m.def(
      "int8_matmul",
      &mlx_kquant::int8_matmul,
      "x8"_a,
      "x_scales"_a,
      "w8"_a,
      "w_scales"_a,
      nb::kw_only(),
      "group_size"_a = nb::none(),
      "out_dtype"_a = mx::bfloat16,
      "stream"_a = nb::none(),
      R"(
        int8 x int8 matmul on the tensor-op units: y = x8 w8^T, with the
        weight laid out [N, K] as in quantized_matmul(transpose=True).
        y[r, c] = sum over groups g of (sum over the group of x8[r, k]
        w8[c, k]) * x_scales[r, g], times w_scales[c]: each group's sum is
        exact in int32 (groups, or K without one, of at most 133120
        columns) and the sum over groups is float32, in group order.
        Without a group, y[r, c] = acc * x_scales[r, 0] * w_scales[c].
        Lossy against the float product: the error is that of the int8
        codes. A call on a slice of the rows returns the bits of those
        rows of the whole call. Inference only. Needs a NAX GPU (M5 and
        later).

        Args:
            x8 (array): int8 [..., K] from int8_quantize_rows, K a
                multiple of 32, or a slice of its rows. Codes of x8 and
                w8 must lie in [-127, 127], as int8_quantize_rows makes
                them; a -128 can wrap the int32 sum of a long group.
            x_scales (array): float32 [..., G], the scales of x8 for the
                same group_size, sliced as x8.
            w8 (array): int8 [N, K], one output channel a row, N at most
                2^29 - 128.
            w_scales (array): float32 [N].
            group_size (int, optional): the group_size x8 was quantized
                with, a multiple of 32; None for one scale a row.
            out_dtype (Dtype): bfloat16 (default), float16 or float32.

        Returns:
            array: [..., N] in out_dtype, row-major.
      )");

  m.def(
      "planar_int8_dequantize",
      &mlx_kquant::planar_int8_dequantize,
      "w8"_a,
      "w_scales"_a,
      nb::kw_only(),
      "dtype"_a = mx::bfloat16,
      "stream"_a = nb::none(),
      R"(
        Dequantize planar int8 weights w8 [..., K] using per-channel
        w_scales [...] or grouped w_scales [..., G] (K divisible by G).
        Runs on any Metal GPU and the CPU.

        Args:
            w8 (array): int8 [..., K], K >= 1.
            w_scales (array): float32, float16 or bfloat16 scales.
            dtype (Dtype): output dtype (bfloat16, float16 or float32).

        Returns:
            array: dequantized weights with w8's shape and dtype.
      )");

  m.def(
      "planar_int8_matmul",
      &mlx_kquant::planar_int8_matmul,
      "x"_a,
      "w8"_a,
      "w_scales"_a,
      nb::kw_only(),
      "mode"_a = "auto",
      "stream"_a = nb::none(),
      "relu2_limit"_a = nb::none(),
      R"(
        Dense matmul y = x @ dequant(w8, w_scales)^T for planar int8
        weights w8 [N, K] with per-channel [N] or grouped [N, G] scales.
        On NAX GPUs routes M=1 to split-K mat-vec, small M to native
        mixed-dtype NAX rows, and larger M to dynamic int8 W8A8 NAX GEMM.
        Runs on non-NAX GPUs and the CPU.

        Args:
            x (array): [..., K], bfloat16, float16 or float32.
            w8 (array): int8 [N, K], K a positive multiple of 32.
            w_scales (array): float32, float16 or bfloat16, shape [N] or
                [N, G] where K / G is a multiple of 32.
            mode (str): "auto", "w8a8", "w8a16" or "qmv".
            relu2_limit (float | None): optional clamped squared-ReLU epilogue
                (0 for relu(y)^2, >0 for relu(limit * tanh(y / limit))^2).

        Returns:
            array: [..., N] in x.dtype.
      )");

  m.def(
      "planar_int8_moe_glu_gather",
      &mlx_kquant::planar_int8_moe_glu_gather,
      "x"_a,
      "w_gate"_a,
      "s_gate"_a,
      "w_up"_a,
      "s_up"_a,
      "indices"_a,
      nb::kw_only(),
      "activation"_a = "silu",
      "sw_gate"_a = nb::none(),
      "ss_gate"_a = nb::none(),
      "sw_up"_a = nb::none(),
      "ss_up"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Fused MoE gate+up+activation gather for planar int8 experts,
        with optional shared expert appended as slot k. Runs on any
        Metal GPU and the CPU.

        Args:
            x (array): [T, K], bfloat16, float16 or float32.
            w_gate (array): int8 [E, N, K], K a positive multiple of 32.
            s_gate (array): [E, N] or [E, N, G] float32/float16/bfloat16.
            w_up (array): int8 [E, N, K].
            s_up (array): matching s_gate shape and dtype.
            indices (array): uint32 or int32 [T, k] expert ids.
            activation (str): "silu" or "gelu_tanh".
            sw_gate, ss_gate, sw_up, ss_up (array, optional): shared
                expert weights [N, K] and scales [N] or [N, G_s].

        Returns:
            array: [T, k, N] (or [T, k + 1, N] with shared expert) in
            x.dtype.
      )");

  m.def(
      "planar_int8_gather_qmv_mix",
      &mlx_kquant::planar_int8_gather_qmv_mix,
      "h"_a,
      "w_down"_a,
      "s_down"_a,
      "indices"_a,
      "scores"_a,
      nb::kw_only(),
      "sw_down"_a = nb::none(),
      "ss_down"_a = nb::none(),
      "shexp_pre"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Fused MoE down projection and routing score mix for planar int8
        experts, with optional shared expert or pre-computed shared
        expert residual. Runs on any Metal GPU and the CPU.

        Args:
            h (array): [T, S, K], bfloat16, float16 or float32.
            w_down (array): int8 [E, N, K], K a positive multiple of 32.
            s_down (array): [E, N] or [E, N, G] float32/float16/bfloat16.
            indices (array): uint32 or int32 [T, k] expert ids.
            scores (array): [T, k] (or [T, k + 1] with sw_down) weights.
            sw_down, ss_down (array, optional): shared expert down [N, K]
                and scales [N] or [N, G_s].
            shexp_pre (array, optional): pre-computed [T, N] shared
                expert output added in float32 before final rounding.

        Returns:
            array: [T, N] in h.dtype.
      )");

  m.def(
      "planar_int8_gather_seg",
      &mlx_kquant::planar_int8_gather_seg,
      "x"_a,
      "w8"_a,
      "w_scales"_a,
      "map"_a,
      "counts"_a,
      nb::kw_only(),
      "tile_rows"_a = 64,
      "x_rows"_a = nb::none(),
      "x8"_a = nb::none(),
      "x_scales"_a = nb::none(),
      "mode"_a = "auto",
      "stream"_a = nb::none(),
      R"(
        Segmented MoE prefill matmul for planar int8 experts using
        expert_tile_map or moe_pack_tiles outputs (map, counts). Supports
        tile_rows 16, 32 and 64, optional x_rows gather, and optional
        pre-quantized (x8, x_scales) shared across gate and up projections.
        Runs on NAX GPUs (W8A8 and W8A16), non-NAX GPUs (ALU), and the CPU.

        Args:
            x (array): [rows_x, K], bfloat16, float16 or float32.
            w8 (array): int8 [E, N, K], K a positive multiple of 32.
            w_scales (array): [E, N] or [E, N, G] float32/float16/bfloat16.
            map (array): uint32 [n_tiles, 3] from expert_tile_map or moe_pack_tiles.
            counts (array): uint32 [1] active tile count.
            tile_rows (int): 16, 32 or 64, matching the tile map.
            x_rows (array, optional): uint32/int32 [rows] row index map.
            x8 (array, optional): pre-quantized int8 activations.
            x_scales (array, optional): float32 scales for x8.
            mode (str): "auto", "w8a8" or "w8a16".

        Returns:
            array: [rows, N] in x.dtype.
      )");

  m.def(
      "planar_int8_glu_matmul",
      &mlx_kquant::planar_int8_glu_matmul,
      "x"_a,
      "w_gate"_a,
      "s_gate"_a,
      "w_up"_a,
      "s_up"_a,
      nb::kw_only(),
      "activation"_a = "silu",
      "x8"_a = nb::none(),
      "x_scales"_a = nb::none(),
      "mode"_a = "auto",
      "stream"_a = nb::none(),
      R"(
        Fused dense gate+up+activation matmul for planar int8 weights
        w_gate, w_up [N, K] with per-channel [N] or grouped [N, G] scales.
        On NAX GPUs, small-M fused W8A16 rows (M <= 128) and per-channel
        W8A8 fuse gate, up and GLU activation in one dispatch without
        materializing gate or up tensors, and accept optional pre-quantized
        (x8, x_scales). Runs on non-NAX GPUs and the CPU.

        Args:
            x (array): [..., K], bfloat16, float16 or float32.
            w_gate (array): int8 [N, K], K a positive multiple of 32.
            s_gate (array): [N] or [N, G] float32/float16/bfloat16.
            w_up (array): int8 [N, K].
            s_up (array): matching s_gate shape and dtype.
            activation (str): "silu" or "gelu_tanh".
            x8 (array, optional): pre-quantized int8 activations matching x.
            x_scales (array, optional): float32 scales for x8.
            mode (str): "auto", "w8a8", "w8a16" or "qmv".

        Returns:
            array: [..., N] in x.dtype.
      )");

  m.def(
      "planar_int8_gather_seg_glu",
      &mlx_kquant::planar_int8_gather_seg_glu,
      "x"_a,
      "w_gate"_a,
      "s_gate"_a,
      "w_up"_a,
      "s_up"_a,
      "map"_a,
      "counts"_a,
      nb::kw_only(),
      "tile_rows"_a = 64,
      "activation"_a = "silu",
      "x_rows"_a = nb::none(),
      "x8"_a = nb::none(),
      "x_scales"_a = nb::none(),
      "mode"_a = "auto",
      "stream"_a = nb::none(),
      R"(
        Fused segmented MoE prefill gate+up+activation for planar int8
        experts using expert_tile_map or moe_pack_tiles outputs (map,
        counts). On NAX GPUs, fused W8A8 (per-channel, tile_rows 16/32/64)
        and fused W8A16 (per-channel and grouped, tile_rows 16/32) fuse
        gate, up and GLU activation in one pass and gather inputs by x_rows
        in 16-byte chunks. Runs on non-NAX GPUs and the CPU.

        Args:
            x (array): [rows_x, K], bfloat16, float16 or float32.
            w_gate (array): int8 [E, N, K], K a positive multiple of 32.
            s_gate (array): [E, N] or [E, N, G] float32/float16/bfloat16.
            w_up (array): int8 [E, N, K].
            s_up (array): matching s_gate shape and dtype.
            map (array): uint32 [n_tiles, 3] from expert_tile_map or moe_pack_tiles.
            counts (array): uint32 [1] active tile count.
            tile_rows (int): 16, 32 or 64, matching the tile map.
            activation (str): "silu" or "gelu_tanh".
            x_rows (array, optional): uint32/int32 [rows] row index map.
            x8 (array, optional): pre-quantized int8 activations.
            x_scales (array, optional): float32 scales for x8.
            mode (str): "auto", "w8a8" or "w8a16".

        Returns:
            array: [rows, N] in x.dtype.
      )");

  m.def(
      "moe_pack_tiles",
      &mlx_kquant::moe_pack_tiles,
      "indices"_a,
      "n_experts"_a,
      nb::kw_only(),
      "tile_rows"_a = 16,
      "stream"_a = nb::none(),
      R"(
        Single-pass MoE routing pack for segmented kernels: counts expert
        hits, builds the (map, counts) tile table, token gather indices
        x_rows, and inverse scatter indices inv_order in one dispatch for
        n_experts <= 512 (falls back to argsort + expert_tile_map for larger
        n_experts). Runs on any Metal GPU and the CPU.

        Args:
            indices (array): 2-D uint32 or int32 [T, k] expert ids.
            n_experts (int): total expert count (positive).
            tile_rows (int): tile height, 16, 32, 64 or 128.

        Returns:
            tuple: (map uint32 [cap, 3], counts uint32 [1],
            x_rows uint32 [T * k], inv_order uint32 [T * k]).
      )");

  m.def(
      "_vsa_fixed_shapes",
      &mlx_kquant::vsa_fixed_shapes,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "The identity on x, refusing any shapeless compiled replay (for "
      "vsa_attention).");

  m.def(
      "_vsa_tile_sums",
      &mlx_kquant::vsa_tile_sums,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "The float32 sum of each 64-row tile of bfloat16 x, with the bits of "
      "MLX's float32 sum, and on the GPU no float32 copy of x (for "
      "vsa_attention).");

  m.def(
      "_vsa_gather_source",
      &mlx_kquant::vsa_gather_source,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "x, or a row-major copy of a strided x that MLX's GPU gather would read "
      "with 32-bit offsets (for vsa_attention).");

  m.def(
      "vsa_block_sparse",
      &mlx_kquant::vsa_block_sparse,
      "q"_a,
      "k"_a,
      "v"_a,
      "block_idx"_a,
      "block_num"_a,
      "variable_block_sizes"_a,
      "num_prefix_tiles"_a,
      "scale"_a,
      nb::kw_only(),
      "tile_size"_a = 64,
      "query_rows"_a = nb::none(),
      "coarse"_a = nb::none(),
      "gate"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Block-sparse attention of MiniMax-H3 video sparse attention (VSA)
        on the tensor-op units. Each video query tile attends only the key
        tiles its routing lists, and of each only the live rows, with no
        gathered copy of K and V and no dense mask. The kernel is ported
        from FastVideo's NAX VSA kernel and returns the bits of MLX's fused
        attention over the gathered key tiles with the dead rows masked.
        Needs a NAX GPU (M5 and later). A CPU stream or another GPU raises.
        A function compiled with shapeless=True raises ValueError when it
        is called at input shapes other than those of its trace. Compile
        such a function with fixed shapes.

        Args:
            q (array): tiled queries [S_pad, heads, 128], bfloat16, with
                S_pad = len(variable_block_sizes) * tile_size.
            k (array): tiled keys, the shape and dtype of q.
            v (array): tiled values, the shape and dtype of q.
            block_idx (array): integer [heads, video tiles, k], the key
                tile indices each video query tile reads, prefix tiles
                included. An index outside [0, tiles) is skipped.
            block_num (array): integer [heads, video tiles], how many
                entries of each block_idx list are live (clamped to k).
            variable_block_sizes (array): integer [tiles], the live rows
                of each tile, at most tile_size. The pad slots after them
                are never read.
            num_prefix_tiles (int): the leading tiles that are the dense
                prefix. Their query rows are not computed here.
            scale (float): query scale (typically 1/sqrt(128)).
            tile_size (int): rows per tile, 64.
            query_rows (int, optional): query rows per threadgroup, 16,
                32 or 64. By default 32 below 70 video tiles and 64 from
                70, the faster of the two on M5 Max.
            coarse (array, optional): float32 [heads, tiles, 128], the
                pooled-compression output of each tile, given with gate.
            gate (array, optional): the tiled gate, the shape and dtype of
                q. Each live video query row adds
                bf16(coarse[h, tile] * gate[row]) to its bfloat16 output:
                the attention output and the product are each rounded to
                bfloat16, then summed, as the unfused MLX ops round them.

        Returns:
            array: [S_pad, heads, 128] bfloat16. The live rows of the video
            query tiles hold the attention output, plus the gate term when
            gate is given. Prefix rows and pad rows are zero, and so are
            the rows of a tile with no live key tile when no gate is given.
      )");

  m.def(
      "sdpa_fa_verify",
      [](mx::array q,
         mx::array k,
         mx::array v,
         float scale,
         int q_len,
         int splits,
         const std::optional<mx::array>& starts,
         const std::optional<mx::array>& ends,
         int window,
         bool return_lse,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_fa_verify_lse(
              std::move(q),
              std::move(k),
              std::move(v),
              scale,
              q_len,
              splits,
              starts,
              ends,
              window,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_fa_verify(
            std::move(q),
            std::move(k),
            std::move(v),
            scale,
            q_len,
            splits,
            starts,
            ends,
            window,
            s));
      },
      "q"_a,
      "k"_a,
      "v"_a,
      "scale"_a,
      "q_len"_a,
      "splits"_a = 0,
      nb::kw_only(),
      "starts"_a = nb::none(),
      "ends"_a = nb::none(),
      "window"_a = 0,
      "return_lse"_a = false,
      "stream"_a = nb::none(),
      R"(
        Speculative-verify attention on the GPU matrix units for a GQA-folded
        query tile. Fold the GQA group into the query rows first:
        q [B, Hq, q_len, D] reshaped to [B, Hkv * q_chunks, n_rows, D] with
        kv-major heads, and pass the original q_len so folded row r is causally
        clamped to key <= kL - q_len + (r % q_len). Each tile streams each
        contiguous KV split once, computing S = Q @ K^T and O += P @ V on
        NAX or simdgroup_matrix with float32 accumulators and a per-row online
        softmax; per-split partials are merged by the same reduction pass as
        ``sdpa_decode_gqa``.

        Args:
            q (array): folded queries [B, n_kv_heads * q_chunks, n_rows, D],
                float16/bfloat16; D = 64, 128, 256 or 512; n_rows is a multiple
                of q_len and <= 64 except <= 32 at D=512. Each contiguous block
                of q_chunks head groups shares one KV head.
            k (array): keys [B, n_kv_heads, kL, D]; head/seq strided is fine
                (read in place), the head_dim must be contiguous.
            v (array): values [B, n_kv_heads, kL, D].
            scale (float): query scale (typically 1/sqrt(D)).
            q_len (int): pre-fold query length (1..max_rows); sets each folded
                row's causal clamp. q_len 1 is plain GQA decode on the
                matrix units (every folded row attends the full KV).
            splits (int): key-axis split count; 0 picks the default.
            starts (array, optional): int32 [B]; row b's keys begin at
                starts[b]. Head dim 64 to 256.
            ends (array, optional): int32 [B]; row b's keys end below ends[b]
                (clamped to kL) and the causal clamp ends there, so folded
                row r attends up to ends[b] - q_len + (r % q_len). kL is
                then only the capacity. Both bounds stay on the GPU, so a
                window whose place is still being computed reads the cache
                in place. Head dim 64 to 256.
            window (int): optional causal sliding window (> 0). Folded row r
                with causal clamp lim attends keys in
                [max(start, lim - window + 1), lim]. 0 leaves the lower
                bound at start. Head dim 64 to 256.

        Returns:
            array: attention output [B, n_kv_heads * q_chunks, n_rows, D]. With
            ``return_lse=True``, a tuple ``(out, lse)`` where lse
            [B, n_kv_heads * q_chunks, n_rows] float32 is the natural-log
            softmax normalizer per folded row (cascade merge weight).
      )");

  m.def(
      "sdpa_fa_indexed",
      &mlx_kquant::sdpa_fa_indexed,
      "q"_a,
      "kv"_a,
      "idx"_a,
      "scale"_a,
      "splits"_a = 0,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Index-gathered attention over a shared K/V latent, for an absorbed
        MLA decode step with a sparse key selection. Query j of q
        [1, Hq, Q, 512] attends the rows of kv [1, 1, N, 512] listed in
        idx[j, :] (int32 [Q, M]; a negative or out-of-range entry is a
        padded slot). K and V are the one latent array. Each 32-head strip
        of a query reads every listed row once straight from the latent, so
        the gather into a contiguous copy and the materialized softmax both
        disappear. Tensor-op GPUs run a NAX tile kernel; other GPUs run the
        head_dim-512 simdgroup tile of sdpa_fa_verify, whose result matches
        sdpa_fa_verify over the gathered rows bit for bit when the list has
        no padded slots (KQ_SDPA_IDX_NAX=0 forces that kernel anywhere).
        Returns [1, Hq, Q, 512] in the query dtype. `splits` 0 picks the
        default. Metal-only.
      )");

  m.def(
      "moe_store_supported",
      &mlx_kquant::moe_store_supported,
      "kquant_type"_a,
      "shexp_kquant_type"_a = "",
      R"(
        True when the expert store ops (moe_store_pack, moe_store_glu,
        moe_store_down) have kernels for the codec pair on this device.
      )");
  m.def(
      "moe_store_pack",
      [](mx::array w,
         const std::string& kquant_type,
         int in_features,
         mx::array experts) {
        return mlx_kquant::moe_store_pack(
            std::move(w), kquant_type, in_features, std::move(experts));
      },
      "w"_a,
      "kquant_type"_a,
      "in_features"_a,
      "experts"_a,
      R"(
        Store planes of the listed experts of a K-quant expert stack.

        A store holds the bytes of the experts' GGUF blocks unchanged, with
        the 64 output columns of a tile side by side at each step. q5_0,
        iq4_nl, iq3_xxs and iq4_xs keep each block field in a plane of its
        own; the other store codecs keep whole blocks in one plane.
        moe_store_supported says which codecs have a store. experts[i]
        takes slot i.

        Args:
            w (array): [E, N, row bytes] uint8, N a multiple of 64.
            kquant_type (str): a store codec, such as q5_0 or q4_k.
            in_features (int): K, the inputs of a weight row.
            experts (array): [count] expert ids.

        Returns:
            list[array]: the codec's planes, uint8, 1-D: 2 or 3 for the
            four field formats, 1 for the others.
      )");
  m.def(
      "moe_store_glu",
      [](mx::array x,
         mx::array gate_w,
         mx::array up_w,
         mx::array shexp_gate_w,
         mx::array shexp_up_w,
         const std::string& kquant_type,
         mx::array indices,
         mx::array slots,
         std::vector<mx::array> gate_planes,
         std::vector<mx::array> up_planes,
         const std::string& shexp_kquant_type) {
        return mlx_kquant::moe_store_glu(
            std::move(x),
            std::move(gate_w),
            std::move(up_w),
            std::move(shexp_gate_w),
            std::move(shexp_up_w),
            kquant_type,
            std::move(indices),
            std::move(slots),
            std::move(gate_planes),
            std::move(up_planes),
            shexp_kquant_type);
      },
      "x"_a,
      "gate_w"_a,
      "up_w"_a,
      "shexp_gate_w"_a,
      "shexp_up_w"_a,
      "kquant_type"_a,
      "indices"_a,
      "slots"_a,
      "gate_planes"_a,
      "up_planes"_a,
      nb::kw_only(),
      "shexp_kquant_type"_a = "",
      R"(
        silu(gate . x) * (up . x) of the routed experts and one shared
        expert, reading routed experts from a store.

        The tile design of the fused down on the GLU: an expert with a slot
        is read from its planes, one without (slots[e] == 0x80000000) and
        the shared expert from their GGUF blocks in place. A weight is
        rounded to half before its products, so the bits differ from
        moe_glu_gather_shexp_kq's and depend on the call's width.

        Args:
            x (array): [T, K] float16 or bfloat16.
            gate_w, up_w (array): [E, N, row bytes] uint8.
            shexp_gate_w, shexp_up_w (array): [N, row bytes] uint8.
            kquant_type (str): the routed codec.
            indices (array): [T, R] expert ids.
            slots (array): [E] uint32.
            gate_planes, up_planes (list[array]): from moe_store_pack.
            shexp_kquant_type (str): the shared codec when it differs.

        Returns:
            array: [T, R + 1, N] in the x dtype.
      )");
  m.def(
      "kernel_keys",
      &mlx_kquant::kernel_keys,
      R"(
        The keys of the compute pipelines built through the kq kernel cache
        in this process, in build order. For tests and diagnostics.
      )");
  m.def(
      "moe_store_warm",
      [](const std::string& glu_type,
         const std::string& glu_shexp_type,
         const std::string& down_type,
         const std::string& down_shexp_type,
         const std::vector<mx::Dtype>& dtypes,
         int k_glu,
         int k_down) {
        nb::gil_scoped_release nogil;
        return mlx_kquant::moe_store_warm(
            glu_type,
            glu_shexp_type,
            down_type,
            down_shexp_type,
            dtypes,
            k_glu,
            k_down);
      },
      "glu_type"_a,
      "glu_shexp_type"_a,
      "down_type"_a,
      "down_shexp_type"_a,
      "dtypes"_a,
      nb::kw_only(),
      "k_glu"_a,
      "k_down"_a,
      R"(
        Build the compute pipelines the store ops of one block reach, ahead
        of their first call: moe_store_glu and moe_store_down for the codec
        and shared expert codec pairs, and moe_store_seg where it has a
        kernel, for each x dtype in dtypes. Evaluates nothing and releases
        the GIL, so it can run on a thread beside a load.

        Returns:
            int: the pipelines fetched (built now or already built).
      )");
  m.def(
      "moe_store_seg_supported",
      &mlx_kquant::moe_store_seg_supported,
      "kquant_type"_a,
      "in_features"_a,
      R"(
        True when moe_store_seg has a kernel for the codec at in_features
        inputs a row on this device.
      )");
  m.def(
      "moe_store_seg",
      [](mx::array x,
         std::vector<mx::array> planes,
         const std::string& kquant_type,
         mx::array map,
         mx::array counts,
         int n_out,
         int tile_rows,
         std::optional<mx::array> x_rows) {
        return mlx_kquant::moe_store_seg(
            std::move(x),
            std::move(planes),
            kquant_type,
            n_out,
            std::move(map),
            std::move(counts),
            tile_rows,
            std::move(x_rows));
      },
      "x"_a,
      "planes"_a,
      "kquant_type"_a,
      "map"_a,
      "counts"_a,
      nb::kw_only(),
      "n_out"_a,
      "tile_rows"_a = 64,
      "x_rows"_a = nb::none(),
      R"(
        The wide-row expert product on a store: gather_qmm_seg with the
        weights read from store planes. Row i of the output is
        W[slot of row i] . x[row i], rows sorted by slot. Same bits as
        gather_qmm_seg's tensor-op kernel on the experts' GGUF blocks.

        Args:
            x (array): [rows, K] float16 or bfloat16, sorted by slot; with
                x_rows, the unsorted rows.
            planes (list[array]): from moe_store_pack.
            kquant_type (str): the codec (moe_store_seg_supported).
            map, counts (array): expert_tile_map's of the sorted slot ids.
            n_out (int): N, the outputs of a weight row.
            tile_rows (int): 64 or 128, as the map was built.
            x_rows (array): [rows] integers, row i reads x[x_rows[i]].

        Returns:
            array: [rows, N] in the x dtype.
      )");
  m.def(
      "moe_store_seg_pair",
      [](mx::array x,
         std::vector<mx::array> gate_planes,
         std::vector<mx::array> up_planes,
         const std::string& kquant_type,
         mx::array map,
         mx::array counts,
         int n_out,
         int tile_rows,
         std::optional<mx::array> x_rows,
         bool fused) {
        return mlx_kquant::moe_store_seg_pair(
            std::move(x),
            std::move(gate_planes),
            std::move(up_planes),
            kquant_type,
            n_out,
            std::move(map),
            std::move(counts),
            tile_rows,
            std::move(x_rows),
            fused);
      },
      "x"_a,
      "gate_planes"_a,
      "up_planes"_a,
      "kquant_type"_a,
      "map"_a,
      "counts"_a,
      nb::kw_only(),
      "n_out"_a,
      "tile_rows"_a = 64,
      "x_rows"_a = nb::none(),
      "fused"_a = false,
      R"(
        The gate and up products of one wide expert pass in one kernel:
        moe_store_seg on the gate planes and on the up planes, each with the
        bits of its own call, or with fused=True silu(gate) * up as MLX's
        SwiGLU rounds it.

        Returns:
            list[array]: [gate, up], or [h] with fused=True, each [rows, N].
      )");
  m.def(
      "moe_store_down",
      [](mx::array x,
         mx::array w,
         mx::array shexp_w,
         const std::string& kquant_type,
         mx::array indices,
         mx::array scores,
         mx::array slots,
         std::vector<mx::array> planes,
         const std::string& shexp_kquant_type) {
        return mlx_kquant::moe_store_down(
            std::move(x),
            std::move(w),
            std::move(shexp_w),
            kquant_type,
            std::move(indices),
            std::move(scores),
            std::move(slots),
            std::move(planes),
            shexp_kquant_type);
      },
      "x"_a,
      "w"_a,
      "shexp_w"_a,
      "kquant_type"_a,
      "indices"_a,
      "scores"_a,
      "slots"_a,
      "planes"_a,
      nb::kw_only(),
      "shexp_kquant_type"_a = "",
      R"(
        The score-mixed down of gather_qmv_mix_kq's tiled form, reading
        routed experts from a store. Same bits as that kernel at the same
        width.

        Args:
            x (array): [T, S, K] float16 or bfloat16.
            w (array): [E, N, row bytes] uint8.
            shexp_w (array): the shared down, as gather_qmv_mix_kq takes it.
            kquant_type (str): the routed codec.
            indices (array): [T, S - k] expert ids.
            scores (array): [T, S] or [T, S - k] mix weights.
            slots (array): [E] uint32.
            planes (list[array]): from moe_store_pack.
            shexp_kquant_type (str): the shared codec when it differs.

        Returns:
            array: [T, N] in the x dtype.
      )");
  m.def(
      "gather_mix",
      &mlx_kquant::gather_mix,
      "y"_a,
      "inv_order"_a,
      "scores"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused unsort and score mix for sorted-prefill MoE:
        out[t] = sum_s scores[t, s] * y[inv_order[t * k + s]] in one
        dispatch, replacing the gather back to token order, the score
        multiply and the sum over slots. f32 accumulation, one round at
        the write, on every GPU and the CPU.

        Args:
            y (array): [rows, N] expert outputs in routing-sorted row
                order (rows = T * k), float16/bfloat16, N a multiple of 4.
            inv_order (array): [T * k] sorted row of each (token, slot)
                pair, uint32 or int32 (the argsort of the sort order).
            scores (array): [T, k] routing weights; cast to fp32.

        Returns:
            array: [T, N] in the y dtype.
      )");

  m.def(
      "rmsnorm_gate",
      &mlx_kquant::rmsnorm_gate,
      "x"_a,
      "w"_a,
      "gate"_a,
      "eps"_a = 1e-6f,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused output gate of gated-delta layers: rms_norm(x, w, eps) *
        sigmoid(gate) over the last axis in one dispatch, f32 math with one
        round at the write, on every GPU and the CPU.

        Args:
            x (array): [..., D], float16/bfloat16, D 64, 128 or 256.
            w (array): [D] norm weight; cast to the x dtype.
            gate (array): same shape as x; cast to the x dtype.
            eps (float): norm epsilon.

        Returns:
            array: same shape and dtype as x.
      )");

  m.def(
      "qk_norm_rope",
      &mlx_kquant::qk_norm_rope,
      "q"_a,
      "k"_a,
      "q_w"_a,
      "k_w"_a,
      "cos"_a = nb::none(),
      "sin"_a = nb::none(),
      "eps"_a = 1e-6f,
      nb::kw_only(),
      "offsets"_a = nb::none(),
      "base"_a = 0.0f,
      "scale"_a = 1.0f,
      "apply_rope"_a = true,
      "traditional"_a = true,
      "rotary_dims"_a = 0,
      "stream"_a = nb::none(),
      R"(
        Per-head RMSNorm and optional RoPE of attention q and k in one
        dispatch: y = rms_norm(x, w, eps) over the head dim, then optionally
        interleaved (traditional=True) or split-half (traditional=False) RoPE
        over the first rotary_dims channels via cos/sin tables or directly
        from int32 offsets and rope base/scale. Outputs are written in the
        attention layout [B, H, L, D], so no transpose copy follows.
        Traditional mode runs f32 math with one round at the write;
        non-traditional mode rounds to the input dtype after rms_norm to
        match mx.fast.rms_norm followed by mx.fast.rope.

        q and k may have different head counts (GQA) and are read through
        their strides, so slices of one fused qkv output need no copy. On the
        GPU head dims 64, 96, 128 and 256 run the fused kernel; other even
        head dims and CPU streams run the same math as stock ops. The op is
        for inference. On the GPU the fused kernel has no gradient or vmap,
        and mx.grad or mx.vmap through it raises.

        Args:
            q (array): [B, L, Hq, D], float16/bfloat16, D even.
            k (array): [B, L, Hk, D], matching batch, length, head dim and dtype.
            q_w (array): [D] q norm weight, any float dtype.
            k_w (array): [D] k norm weight, any float dtype.
            cos (array, optional): [L, rotary_dims / 2] per-row cosines.
            sin (array, optional): [L, rotary_dims / 2] per-row sines.
            eps (float): norm epsilon.
            offsets (array, optional): int32 scalar, [1] or [B] starting
                positions for direct RoPE.
            base (float): RoPE theta base (required > 0 when using offsets).
            scale (float): RoPE position scale (default 1.0).
            apply_rope (bool): when False, skip rotation and run fused Q/K
                RMSNorm and layout transpose only.
            traditional (bool): True for interleaved pairs, False for
                split-half (NeoX) RoPE.
            rotary_dims (int): channels rotated (0 means full head dim D).

        Returns:
            tuple(array, array): q [B, Hq, L, D] and k [B, Hk, L, D] as
            row-contiguous arrays in the input dtype.
      )");

  m.def(
      "quantized_matmul_multi",
      &mlx_kquant::quantized_matmul_multi,
      "x"_a,
      "weights"_a,
      "kquant_type"_a,
      nb::kw_only(),
      "out_scales"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Quantized matmuls of several weights that share x:
        [x @ W_i^T for W_i in weights].

        On a NAX GPU, one dispatch per four weights computes the products
        on three fused routes: dense_rows_multi at small row counts when
        the dense-row route is selected (including nvfp4 out_scales),
        verify_nax at 2 to 8 rows where quantized_matmul would run its
        verify_nax route on the widest weight, and BK=128 prefill rows on
        q6_k above 128 rows. Each weight is read from its own buffer and
        each product is written to its own output, so the weights need no
        joining copy. On verify_nax, one split-K count covers the joint
        grid and narrower weights take the widest weight's route, so
        their outputs can differ from quantized_matmul in the last bits.
        Every other case runs quantized_matmul per weight.
        KQ_MATMUL_MULTI=0 runs quantized_matmul per weight on every call
        (read once per process unless KQ_TUNE_LIVE=1).
        mx.grad gives the gradient with respect to x; the weights are
        frozen, as in quantized_matmul.

        Args:
            x (array): [..., K], float16/bfloat16. float32 runs in bfloat16.
            weights (list[array]): 2-D uint8 wire bytes [N_i, K bytes] of
                one codec.
            kquant_type (str): the codec of every weight.
            out_scales (list, optional): one entry per weight, None or
                that weight's float32 scale of shape (1,) or (N_i,), as
                out_scale of quantized_matmul. nvfp4 only.

        Returns:
            list[array]: [..., N_i] per weight, in the dtype
            quantized_matmul gives for x.
      )");

  m.def(
      "quantized_matmul_glu",
      &mlx_kquant::quantized_matmul_glu,
      "x"_a,
      "w_gate"_a,
      "w_up"_a,
      "kquant_type"_a,
      "activation"_a = "silu",
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        GLU product of two quantized matmuls that share x:
        y = act(x @ Wg^T) * (x @ Wu^T).

        On a NAX GPU, for q4_k, q5_k and q6_k weights and for q8_0 weights
        on bfloat16, with K a multiple of the codec's K tile (64 for q8_0,
        128 for the others) and at least 1024 rows, one dispatch computes
        the product with y as its only buffer. It walks K for the gate
        weight and stores the activation of that sum in y, then walks K for
        the up weight and multiplies the stored activation into that sum at
        the final store. The sums, the activation and the product run in
        f32, with one rounding of the activation to the dtype of y and one
        of the product. A float16 store keeps a finite value in the finite
        half range, and a NaN or an infinity passes. Every other case
        builds the same product from quantized_matmul and stock ops, which
        round each matmul to the activation dtype first. mx.grad gives the
        gradient with respect to x at every row count: the gradient of the
        fused kernel runs the unfused ops. The weights are frozen, as in
        quantized_matmul. mx.jvp and mx.vmap raise at every row count.

        Args:
            x (array): [..., K], float16/bfloat16. float32 runs in bfloat16.
            w_gate (array): [N, K bytes] uint8 wire bytes, the weight under
                the activation.
            w_up (array): same shape and codec as w_gate. The two may be
                row slices of one wider weight.
            kquant_type (str): the codec of both weights.
            activation (str): "silu" or "gelu_tanh".

        Returns:
            array: [..., N] in the dtype quantized_matmul gives for x.
      )");

  m.def(
      "quantized_matmul_lora",
      [](mx::array x,
         mx::array w,
         const std::string& kquant_type,
         mx::array lora_a,
         mx::array lora_b,
         const std::optional<mx::array>& strength,
         const std::optional<std::vector<std::vector<int>>>& bands,
         mx::StreamOrDevice s) {
        std::optional<std::vector<int>> flat;
        if (bands.has_value()) {
          flat.emplace();
          for (const auto& row : *bands) {
            if (row.size() != 4) {
              throw std::invalid_argument(
                  "[mlx_kquant.quantized_matmul_lora] bands must hold rows "
                  "of (col_start, col_end, z_start, rank).");
            }
            flat->insert(flat->end(), row.begin(), row.end());
          }
        }
        return mlx_kquant::quantized_matmul_lora(
            std::move(x),
            std::move(w),
            kquant_type,
            std::move(lora_a),
            std::move(lora_b),
            strength,
            flat,
            s);
      },
      "x"_a,
      "w"_a,
      "kquant_type"_a,
      "lora_a"_a,
      "lora_b"_a,
      nb::kw_only(),
      "strength"_a = nb::none(),
      "bands"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Quantized matmul with a low-rank term:
        y = x @ W^T + (strength * (x @ A)) @ B.

        On a NAX GPU, for q4_k, q5_k, q6_k and q8_0 weights on bfloat16
        with K up to 4096 and N of at least K, with at least 4096 rows
        and at most 128 ranks per column (from 1024 rows and at every rank
        where N is at least 8192), every band starting on a multiple of 64
        columns and ending on a multiple of 32 columns or at N, at most 16
        bands and a rank of at most 256 per band (without bands, a rank of
        at most 256), stock ops compute z = strength * (x @ A) and one
        dispatch walks the rank for z and B and then K for the weight in
        the same f32 sums. y is the only
        output buffer and is rounded once, at the store. KQ_QMM_LORA=2
        runs the kernel from 1024 rows at every K and N, and 0 turns the
        kernel off. Every other case builds the same sum from
        quantized_matmul and stock ops, which round the matmul to the
        activation dtype before the add. mx.grad gives the gradient with
        respect to x, lora_a, lora_b and strength at every row count: the
        gradient of the kernel runs the unfused ops. The weight is frozen,
        as in quantized_matmul. mx.jvp and mx.vmap run with respect to
        lora_a, lora_b and strength at every row count. With respect to x
        both raise "Not implemented for KQuantMatmul" at every row count,
        since quantized_matmul has neither.

        Several adapters are one call: join their A columns and their B
        rows, and give one strength per column.

        A function compiled with shapeless=True keeps the path of its
        trace at every later shape: a trace that ran the kernel runs it
        below 1024 rows too, and the result is right there. A shapeless
        function cannot hold a call with bands that builds the unfused
        ops: that call raises ValueError.

        Args:
            x (array): [..., K], float16/bfloat16. float32 runs in bfloat16.
                Fewer than 2^31 rows.
            w (array): [N, K bytes] uint8 wire bytes. K and N below 2^25.
            kquant_type (str): the codec of w.
            lora_a (array): [K, R], any float dtype. R below 2^25.
            lora_b (array): [R, N], any float dtype.
            strength (array, optional): the scale of each column of
                x @ A, in any float dtype: a 0-D array or [1] for one
                scale, or [R] for one per column. Any other shape raises
                ValueError. A new value needs no new trace.
            bands (sequence, optional): rows of (col_start, col_end,
                z_start, rank), in column order and disjoint. The columns
                [col_start, col_end) of y take the ranks [z_start, z_start
                + rank) and that block of lora_b. A column outside every
                band takes no low-rank term. None (the default): every
                column takes every rank. An empty sequence: no column
                takes a rank, and y is quantized_matmul(x, w), bit for
                bit.

        Returns:
            array: [..., N] in the dtype quantized_matmul gives for x.
      )");

  m.def(
      "conv2d_3x3",
      &mlx_kquant::conv2d_3x3,
      "x"_a,
      "w"_a,
      nb::kw_only(),
      "bias"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        3x3 convolution, stride 1, padding 1, channels last:
        y = conv(x, w) + bias, as mx.conv2d(x, w, padding=1) + bias.

        On a NAX GPU, for bfloat16 with C a multiple of 16, from 1024
        output pixels, one dispatch computes y as an implicit GEMM: f32
        sums over the 9 taps and C channels, the bias added in f32, one
        rounding. KQ_CONV_NAX=2 runs the kernel at every pixel count, and
        0 turns it off. Every other case builds MLX's convolution on the
        flipped kernel, which takes its implicit GEMM with f32 sums and not
        its Winograd transform, then a stock add of the bias. mx.grad,
        mx.jvp and mx.vmap run on that composition.

        Args:
            x (array): [B, H, W, C], a float dtype. B H W C and B H W O
                below 2^31 for the kernel.
            w (array): [O, 3, 3, C] in any float dtype. It runs in the
                dtype of x.
            bias (array, optional): [O] in any float dtype.

        Returns:
            array: [B, H, W, O] in the dtype of x.
      )");

  m.def(
      "quantized_matmul_residual",
      &mlx_kquant::quantized_matmul_residual,
      "x"_a,
      "w"_a,
      "kquant_type"_a,
      "residual"_a,
      nb::kw_only(),
      "gate"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Quantized matmul with a residual epilogue:
        y = residual + gate * (x @ W^T).

        The residual add of a transformer block after its output
        projection, with the gate of an adaptive norm where the block has
        one. On a NAX GPU, for q4_k, q5_k, q6_k and q8_0 weights on
        bfloat16, from 1024 rows, one dispatch walks K into f32 sums and
        stores residual + gate * sum, rounded once: the product is never
        written. KQ_QMM_RESID=2 runs the kernel at every row count, and 0
        turns it off. Every other case builds the same sum from
        quantized_matmul and stock ops, which round the product and the
        gated product to the output dtype before the add. mx.grad gives
        the gradient with respect to x, residual and gate: the gradient of
        the kernel runs the unfused ops. The weight is frozen, as in
        quantized_matmul. mx.jvp and mx.vmap run with respect to residual
        and gate. With respect to x both raise "Not implemented for
        KQuantMatmul", since quantized_matmul has neither.

        Args:
            x (array): [..., K], float16/bfloat16. float32 runs in bfloat16.
                Fewer than 2^31 rows.
            w (array): [N, K bytes] uint8 wire bytes. K and N below 2^25.
            kquant_type (str): the codec of w.
            residual (array): the output shape, x's shape with N last, in
                any float dtype. It runs in the output dtype.
            gate (array, optional): [N], or x's batch dims, then 1, then N
                (one row per batch), in any float dtype. It runs in the
                output dtype. None (the default): y = residual + x @ W^T.

        Returns:
            array: [..., N] in the dtype quantized_matmul gives for x.
      )");

  m.def(
      "quantized_matmul_rms_norm",
      &mlx_kquant::quantized_matmul_rms_norm,
      "x"_a,
      "w"_a,
      "scales"_a,
      "kquant_type"_a,
      "norm_weight"_a,
      "eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Quantized matmul with an RMSNorm epilogue:
        y = rms_norm(x @ W^T, norm_weight, eps).

        A low-rank projection and the norm on its output, as an MLA query
        path has them. For a q8_0 weight, 1 to 8 rows of a float16 or
        bfloat16 x, norm_weight in x's dtype, K a multiple of 256 and N even
        and at most 4096, on a GPU where quantized_matmul takes the split-K
        mat-vec (one row) or the row-class kernel with no K split (4 rows;
        KQ_QMV_NORM_M, a comma list of row counts 2 to 8, names others),
        one dispatch computes the product and the norm, with the bits of
        quantized_matmul then mx.fast.rms_norm. KQ_QMV_NORM=0 turns the
        kernels off. Every other case runs those two ops. mx.grad,
        mx.jvp and mx.vmap run on the two ops; the weight is frozen, as in
        quantized_matmul.

        Args:
            x (array): [..., K], float16/bfloat16. float32 runs in bfloat16.
            w (array): [N, K bytes] uint8 wire bytes.
            scales (array): vestigial placeholder, as quantized_matmul
                takes it; ignored by the kernel.
            kquant_type (str): the codec of w.
            norm_weight (array): [N], the norm's weight.
            eps (float): the norm's epsilon.

        Returns:
            array: [..., N] in the dtype quantized_matmul gives for x.
      )");

  m.def(
      "quantized_matmul_rms_norm_pair",
      &mlx_kquant::quantized_matmul_rms_norm_pair,
      "x"_a,
      "w"_a,
      "scales"_a,
      "kquant_type"_a,
      "norm_weight"_a,
      "eps"_a,
      "w2"_a,
      "scales2"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Two projections of one x, the first with an RMSNorm epilogue:
        [rms_norm(x @ W^T, norm_weight, eps), x @ W2^T].

        An MLA attention's query and key-value low-rank projections on
        their shared input. For q8_0 weights, 1 to 8 rows of a float16 or
        bfloat16 x, norm_weight in x's dtype, K a multiple of 256, both N
        even and the first at most 4096, where each weight alone takes the
        split-K mat-vec, one dispatch computes both, with the bits of
        quantized_matmul_rms_norm and quantized_matmul.
        KQ_QMV_NORM_PAIR=0 turns the kernel off; 1 takes it whatever route
        each weight takes alone. KQ_QMV_NORM_PAIR_M, a comma list of row
        counts 1 to 8, names the rows of x it takes (unset: 1). Every
        other case builds those two ops.
        mx.grad, mx.jvp and mx.vmap run on the two ops; the weights are
        frozen, as in quantized_matmul.

        Args:
            x (array): [..., K], float16/bfloat16.
            w (array): [N, K bytes] uint8 wire bytes, the normed projection.
            scales (array): vestigial placeholder; ignored by the kernel.
            kquant_type (str): the codec of w and w2.
            norm_weight (array): [N], the norm's weight.
            eps (float): the norm's epsilon.
            w2 (array): [N2, K bytes] uint8 wire bytes.
            scales2 (array): vestigial placeholder; ignored by the kernel.

        Returns:
            list[array]: [..., N] and [..., N2].
      )");

  m.def(
      "kda_conv",
      &mlx_kquant::kda_conv,
      "x"_a,
      "state"_a,
      "w"_a,
      "head_dim"_a,
      "scale"_a = 0.0f,
      "eps"_a = 1e-6f,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused causal short convolution for gated-delta prefill (KDA, GDN):
        y[t] = silu(sum_j w[:, j] * in[t - K + 1 + j]) with in = [state; x],
        then with scale != 0 an l2 norm over each head_dim-channel head
        with the scale folded in (scale * rms_norm(y, eps)). One dispatch
        replaces the concat, conv1d, silu, rms_norm and multiply, with all
        math in f32 and one round at the write, on every GPU and the CPU.

        Args:
            x (array): [B, T, C], float16/bfloat16.
            state (array): [B, K - 1, C] carried rows (zeros for a fresh
                sequence); cast to the x dtype.
            w (array): [C, K] or [C, K, 1] depthwise taps (the nn.Conv1d
                weight layout), K from 2 to 8; cast to the x dtype.
            head_dim (int): norm group width, 64, 128 or 256; C must be a
                multiple of it.
            scale (float): folded norm scale; 0 skips the norm.
            eps (float): norm epsilon.

        Returns:
            tuple: (y [B, T, C], state_out [B, K - 1, C]), the last K - 1
            rows of [state; x] for the next call.
      )");

  m.def(
      "_kda_pad_chunks",
      &mlx_kquant::kda_pad_chunks,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "x [B, T, ...] with axis 1 zero-padded to whole 32-token chunks, as "
      "kda_chunk pads its inputs.");

  m.def(
      "kda_chunk_gated",
      &mlx_kquant::kda_chunk_gated,
      "q"_a,
      "k"_a,
      "v"_a,
      "a"_a,
      "a_scale"_a,
      "dt_bias"_a,
      "beta"_a,
      "state"_a,
      "lb"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        kda_chunk with the decay formed inside the kernel:
        log_g = lb * sigmoid(a_scale[h] * (a + dt_bias[h, d])) per token and
        key channel (the KDA gate of Kimi Linear and GLM-5.3-Flash), so the
        fp32 gate tensor is never written.

        Args:
            q, k, v (array): [B, T, H, 128], one float dtype.
            a (array): [B, T, H, 128] gate pre-activation in the q dtype.
            a_scale (array): [H] per-head factor, exp(A_log); used in fp32.
            dt_bias (array): H * 128 values ([H, 128] or flat); fp32.
            beta (array): [B, T, H] write gate.
            state (array): [B, H, 128, 128] incoming state, fp32.
            lb (float): gate lower bound (log g in (lb, 0)).

        Returns:
            tuple: (o [B, T, H, 128] in the q dtype, state_out fp32), as
            kda_chunk on that log gate.
      )");

  m.def(
      "kda_chunk",
      &mlx_kquant::kda_chunk,
      "q"_a,
      "k"_a,
      "v"_a,
      "log_g"_a,
      "beta"_a,
      "state"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Chunked KDA prefill: the per-key-channel gated delta rule
        S_t = S_{t-1} diag(g_t) + beta_t (v_t - S_{t-1} diag(g_t) k_t) k_t^T,
        o_t = S_t q_t, over a whole sequence. q, k, v are [B, T, H, 128]
        (float16, bfloat16 or float32, one dtype), log_g [B, T, H, 128] the
        per-channel log decay (log g_t, at most 0), beta [B, T, H] and
        state [B, H, 128, 128] fp32 the incoming recurrent state. Returns
        (o [B, T, H, 128] in the q dtype, state_out [B, H, 128, 128] fp32).
        Tensor-op GPUs run the sequence in 32-token chunks with the state
        resident on the matrix units, one threadgroup per (batch, head);
        the products take bf16 operands with fp32 accumulation, so o and
        state_out sit within about 4e-3 relative of the token-by-token
        recurrence and the error does not grow with T. log_g must stay
        above about -5.5 per token (16 tokens of decay within fp32 range).
        The CPU path is the sequential recurrence in fp32; other GPUs raise,
        so gate the call on nax_available(). T need not be a multiple of
        32.
      )");

  m.def(
      "gdp_chunk_nax",
      &mlx_kquant::gdp_chunk_nax,
      "xq"_a,
      "xk"_a,
      "xv"_a,
      "conv_in"_a,
      "conv_w"_a,
      "alpha"_a,
      "dt_bias"_a,
      "ssm_a"_a,
      "b_logit"_a,
      "gate"_a,
      "state_in"_a,
      "ssm_norm"_a,
      nb::kw_only(),
      "decay_min"_a = -4.0f,
      "q_scale"_a = 0.08838834764831843f,
      "l2_eps"_a = 1e-6f,
      "norm_eps"_a = 1e-6f,
      "stream"_a = nb::none(),
      R"(
        Chunkwise WY 3-Householder Gated DeltaProduct (GDP) prefill for
        DK=128, DV=64, R=3. Fuses causal conv1d + SiLU (KW=4), L2 norm,
        softplus decay and sigmoid beta, 3-step Householder WY recurrence,
        SiLU output gating, and per-head RMSNorm. On GPU, requires
        nax_available() and bfloat16/float16 activations (CPU accepts
        float16/bfloat16/float32). decay_min < 0 clamps log_g to
        [decay_min, 0]; q_scale multiplies L2-normalized q; l2_eps stabilizes
        q/k L2 normalization; norm_eps stabilizes output RMSNorm. Returns
        (y [B, T, H, 64], conv_out [B, 3, c_all], state_out [B, H, 64, 128]).
      )");

  m.def(
      "gdn_chunk",
      &mlx_kquant::gdn_chunk,
      "q"_a,
      "k"_a,
      "v"_a,
      "log_g"_a,
      "beta"_a,
      "state"_a,
      "tiled"_a = true,
      nb::kw_only(),
      "z"_a = nb::none(),
      "norm_weight"_a = nb::none(),
      "norm_eps"_a = 1e-6f,
      "stream"_a = nb::none(),
      R"(
        Chunked GDN prefill: the scalar-decay gated delta rule
        S_t = g_t S_{t-1} + beta_t (v_t - g_t S_{t-1} k_t) k_t^T, o_t = S_t q_t,
        over a sequence of arbitrary length T >= 1. q, k are [B, T, Hk, 128],
        v is [B, T, Hv, 128] (Hv a multiple of Hk, float16/bfloat16/float32),
        log_g and beta are [B, T, Hv], and state is [B, Hv, 128, 128] fp32.
        tiled=True pairs value head hv with key head hv % Hk (GGUF layout);
        tiled=False uses hv // (Hv // Hk). Optional z [B, T, Hv, 128] and
        norm_weight [128] fuse rms_norm(y, norm_weight, norm_eps) * sigmoid(z)
        into the output write. Tensor-op GPUs run 32-token chunks on NAX tiles
        without host padding; CPU runs the sequential fp32 recurrence. Other
        GPUs raise, so gate on nax_available().
      )");

  m.def(
      "gdn_chunk_gates",
      &mlx_kquant::gdn_chunk_gates,
      "q"_a,
      "k"_a,
      "v"_a,
      "ba"_a,
      "a_log"_a,
      "dt_bias"_a,
      "state"_a,
      "tiled"_a = true,
      nb::kw_only(),
      "z"_a = nb::none(),
      "norm_weight"_a = nb::none(),
      "norm_eps"_a = 1e-6f,
      "stream"_a = nb::none(),
      R"(
        gdn_chunk with log_g = -exp(a_log[hv]) * softplus(a + dt_bias[hv]) and
        beta = sigmoid(b) formed inside the kernel from joined ba [B, T, 2 * Hv]
        (b columns then a columns, matching the q dtype). Optional z and
        norm_weight fuse rms_norm(y, norm_weight, norm_eps) * sigmoid(z) into
        Stage 3.
      )");

  m.def(
      "gdn_decode_slotted",
      &mlx_kquant::gdn_decode_slotted,
      "conv_in"_a,
      "conv_out_buf"_a,
      "qkv"_a,
      "conv_weight"_a,
      "a"_a,
      "b"_a,
      "a_log"_a,
      "dt_bias"_a,
      "state_pool"_a,
      "z"_a,
      "norm_weight"_a,
      "slots"_a,
      "ba_in"_a,
      "x_in"_a,
      "Hk"_a,
      "Hv"_a,
      "Dk"_a,
      "Dv"_a,
      "K_size"_a,
      "sg"_a,
      "ng"_a,
      nb::kw_only(),
      "tiled"_a = true,
      "gate_sigmoid"_a = false,
      "qkvz_packed"_a = false,
      "ba_fold"_a = 0,
      "norm_eps"_a = 1e-6f,
      "state_out_buf"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Slotted single-token GDN decode over pooled conv and recurrent state
        buffers. Reads conv_in[slots[b]] and writes updated window into
        conv_out_buf[slots[b]] in-place; reads state_pool[slots[b]] and writes
        updated state into state_out_buf[slots[b]] (or state_pool in-place when
        state_out_buf is None). Returns (y, state_out, conv_out).
      )");

  m.def(
      "sdpa_decode_gqa_paged",
      &mlx_kquant::sdpa_decode_gqa_paged,
      "q"_a,
      "k"_a,
      "v"_a,
      "scale"_a,
      "pages"_a,
      "splits"_a = 0,
      "tile_c"_a = 0,
      "starts"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Sparse page-gather decode attention: attend ONLY the key/value
        pages listed per (batch, kv-head), walking the selected pages
        through the decode kernel instead of the full cache. The page
        unit is the head dim's staged tile height: 32 rows at head_dim
        64/128, 16 at 256, 8 at 512; tile_c=4 selects a 4-row page at
        head_dim 256 (block-sparse attention with a 4-token selection
        unit). Optional starts (int32 [B])
        restricts row b to keys [starts[b], N) for left-padded batches.

        Args:
            q (array): queries [B, n_q_heads, 1, D], float16/bfloat16.
            k (array): keys [B, n_kv_heads, S, D] (full cache view).
            v (array): values [B, n_kv_heads, S, D].
            scale (float): query scale (typically 1/sqrt(D)).
            pages (array): int32 [B, n_kv_heads, n_pages] page indices in
                [0, ceil(S / page_size)); no duplicates. The final partial
                page is tail-clamped to S automatically.
            splits (int): key-axis split count; 0 buckets by the SELECTED
                key count.
            tile_c (int): page size in rows; 0 picks the head dim's
                default. 4 is instantiated at head_dim 256 only.

        Returns:
            array: attention output [B, n_q_heads, 1, D].
      )");

  m.def(
      "sdpa_decode_gqa_cascade",
      [](mx::array q,
         mx::array k_shared,
         mx::array v_shared,
         mx::array k_priv,
         mx::array v_priv,
         float scale,
         const std::optional<mx::array>& starts,
         int splits_shared,
         int splits_priv,
         int tile_c,
         bool return_lse,
         const std::optional<mx::array>& k_shared_scales,
         const std::optional<mx::array>& k_shared_biases,
         const std::optional<mx::array>& v_shared_scales,
         const std::optional<mx::array>& v_shared_biases,
         const std::optional<mx::array>& k_priv_scales,
         const std::optional<mx::array>& k_priv_biases,
         const std::optional<mx::array>& v_priv_scales,
         const std::optional<mx::array>& v_priv_biases,
         mx::StreamOrDevice s) -> nb::object {
        auto outs = mlx_kquant::sdpa_decode_gqa_cascade(
            std::move(q),
            std::move(k_shared),
            std::move(v_shared),
            std::move(k_priv),
            std::move(v_priv),
            scale,
            starts,
            splits_shared,
            splits_priv,
            tile_c,
            return_lse,
            k_shared_scales,
            k_shared_biases,
            v_shared_scales,
            v_shared_biases,
            k_priv_scales,
            k_priv_biases,
            v_priv_scales,
            v_priv_biases,
            s);
        if (return_lse) {
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(outs[0]);
      },
      "q"_a,
      "k_shared"_a,
      "v_shared"_a,
      "k_priv"_a,
      "v_priv"_a,
      "scale"_a,
      "starts"_a = nb::none(),
      "splits_shared"_a = 0,
      "splits_priv"_a = 0,
      "tile_c"_a = 0,
      nb::kw_only(),
      "return_lse"_a = false,
      "k_shared_scales"_a = nb::none(),
      "k_shared_biases"_a = nb::none(),
      "v_shared_scales"_a = nb::none(),
      "v_shared_biases"_a = nb::none(),
      "k_priv_scales"_a = nb::none(),
      "k_priv_biases"_a = nb::none(),
      "v_priv_scales"_a = nb::none(),
      "v_priv_biases"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Fused shared-prefix (cascade) decode attention: every batch row
        attends one COMMON prefix, stored once, plus its own private
        suffix. The shared region is walked ONCE for all B*gqa query rows
        on the matrix-unit row tile; the private region runs per row (with
        optional left-pad ``starts``); both partial sets fold through a
        single merge pass. Equivalent to ``sdpa_decode_gqa`` over the
        concatenated KV, reading the prefix once instead of B times.

        Args:
            q (array): queries [B, n_q_heads, qL, D], float16/bfloat16;
                qL in [1, 8] (verify width: end-aligned causal on the
                private suffix, full shared visibility); D in
                {64, 128, 256, 512}; gqa <= 16; B*gqa*qL <= 64 (<= 32 at
                D=512); gqa*ceil(qL/2) <= 32 at qL > 1.
            k_shared (array): shared prefix keys [1, n_kv_heads, P, D].
            v_shared (array): shared prefix values [1, n_kv_heads, P, D].
            k_priv (array): private suffix keys [B, n_kv_heads, Sp, D],
                Sp >= 1.
            v_priv (array): private suffix values [B, n_kv_heads, Sp, D].
            scale (float): query scale (typically 1/sqrt(D)).
            starts (array, optional): int32 [B] per-row private-region key
                start offsets (left-padded private suffixes).
            splits_shared (int): shared-region split count; 0 = default.
            splits_priv (int): private-region split count; 0 = default.
            tile_c (int): private-pass staged tile height; 0 picks by
                head_dim.
            k_shared_scales ... v_priv_biases (array, optional): quantized
                KV (mlx affine wire, bits 8 / group 64). Pass all eight and
                both k/v slabs bind as packed uint32 words ([.., S, D/4])
                with scales/biases [.., S, D/64] in q's dtype; dequant
                happens at tile stage. Not supported at D=512.

        Returns:
            array: attention output [B, n_q_heads, 1, D]. With
            ``return_lse=True``, a tuple ``(out, lse)``.
      )");

  m.def(
      "moe_glu_gather",
      &mlx_kquant::moe_glu_gather,
      "x"_a,
      "gate_w"_a,
      "gate_scales"_a,
      "gate_bias"_a,
      "up_w"_a,
      "up_scales"_a,
      "up_bias"_a,
      "indices"_a,
      "alpha"_a = 1.702f,
      "limit"_a = 7.0f,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused MoE GLU gather on the MLX packed mxfp4 layout: gate and up
        expert matvecs (sharing each activation load), expert biases, and the
        clamped-SwiGLU epilogue
        ``(min(g, limit) * sigmoid(alpha * g)) * (clip(u, -limit, limit) + 1)``
        in one dispatch. Decode-shaped: one activation row per token, shared
        across that token's expert slots.

        Args:
            x (array): activations [T, K], float16/bfloat16.
            gate_w (array): packed gate weights uint32 [E, N, K/8].
            gate_scales (array): E8M0 group scales uint8 [E, N, K/32].
            gate_bias (array): gate biases [E, N].
            up_w / up_scales / up_bias: same layout for the up projection.
            indices (array): expert indices [T, R].
            alpha (float): sigmoid slope. Default 1.702.
            limit (float): activation clamp. Default 7.0.

        Returns:
            array: activated hidden states [T, R, N] in x.dtype.
      )");

  m.def(
      "gather_qmv_bias",
      &mlx_kquant::gather_qmv_bias,
      "x"_a,
      "w"_a,
      "scales"_a,
      "bias"_a,
      "indices"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Gathered matvec with the expert bias fused, on the MLX packed mxfp4
        layout (see moe_glu_gather). One activation row per expert slot.

        Args:
            x (array): activations [T, R, K], float16/bfloat16.
            w (array): packed weights uint32 [E, N, K/8].
            scales (array): E8M0 group scales uint8 [E, N, K/32].
            bias (array): biases [E, N].
            indices (array): expert indices [T, R].

        Returns:
            array: output [T, R, N] in x.dtype.
      )");

  m.def(
      "gather_qmv_mix_bias",
      &mlx_kquant::gather_qmv_mix_bias,
      "x"_a,
      "w"_a,
      "scales"_a,
      "bias"_a,
      "indices"_a,
      "scores"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        gather_qmv_bias with the routing mix folded in: each routed slot's
        matvec + expert bias is accumulated in f32 weighted by its score,
        replacing gather_qmv_bias + (y * scores).sum(-2).

        Args:
            x (array): activations [T, S, K], float16/bfloat16.
            w (array): packed weights uint32 [E, N, K/8].
            scales (array): E8M0 group scales uint8 [E, N, K/32].
            bias (array): biases [E, N].
            indices (array): expert indices [T, S].
            scores (array): mix weights [T, S]; cast to float32.

        Returns:
            array: mixed output [T, N] in x.dtype.
      )");

  m.def(
      "sdpa_sparse_decode",
      &mlx_kquant::sdpa_sparse_decode,
      "q"_a,
      "window"_a,
      "pool"_a,
      "idx"_a,
      "scale"_a,
      "sinks"_a = nb::none(),
      "win_mask"_a = nb::none(),
      "sel_mask"_a = nb::none(),
      "splits"_a = 0,
      nb::kw_only(),
      "pool_scales"_a = nb::none(),
      "score_tail"_a = 0,
      "rope_freqs"_a = nb::none(),
      "rope_offsets"_a = nb::none(),
      "rope_o_inv"_a = false,
      "o_groups"_a = 0,
      "o_group_first"_a = false,
      "stream"_a = nb::none(),
      R"(
        Attention over two key sources with K == V: a window read whole
        and a pool read through a per-query index list, as in the
        DeepSeek-V4 sparse attention step. The keys fan out over splits
        of threadgroups that write unnormalized f32 partials, and a merge
        renormalizes them with the per-head sink counted once; a lone
        split writes the output itself. Replaces the gather, the two score
        matmuls, the split softmax and the two value matmuls. Queries are
        a batch dimension: a decode step, or a prefill block whose queries
        share the window rows and keep their own index lists. On
        tensor-op GPUs a 512 latent with an unpacked pool runs a NAX tile
        kernel that rounds differently; KQ_SDPA_SPARSE_NAX=0 keeps the
        simdgroup kernel. A masked row counts for nothing, but outside
        the NAX kernel its values are still read and must be finite.

        Args:
            q (array): queries [B, H, L, D], float16/bfloat16; D in
                {128, 256, 512}; L <= 4096.
            window (array): [B, 1, W, D] rows every query attends.
            pool (array): [B, P, D] rows selected by ``idx``.
            idx (array): [B, L, N] int32/uint32 pool rows per query; a
                negative or out-of-range entry is skipped.
            scale (float): softmax scale.
            sinks (array, optional): per-head [H] extra logit in the
                softmax denominator.
            win_mask (array, optional): bool [L, W] or [B, L, W]; False
                drops the key.
            sel_mask (array, optional): bool [L, N] or [B, L, N]; False
                drops the listed row.
            splits (int): key splits, 0 = automatic (also
                KQ_SDPA_SPARSE_SPLITS).
            pool_scales (array, optional): uint8 [B, P, D / 16]; when
                given, ``pool`` is the uint8 [B, P, D / 2] code array of
                latent_fp4_pack and the rows dequantize as they stage.
            score_tail (int): 0, or 64 with D = 576: the last 64 values
                of each query and row count in the score only, as the
                rope half of an absorbed MLA key does beside its 512
                latent. Not with ``pool_scales``.
            rope_freqs (array, optional): 1-D float32 [n_pairs] interleaved
                (adjacent-pair) tail-RoPE frequencies (theta = pos / freq)
                applied to the last 2 * n_pairs channels of ``q`` on load;
                requires (D - 2 * n_pairs) >= 0 and divisible by 8. Not
                with ``score_tail``.
            rope_offsets (array, optional): [B] int32 base positions for
                ``rope_freqs``; query l uses rope_offsets[b] + l.
            rope_o_inv (bool): apply inverse tail-RoPE to the output
                before storing (requires ``rope_freqs`` and ``rope_offsets``).
            o_groups (int): 0 for [B, H, L, Do], or a positive divisor of H
                to write [B, o_groups, L, (H / o_groups) * Do].
            o_group_first (bool): when ``o_groups`` > 0, write
                [o_groups, B * L, (H / o_groups) * Do].

        Returns:
            array: in q's dtype, [B, H, L, D - score_tail] when ``o_groups``
            is 0, [B, o_groups, L, (H / o_groups) * (D - score_tail)] when
            ``o_groups`` > 0 and ``o_group_first`` is False, or
            [o_groups, B * L, (H / o_groups) * (D - score_tail)] when
            ``o_group_first`` is True. Metal-only.
      )");

  m.def(
      "sdpa_sparse_prefill",
      &mlx_kquant::sdpa_sparse_prefill,
      "q"_a,
      "window"_a,
      "pool"_a,
      "idx"_a,
      "scale"_a,
      "band"_a,
      "sinks"_a = nb::none(),
      "sel_mask"_a = nb::none(),
      nb::kw_only(),
      "pool_scales"_a = nb::none(),
      "score_tail"_a = 0,
      "left_padding"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Prefill form of sdpa_sparse_decode: one threadgroup per query and
        head group, no key split. Query l sits at window row
        pos = S - L + l and reads the rows [pos - band + 1, pos] (the
        sliding window, itself included) plus the pool rows its index list
        names. The kernel derives the window band from the position, so
        no window mask is read; the row addresses of a query resolve once
        into a threadgroup table before the key blocks stream through. On
        tensor-op GPUs a 512 latent with an unpacked pool runs the NAX
        tile kernel of sdpa_sparse_decode with the band in place of its
        window, which rounds differently; KQ_SDPA_SPARSE_NAX=0 keeps the
        simdgroup kernel.

        Args:
            q (array): queries [B, H, L, D], float16/bfloat16; D in
                {128, 256, 512}.
            window (array): [B, 1, S, D] rows, S >= L; the last L rows
                are the queries' own positions.
            pool (array): [B, P, D] rows selected by ``idx``.
            idx (array): [B, L, N] int32/uint32 pool rows per query; a
                negative or out-of-range entry is skipped.
            scale (float): softmax scale.
            band (int): window rows a query reads, its own included.
            sinks (array, optional): per-head [H] extra logit in the
                softmax denominator.
            sel_mask (array, optional): bool [L, N] or [B, L, N]; False
                drops the listed row.
            pool_scales (array, optional): as in sdpa_sparse_decode.
            score_tail (int): 0, or 64 with D = 576: the last 64 values
                of each query and row count in the score only, as the
                rope half of an absorbed MLA key does beside its 512
                latent. Not with ``pool_scales``.
            left_padding (array, optional): int32 [B] per-batch count of
                masked leading window positions [0, lp[b]). Queries whose
                window position falls below lp[b] attend to zero window
                rows and return zero when all pool slots and sinks are
                absent.

        Returns:
            array: [B, H, L, D - score_tail] in q's dtype. Metal-only.
      )");

  m.def(
      "dsa_sparse_attention",
      &mlx_kquant::dsa_sparse_attention,
      "q"_a,
      "local_kv"_a,
      "pooled"_a,
      "topk_indices"_a,
      "sinks"_a,
      "scale"_a,
      "q_offset"_a,
      "compress_ratio"_a,
      "local_window"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        DeepSeek-V4-Flash sparse attention: sliding local window + gathered
        indexer-selected pooled rows + per-head attention sinks in one
        dispatch (flash online softmax, f32 accumulation). Ported from omlx
        glm_moe_dsa; qL >= 1, so decode, MTP verify (qL = 2) and prefill all
        run this kernel.

        Args:
            q (array): queries [B, 64, qL, 512], float16/bfloat16.
            local_kv (array): sliding-window KV [B, 1, localL, 512]
                (K == V shared latent), temporal order, localL >= qL.
            pooled (array): compressed pooled rows [B, P, 512].
            topk_indices (array): uint32 [B, 1, qL, N] pooled-row indices;
                slots >= the causal horizon (q_offset + pos + 1) /
                compress_ratio are masked out kernel-side.
            sinks (array): per-head sink logits [64].
            scale (float): attention scale (1/sqrt(512)).
            q_offset (int): absolute position of the chunk start.
            compress_ratio (int): pooled compression ratio.
            local_window (int): sliding-window size (128).

        Returns:
            array: attention output [B, 64, qL, 512] in the input dtype.
      )");

  m.def(
      "dsa_indexer_scores",
      &mlx_kquant::dsa_indexer_scores,
      "queries"_a,
      "keys"_a,
      "weights"_a,
      "causal"_a = true,
      "unused_causal_prefix_topk"_a = 0,
      "skip_causal_future_store"_a = false,
      "causal_q_offset"_a = -1,
      "causal_ratio"_a = 1,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        DeepSeek-V4-Flash lightning-indexer relevance scores (steel GEMM):
        out[b, 0, m, n] = sum_h relu(q[b, h, m] . k[b, 0, n]) * w[h, m].
        Ported from omlx glm_moe_dsa. Feed the result to dsa_topk_indices to
        pick the pooled rows dsa_sparse_attention gathers.

        Args:
            queries (array): [B, H, M, 128], H 16, 32 or 64, M % 64 == 0,
                float16/bfloat16. Decode pads the single query row to 64
                and keeps output row 0.
            keys (array): pooled indexer keys [B, 1, N, 128], N % 64 == 0.
            weights (array): per-head query weights, [B, M, H] (lh layout)
                or [B, H, M, 1]. float32 weights are read as float32 and
                the scores take the type of queries and keys.
            causal (bool): mask n > causal_q_offset + m with -inf.
            unused_causal_prefix_topk (int): skip writing tiles whose rows
                all fall inside a causal prefix of this many keys (they are
                identity-selected by a causal_valid_prefix top-k).
            skip_causal_future_store (bool): leave fully-masked future tiles
                unwritten instead of storing -inf (pair with a
                causal_valid_prefix top-k that never reads them).
            causal_q_offset (int): absolute position of query row 0; -1
                means N - M.
            causal_ratio (int): positions one pooled key stands for. The
                mask is n >= (causal_q_offset + m + 1) // causal_ratio,
                which is the causal rule at 1. Above 1, causal_q_offset
                is read as given, -1 included.

        Returns:
            array: scores [B, 1, M, N] in the input dtype.
      )");

  m.def(
      "dsa_topk_indices",
      &mlx_kquant::dsa_topk_indices,
      "scores"_a,
      "topk"_a,
      "bucketed"_a = false,
      "causal_valid_prefix"_a = false,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Per-row top-k arg-select over 16-bit float scores (2-pass radix
        select, one threadgroup per row). Ported from omlx glm_moe_dsa.
        The selected index set matches a full sort; the order within a row
        does not (ties at the threshold are admitted in scan order) --
        dsa_sparse_attention is order-insensitive.

        Args:
            scores (array): [B, 1, L, K], float16/bfloat16, K >= topk.
            topk (int): 511, 512 or 2048.
            bucketed (bool): deterministic bucketed emission (>threshold
                entries before ==threshold entries).
            causal_valid_prefix (bool): clamp each row's scan to its causal
                prefix K - L + (row % L) + 1 and emit the identity prefix
                when it fits inside topk.

        Returns:
            array: uint32 indices [B, 1, L, topk].
      )");

  m.def(
      "dsa_indexer_score_decode",
      &mlx_kquant::dsa_indexer_score_decode,
      "queries"_a,
      "keys"_a,
      "weights"_a,
      "q_offset"_a,
      "ratio"_a,
      nb::kw_only(),
      "cand"_a = nb::none(),
      "keys_tail"_a = nb::none(),
      "stream"_a = nb::none(),
      "params"_a = nb::none(),
      "q_offset_slot"_a = 0,
      R"(
        With ``params`` (an evaluated int32 parameter block, see
        fuse_graph) q_offset is read from ``params[q_offset_slot]`` when the
        kernel is encoded.

        Decode-width lightning-indexer scores, fused:
        out[b, 0, j, p] = sum_h relu(q[b, h, j] . k[b, p]) * w[b, j, h]
        for qL <= 8 query rows without materializing the [H, P] per-head
        scores. Selection-equivalent to the inline path when any positive
        global scale is folded out. Pooled visibility follows
        PoolingCache.make_mask(qL, q_offset): row p is visible to query j
        iff p < (q_offset + j + 1) // ratio, and every row is visible when
        qL == 1; invisible rows score the dtype's finite min. With ``cand``
        column c of query j scores key row cand[b, j, c] instead of row c
        and the result is [B, 1, qL, NC]; a negative or out-of-range entry
        scores the finite min.

        Args:
            queries (array): [B, H, qL, 128], H in {4, 8, 16, 32, 64}, qL in
                [1, 8], float16/bfloat16.
            keys (array): the pooled indexer key cache [B, P, 128].
            weights (array): per-head query weights [B, qL, H]. float32
                weights are read as-is (sign-free head gates stay exact);
                other dtypes follow the q/k dtype.
            q_offset (int): absolute position of query row 0's step
                (make_mask's ``offset``).
            ratio (int): pooled compression ratio.
            cand (array, optional): int32/uint32 [B, qL, NC] key rows to
                score per query (a two-level top-k's candidate list).
            keys_tail (array, optional): [B, PT, 128] key rows that
                continue ``keys``: row P + i is row i of the tail, so a pool
                held as a base and a tail is scored in one call over
                P + PT rows.

        Returns:
            array: scores [B, 1, qL, P + PT] ([B, 1, qL, NC] with ``cand``)
            shaped for dsa_topk_indices.
      )");

  m.def(
      "dsa_indexer_topk",
      &mlx_kquant::dsa_indexer_topk,
      "queries"_a,
      "keys"_a,
      "weights"_a,
      "topk"_a = 512,
      "causal"_a = true,
      "causal_q_offset"_a = -1,
      "causal_ratio"_a = 1,
      "slab_cols"_a = 0,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Streaming slab-wise lightning-indexer top-k over 16-bit queries and
        keys, without materializing the full [B, 1, M, N] score matrix. Keys
        are streamed in bounded slabs (<= 128 MiB transient scores by default),
        scored via the NAX MMA (or steel) indexer kernel, radix-selected per
        slab, and bitonic-merged into the global top-k.

        Args:
            queries (array): [B, H, M, 128] fp16/bf16, H in {4, 8, 16, 32, 64}.
            keys (array): [B, 1, N, 128] fp16/bf16, N >= topk.
            weights (array): [B, M, H] or [B, H, M, 1] fp16/bf16/fp32.
            topk (int): 512 or 2048. Default 512.
            causal (bool): apply causal visibility mask. Default True.
            causal_q_offset (int): row 0 causal offset (-1 -> N - M at ratio 1).
            causal_ratio (int): pooled block compression ratio. Default 1.
            slab_cols (int): slab width in key columns (0 = auto). Default 0.

        Returns:
            array: uint32 top-k key indices [B, 1, M, topk].
      )");

  m.def(
      "dsa_indexer_qat",
      &mlx_kquant::dsa_indexer_qat,
      "x"_a,
      nb::kw_only(),
      "hadamard"_a = true,
      "stream"_a = nb::none(),
      R"(
        DeepSeek-V4-Flash indexer activation QAT round-trip, fused: the
        128-wide Hadamard transform (mlx hadamard_transform's butterfly
        order and 1/sqrt(128) scale, bit-exactly) followed by the
        per-32-block FP4-E2M1 round-trip (scale 2^ceil(log2(amax/6)) with
        an FLT_MIN*6 amax floor, clamp to +-6, tie-to-even rounding).
        One kernel in place of the multi-pass hadamard + quantize chain.

        With ``hadamard`` false the transform is skipped and the FP4
        round-trip applies to the raw row: the DeepSeek-V4.1 indexer
        form, bit-identical to its compiled fp4-core chain.

        Args:
            x (array): any shape with a trailing dim of 128,
                float16/bfloat16/float32.
            hadamard (bool): apply the 128-wide Hadamard first. Default
                True.

        Returns:
            array: same shape and dtype as ``x``.
      )");

  m.def(
      "dsa_indexer_qat_quant",
      &mlx_kquant::dsa_indexer_qat_quant,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Emit variant of dsa_indexer_qat: same fused Hadamard + FP4-E2M1
        quantization, returning the quantized wire form instead of the
        dequantized round-trip. codes * scales (each scale covering its
        32-block) reproduces dsa_indexer_qat(x) bit-exactly, except
        negatives snapped to zero re-dequantize as +0.0 where the
        round-trip stores -0.0 (value-equal; scores unaffected). Feed to
        dsa_indexer_scores_q.

        Args:
            x (array): any shape with a trailing dim of 128,
                float16/bfloat16/float32.

        Returns:
            tuple(array, array): codes int8 (x's shape; E2M1 values
            doubled, in [-12, 12]) and scales float32 (x's shape with the
            trailing 128 replaced by 4; per-32-block power-of-two scale
            pre-folded as scale * 0.5).
      )");

  m.def(
      "dsa_indexer_qat_pack",
      &mlx_kquant::dsa_indexer_qat_pack,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Pack variant of dsa_indexer_qat_quant WITHOUT the Hadamard: for
        rows that are already rotated and on the E2M1 grid (e.g. pooled
        indexer keys cached as the fp16 output of dsa_indexer_qat). Same
        wire form as dsa_indexer_qat_quant; on on-grid rows the pack is a
        fixed point (codes * scales == x bit-exactly, with the same
        +0.0-for--0.0 caveat). A block whose max is exactly 3*2^k
        re-derives scale 2^(k-1) where the in-graph quant may have chosen
        2^k (the original scale is not recoverable from on-grid values);
        codes double and every downstream dequant / dsa_indexer_scores_q
        result is bit-identical either way.

        Args:
            x (array): any shape with a trailing dim of 128, already
                Hadamard-rotated on-grid rows; float16/bfloat16/float32.

        Returns:
            tuple(array, array): codes int8 and scales float32, as
            dsa_indexer_qat_quant.
      )");

  m.def(
      "dsa_indexer_scores_q",
      &mlx_kquant::dsa_indexer_scores_q,
      "codes_q"_a,
      "scales_q"_a,
      "codes_k"_a,
      "scales_k"_a,
      "weights"_a,
      "causal"_a = true,
      "unused_causal_prefix_topk"_a = 0,
      "skip_causal_future_store"_a = false,
      "causal_q_offset"_a = -1,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        dsa_indexer_scores on pre-quantized operands (dsa_indexer_qat_quant
        wire form) via int8 tensor-op MMA: each 128-dim dot runs as four
        K=32 int8 x int8 segments accumulated in int32 (exact), rescaled by
        the segment's scale pair. Scores are bit-identical to
        dsa_indexer_scores on the dequantized codes. Tensor-op hardware
        only (no fallback; dequantize and use dsa_indexer_scores instead).

        Args:
            codes_q (array): [B, H, M, 128] int8, H 32 or 64, M % 64 == 0.
            scales_q (array): [B, H, M, 4] float32.
            codes_k (array): [B, 1, N, 128] int8, N % 64 == 0.
            scales_k (array): [B, 1, N, 4] float32.
            weights (array): [B, M, H] (lh layout) or [B, H, M, 1],
                float16/bfloat16/float32.
            causal (bool): as in dsa_indexer_scores.
            unused_causal_prefix_topk (int): as in dsa_indexer_scores.
            skip_causal_future_store (bool): as in dsa_indexer_scores.
            causal_q_offset (int): as in dsa_indexer_scores.

        Returns:
            array: scores [B, 1, M, N]; bfloat16 for bfloat16 weights,
            else float16.
      )");

  m.def(
      "latent_fp4_pack",
      &mlx_kquant::latent_fp4_pack,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        FP4 rows at rest for the sparse attention pool: groups of 16
        values, one E2M1 nibble each (low nibble first) and one E4M3 scale
        byte per group. Rows on the DeepSeek-V4.1 latent QAT grid (scale =
        e4m3(amax / 6), values e2m1(v / scale) * scale) pack exactly and
        latent_fp4_unpack returns them bit-for-bit; other rows take the
        same projection the QAT does. sdpa_sparse_decode and
        sdpa_sparse_prefill read this form through ``pool_scales``.

        Args:
            x (array): [..., D] with D a multiple of 16; fp16/bf16/fp32.

        Returns:
            tuple(array, array): codes uint8 [..., D / 2] and scales uint8
            [..., D / 16]. Metal-only.
      )");

  m.def(
      "latent_fp4_unpack",
      [](mx::array codes,
         mx::array scales,
         std::optional<mx::Dtype> dtype,
         mx::StreamOrDevice s) {
        return mlx_kquant::latent_fp4_unpack(
            std::move(codes),
            std::move(scales),
            dtype.value_or(mx::float16),
            s);
      },
      "codes"_a,
      "scales"_a,
      "dtype"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Rows of latent_fp4_pack back as ``dtype`` (fp16 default, bf16 or
        fp32): codes [..., D / 2] and scales [..., D / 16] -> [..., D].
        Metal-only.
      )");

  m.def(
      "dsa_kv_qat",
      &mlx_kquant::dsa_kv_qat,
      "x"_a,
      "n_rot"_a,
      nb::kw_only(),
      "f16_round"_a = true,
      "block"_a = 64,
      "stream"_a = nb::none(),
      R"(
        DeepSeek-V4-Flash main-attention KV QAT round-trip, fused: the
        per-64-block FP8-E4M3FN round-trip (scale 2^ceil(log2(amax/448))
        with a 1e-4 amax floor, clamp to +-448, ties-to-even) on the
        leading D - n_rot dims, the trailing n_rot RoPE dims fp8-exempt,
        then the whole row rounded through fp16 (the f16 KV-cache step).
        One kernel in place of the split + fp8-core + concat + astype
        chain, bit-identically.

        With ``f16_round`` false the fp16 step is dropped: the fp8 result
        stays in the storage dtype and the RoPE tail is copied through
        unchanged. That is the compressor emit-path form, where the pooled
        row is quantized but never passes through the f16 KV cache; it
        replaces the split + fp8-core + concat chain on its own.

        ``block`` 32 quantizes 32-wide fp8 blocks instead of 64: with
        ``n_rot`` 0 and ``f16_round`` False that is the DeepSeek-V4.1
        window-KV form, the whole post-RoPE row in 32-blocks with no
        fp16 round.

        Args:
            x (array): any shape with trailing dim D,
                (D - n_rot) % block == 0; float16/bfloat16/float32.
            n_rot (int): trailing RoPE dims excluded from the fp8 step.
            f16_round (bool): apply the trailing fp16 round. Default True.
            block (int): fp8 block width, 64 or 32. Default 64.

        Returns:
            array: same shape and dtype as ``x``.
      )");

  m.def(
      "kvarn_quantize",
      [](mx::array x,
         int bits,
         const std::string& kind,
         int iterations,
         mx::StreamOrDevice s) {
        return mlx_kquant::kvarn_quantize(
            std::move(x),
            bits,
            kvarn_kind_is_v(kind, "kvarn_quantize"),
            iterations,
            s);
      },
      "x"_a,
      "bits"_a,
      "kind"_a,
      "iterations"_a = 16,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        KVarN KV-cache group quantizer (BeeLlama variant). Per 128-token
        group of one kv-head slice: 16-iteration log-domain Sinkhorn
        variance normalization with best-imbalance selection, then per-row
        asymmetric RTN, packed as an LSB-first row bitstream with the row
        scale/zero-point absorbed into fp16 axis vectors. K tiles are
        [row=dim][col=token], V tiles [row=token][col=dim]. Oracle:
        tests/kvarn_ref.py.

        Args:
            x (array): rotated fp16 stage [..., T, 128], T % 128 == 0.
            bits (int): code width, one of 2/3/4/5/6/8.
            kind (str): "k" or "v" tile orientation.
            iterations (int): Sinkhorn iterations. Default 16.

        Returns:
            tuple(array, array): codes uint32 [..., T/128, 512*bits]
            (row r at words [r*4*bits, (r+1)*4*bits)) and axes float16
            [..., T/128, 3, 128] (scale_axis, zp_axis, other_axis).
      )");

  m.def(
      "kvarn_dequant",
      [](mx::array codes,
         mx::array axes,
         int bits,
         const std::string& kind,
         std::optional<mx::Dtype> dtype,
         mx::StreamOrDevice s) {
        return mlx_kquant::kvarn_dequant(
            std::move(codes),
            std::move(axes),
            bits,
            kvarn_kind_is_v(kind, "kvarn_dequant"),
            dtype.value_or(mx::float16),
            s);
      },
      "codes"_a,
      "axes"_a,
      "bits"_a,
      "kind"_a,
      "dtype"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Dequantize kvarn_quantize records back to the rotated group
        [..., T/128 * 128, 128]: x = (q * scale_axis[row] + zp_axis[row])
        * other_axis[col] with row = token for kind "v" and row = dim for
        kind "k".

        Args:
            codes (array): uint32 [..., G, 512*bits] from kvarn_quantize.
            axes (array): float16 [..., G, 3, 128] from kvarn_quantize.
            bits (int): code width, one of 2/3/4/5/6/8.
            kind (str): "k" or "v", matching the quantize call.
            dtype (Dtype, optional): float16 or bfloat16. Default float16.

        Returns:
            array: the rotated-domain reconstruction.
      )");

  m.def(
      "sdpa_fa_verify_kvarn",
      [](mx::array q,
         mx::array codes_k,
         mx::array axes_k,
         mx::array codes_v,
         mx::array axes_v,
         mx::array stage_k,
         mx::array stage_v,
         int n,
         float scale,
         int k_bits,
         int v_bits,
         int q_len,
         int splits,
         int n_attend,
         bool full_visibility,
         bool return_lse,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_fa_verify_kvarn_lse(
              std::move(q),
              std::move(codes_k),
              std::move(axes_k),
              std::move(codes_v),
              std::move(axes_v),
              std::move(stage_k),
              std::move(stage_v),
              n,
              scale,
              k_bits,
              v_bits,
              q_len,
              splits,
              n_attend,
              full_visibility,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_fa_verify_kvarn(
            std::move(q),
            std::move(codes_k),
            std::move(axes_k),
            std::move(codes_v),
            std::move(axes_v),
            std::move(stage_k),
            std::move(stage_v),
            n,
            scale,
            k_bits,
            v_bits,
            q_len,
            splits,
            n_attend,
            full_visibility,
            s));
      },
      "q"_a,
      "codes_k"_a,
      "axes_k"_a,
      "codes_v"_a,
      "axes_v"_a,
      "stage_k"_a,
      "stage_v"_a,
      "n"_a,
      "scale"_a,
      "k_bits"_a = 6,
      "v_bits"_a = 6,
      "q_len"_a = 1,
      "splits"_a = 0,
      nb::kw_only(),
      "n_attend"_a = 0,
      "full_visibility"_a = false,
      "return_lse"_a = false,
      "stream"_a = nb::none(),
      R"(
        sdpa_fa_verify over a KVarN-backed KV cache. The query is the same
        GQA fold as sdpa_fa_verify (q [1, Hkv, G*q_len, D], kv-major heads,
        original q_len; G*q_len <= 64, or 32 at head_dim 512) in the
        rotated domain, and the sealed records dequantize at tile stage
        exactly as in sdpa_decode_gqa_kvarn. The key pass runs on the
        simdgroup-matrix kernel at every head dim, so the output matches
        sdpa_fa_verify over the materialized cache bit for bit where that
        call runs the same kernel (KQ_FA_VERIFY_NAX=0). Where
        sdpa_fa_verify takes its NAX key pass (head_dim 128 and 256 on NAX
        GPUs), the two agree to rounding. Operands, n, n_attend and
        full_visibility follow sdpa_decode_gqa_kvarn; the
        result is rotated-domain like the query (un-rotate it). This is the
        verify-width route: the vector kernel's cost climbs steeply past
        two queries, while the matrix tile prices extra rows at nearly
        zero. head_dim 128, 256 or 512; batch size 1. Metal-only.
      )");

  m.def(
      "sdpa_decode_gqa_kvarn",
      [](mx::array q,
         mx::array codes_k,
         mx::array axes_k,
         mx::array codes_v,
         mx::array axes_v,
         mx::array stage_k,
         mx::array stage_v,
         int n,
         float scale,
         int k_bits,
         int v_bits,
         const std::optional<mx::array>& sinks,
         int splits,
         int tile_c,
         const std::optional<mx::array>& starts,
         int n_attend,
         bool full_visibility,
         const std::optional<mx::array>& ends,
         int tail_rows,
         bool return_lse,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_decode_gqa_kvarn_lse(
              std::move(q),
              std::move(codes_k),
              std::move(axes_k),
              std::move(codes_v),
              std::move(axes_v),
              std::move(stage_k),
              std::move(stage_v),
              n,
              scale,
              k_bits,
              v_bits,
              sinks,
              splits,
              tile_c,
              starts,
              n_attend,
              full_visibility,
              ends,
              tail_rows,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_decode_gqa_kvarn(
            std::move(q),
            std::move(codes_k),
            std::move(axes_k),
            std::move(codes_v),
            std::move(axes_v),
            std::move(stage_k),
            std::move(stage_v),
            n,
            scale,
            k_bits,
            v_bits,
            sinks,
            splits,
            tile_c,
            starts,
            n_attend,
            full_visibility,
            ends,
            tail_rows,
            s));
      },
      "q"_a,
      "codes_k"_a,
      "axes_k"_a,
      "codes_v"_a,
      "axes_v"_a,
      "stage_k"_a,
      "stage_v"_a,
      "n"_a,
      "scale"_a,
      "k_bits"_a = 6,
      "v_bits"_a = 6,
      "sinks"_a = nb::none(),
      "splits"_a = 0,
      "tile_c"_a = 0,
      "starts"_a = nb::none(),
      nb::kw_only(),
      "n_attend"_a = 0,
      "full_visibility"_a = false,
      "ends"_a = nb::none(),
      "tail_rows"_a = 0,
      "return_lse"_a = false,
      "stream"_a = nb::none(),
      R"(
        sdpa_decode_gqa over a KVarN-backed KV cache, fused: sealed groups
        dequantize (kvarn_quantize wire) at tile stage, sink and live tokens
        read the fp16 rotated stage, and everything downstream of the stage
        is the sdpa_decode_gqa machinery unchanged. Rotated-domain contract:
        q must arrive WHT-rotated (kvarn_rotate) and the output is the
        rotated attention result, which the caller un-rotates.

        Key layout for n total keys: keys [0, min(n, S_rows - 128)) read
        stage rows directly (fp16 sink groups); the next full 128-groups
        read sealed records in order; the remainder reads the live stage
        rows at [S_rows - 128, S_rows). head_dim 128, 256 or 512; wider
        heads store D/128 slice records per group, slice-minor in the codes
        with one axes triplet per slice.

        Args:
            q (array): rotated queries [B, n_q_heads, qL, D],
                float16/bfloat16; qL 1 (decode) to 4 (verify width).
            codes_k (array): uint32
                [B, n_kv_heads, Gcap, (D / 128) * 512 * k_bits].
            axes_k (array): float16
                [B, n_kv_heads, Gcap, 3 * (D / 128), 128].
            codes_v (array): uint32, K layout with v_bits.
            axes_v (array): float16, K layout.
            stage_k (array): float16 [B, n_kv_heads, S_rows, D], rotated;
                S_rows a multiple of 128 >= 256 (sink groups + live group).
            stage_v (array): float16, same shape as stage_k.
            n (int): total key count (Gcap and S_rows are capacities).
            scale (float): query scale (typically 1/sqrt(D)).
            k_bits (int): K record width, one of 2/3/4/5/6/8. Default 6.
            v_bits (int): V record width. Default 6.
            sinks (array, optional): per-q-head softmax sink logits.
            splits (int): key-axis split count; 0 picks the default.
            tile_c (int): staged tile height, 32 or 16 at head_dim 128,
                16 or 8 at 256, and 8 at 512; 0 picks the default
                (32 / 16 / 8).
            starts (array, optional): int32 [B] per-row key starts.
            n_attend (int): walk only the first n_attend keys while the
                region map stays on the full n-key layout; 0 walks all n.
                Precision-tail body segments set this to n minus the tail
                overlay length.
            full_visibility (bool): lift the per-query causal clamp;
                requires n_attend <= n - qL + 1 (or, with ends,
                tail_rows >= qL) so every walked key precedes every
                query. Used with return_lse for tail merges.
            ends (array, optional): int32 [B] per-row key ends, as
                sdpa_decode_gqa: n is then the capacity bound and each
                row's region map (sink rows, sealed groups, live rows)
                follows its own end, so rows may seal at different times.
            tail_rows (int): with ends, the number of trailing keys each
                row leaves to the caller's tail leg: row b walks
                [starts[b], ends[b] - tail_rows) while its region map
                stays on ends[b]. The per-row form of n_attend; the two
                are never combined.
            return_lse (bool): also return the natural-log softmax
                normalizer [B, n_q_heads, qL] float32.

        Returns:
            array or tuple(array, array): rotated attention output
            [B, n_q_heads, qL, D] (plus lse with return_lse).
      )");

  m.def(
      "moe_glu_gather_kq",
      &mlx_kquant::moe_glu_gather_kq,
      "x"_a,
      "gate_w"_a,
      "up_w"_a,
      "kquant_type"_a,
      "indices"_a,
      "act"_a = "silu",
      "limit"_a = 0.0f,
      "gate_bias"_a = nb::none(),
      "up_bias"_a = nb::none(),
      "alpha"_a = 0.0f,
      nb::kw_only(),
      "gate_scale"_a = nb::none(),
      "up_scale"_a = nb::none(),
      "up_kquant_type"_a = "",
      "absent"_a = false,
      "stream"_a = nb::none(),
      R"(
        Fused MoE GLU gather for K-quant expert stacks: gate and up expert
        matvecs share each activation load and the GLU epilogue act(g) * u is
        applied in the same dispatch. Decode-shaped.

        Args:
            x (array): activations [T, K], float16/bfloat16. K % 256 == 0.
            gate_w (array): uint8 wire bytes (n_experts, N, bytes_per_row).
            up_w (array): uint8 wire bytes, same shape as gate_w.
            kquant_type (str): codec with a fused kernel (full GGUF matrix).
            indices (array): expert indices [T, R].
            act (str): 'silu' (default), 'gelu' (tanh approx), 'silu_limit'
                (silu(min(g, limit)) * clip(u, -limit, limit) -- deepseek-v4
                LimitedSwiGLU; requires limit > 0), 'swiglu_clamp'
                (gpt-oss clamped SwiGLU: biases added, g clamped from above,
                u clamped both sides, sigmoid slope alpha and a (u + 1)
                linear term; requires gate_bias/up_bias, limit > 0 and
                alpha > 0; mxfp4/nvfp4 only) or 'swiglu_oai' (the same
                clamped SwiGLU without biases, MiniMax-M3:
                min(g, limit) * sigmoid(alpha * min(g, limit)) *
                (clip(u, -limit, limit) + 1); requires limit > 0 and
                alpha > 0; every codec) or 'situ' (Kimi K3 / Inkling 2:
                beta * tanh(g / beta) * sigmoid(g) * linear_beta *
                tanh(u / linear_beta), beta from limit and linear_beta
                from alpha, alpha 0 leaving u as is; requires limit > 0;
                every codec).
            limit (float): clamp bound for 'silu_limit', 'swiglu_clamp'
                and 'swiglu_oai'; beta for 'situ'.
            gate_bias (array, optional): per-(expert, out_dim) bias [E, N],
                'swiglu_clamp' only.
            up_bias (array, optional): same shape, 'swiglu_clamp' only.
            alpha (float): sigmoid slope for 'swiglu_clamp' and
                'swiglu_oai'; linear_beta for 'situ'.
            gate_scale (array, optional): float32 scale of the gate
                product, shape (1,), (N,), (n_experts, 1) or
                (n_experts, N), applied before the bias and the
                activation. nvfp4 only (the ``.scale`` of an NVFP4 GGUF).
            up_scale (array, optional): the same for up. Pass both or
                neither, with one shape.
            up_kquant_type (str): codec of up_w when it differs from
                gate_w's (kquant_type); '' (default) = kquant_type. The
                pair must pass moe_glu_pair_has_kernel; a split pair takes
                no biases or output scales.
            absent (bool): an index with bit 31 set (0x80000000) names no
                expert: its [t, r] output is zeros and no weights are read
                for it. Takes no biases.

        Returns:
            array: activated hidden states [T, R, N] in x.dtype.
      )");

  m.def(
      "gather_qmv_kq",
      &mlx_kquant::gather_qmv_kq,
      "x"_a,
      "w"_a,
      "kquant_type"_a,
      "indices"_a,
      "bias"_a = nb::none(),
      nb::kw_only(),
      "lora_a"_a = nb::none(),
      "lora_b"_a = nb::none(),
      "lora_ids"_a = nb::none(),
      "lora_table"_a = nb::none(),
      "lora_rows"_a = nb::none(),
      "out_scale"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Gathered matvec for K-quant expert stacks (the MoE down projection).
        One activation row per expert slot.

        Args:
            x (array): activations [T, R, K], float16/bfloat16. K % 256 == 0.
            w (array): uint8 wire bytes (n_experts, N, bytes_per_row).
            kquant_type (str): codec with a fused kernel (full GGUF matrix).
            indices (array): expert indices [T, R].
            bias (array, optional): per-(expert, out_dim) bias [E, N] added
                to each gathered row (mxfp4/nvfp4 only).
            lora_a (array, optional): per-expert LoRA A^T [E, K, r] in the
                activation dtype; with ``lora_b`` the gathered LoRA delta is
                added on the output inside the same op.
            lora_b (array, optional): per-expert LoRA B^T [E, r, N].
            lora_ids (array, optional): the adapter's expert per row, same
                shape as ``indices`` (default: ``indices``).
            lora_table (array, optional): 1-D int remap applied to the ids
                (arena slot -> expert); entries < 0 skip the row.
            lora_rows (array, optional): float32 per-row scale shaped like
                ``indices``; 0 skips a row.
            out_scale (array, optional): float32 scale of each product,
                shape (1,), (N,), (n_experts, 1) or (n_experts, N), applied
                before the bias, with the LoRA delta added after it. nvfp4
                only (the ``.scale`` of an NVFP4 GGUF).

        Returns:
            array: output [T, R, N] in x.dtype.
      )");

  m.def(
      "moe_glu_gather_shexp_kq",
      &mlx_kquant::moe_glu_gather_shexp_kq,
      "x"_a,
      "gate_w"_a,
      "up_w"_a,
      "shexp_gate_w"_a,
      "shexp_up_w"_a,
      "kquant_type"_a,
      "indices"_a,
      "act"_a = "silu",
      "shexp_kquant_type"_a = "",
      "limit"_a = 0.0f,
      "shexp_up_kquant_type"_a = "",
      nb::kw_only(),
      "gate_scale"_a = nb::none(),
      "up_scale"_a = nb::none(),
      "shexp_gate_scale"_a = nb::none(),
      "shexp_up_scale"_a = nb::none(),
      "alpha"_a = 0.0f,
      "up_kquant_type"_a = "",
      "stream"_a = nb::none(),
      R"(
        moe_glu_gather_kq with the block's shared expert folded in as k
        extra slots (the last k), fed by 2-D wire-byte tensors k expert
        widths tall. A shared expert of width k * N runs as k slots; slot j
        holds rows [j N, (j + 1) N).

        Args:
            x (array): activations [T, K], float16/bfloat16. K % 256 == 0.
            gate_w (array): uint8 wire bytes (n_experts, N, bytes_per_row).
            up_w (array): uint8 wire bytes, same shape as gate_w.
            shexp_gate_w (array): uint8 wire bytes (k * N, bytes_per_row), or
                bfloat16/float16 (k * N, K) when shexp_kquant_type is bf16/f16.
            shexp_up_w (array): same shape and dtype as shexp_gate_w.
            kquant_type (str): expert codec with a fused kernel.
            indices (array): expert indices [T, R].
            act (str): 'silu' (default), 'gelu' (tanh approx),
                'silu_limit' (deepseek-v4 LimitedSwiGLU: gate clamped from
                above, up clamped both sides, routed and shared slots alike)
                or 'swiglu_oai' (MiniMax-M3 clamped SwiGLU, as for
                moe_glu_gather_kq; requires limit > 0 and alpha > 0).
            shexp_kquant_type (str): shared-expert codec; '' (default) =
                kquant_type. Mixed combos must be q5_k, q6_k, q8_0, bf16 or
                f16, or pass shexp_glu_combo_has_kernel.
            limit (float): the 'silu_limit' and 'swiglu_oai' clamp; must be
                > 0 for those acts.
            shexp_up_kquant_type (str): codec of shexp_up_w when it differs
                from shexp_gate_w's; '' (default) = shexp_kquant_type. Split
                combos run act 'silu' and 'swiglu_oai' only.
            gate_scale (array, optional): as for moe_glu_gather_kq, on the
                expert stacks.
            up_scale (array, optional): as for moe_glu_gather_kq.
            shexp_gate_scale (array, optional): float32 scale of the shared
                gate product, shape (1,), for an nvfp4 shared expert.
            shexp_up_scale (array, optional): the same for the shared up.
                Pass both or neither.
            alpha (float): sigmoid slope for 'swiglu_oai'.
            up_kquant_type (str): codec of up_w when it differs from
                gate_w's (kquant_type); '' (default) = kquant_type. The
                pair and the shared-expert codecs must pass
                moe_glu_pair_has_kernel; a split pair takes no gate_scale
                or up_scale.

        Returns:
            array: activated hidden states [T, R + k, N] in x.dtype.
      )");

  m.def(
      "gather_qmv_mix_kq",
      &mlx_kquant::gather_qmv_mix_kq,
      "x"_a,
      "w"_a,
      "shexp_w"_a,
      "kquant_type"_a,
      "indices"_a,
      "scores"_a,
      "shexp_kquant_type"_a = "",
      nb::kw_only(),
      "out_scale"_a = nb::none(),
      "shexp_scale"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Gathered down projection with the routing mix folded in: every slot
        (the last k being the shared expert) is accumulated in f32 weighted
        by its score, replacing gather + (y * scores).sum + shared add.
        Shared slot j reads columns [j K, (j + 1) K) of shexp_w, so K must
        be whole blocks of the shared codec.

        From KQ_MOE_SHEXP_DENSE tokens (default 4), a call with one shared
        slot, or no scores for its shared slots, takes the shared product
        from quantized_matmul_multi. A function compiled with
        shapeless=True cannot hold such a call: it raises ValueError.
        KQ_MOE_SHEXP_DENSE=0 keeps the shared expert in the fused kernel.

        Args:
            x (array): activations [T, S, K], float16/bfloat16. K % 256 == 0.
            w (array): uint8 wire bytes (n_experts, N, bytes_per_row).
            shexp_w (array): uint8 wire bytes (N, bytes_per_row(k * K)), or
                bfloat16/float16 (N, k * K) when shexp_kquant_type is bf16/f16.
            kquant_type (str): expert codec with a fused kernel.
            indices (array): expert indices [T, S - k].
            scores (array): mix weights [T, S], or [T, S - k] with the
                shared slots at an implicit weight of 1; cast to float32.
            shexp_kquant_type (str): shared-expert codec; '' (default) =
                kquant_type. Mixed combos must be q5_k, q6_k, q8_0, bf16 or
                f16, or pass shexp_mix_combo_has_kernel.
            out_scale (array, optional): float32 scale of each routed
                product, shape (1,), (N,), (n_experts, 1) or
                (n_experts, N). nvfp4 only (the ``.scale`` of an NVFP4
                GGUF).
            shexp_scale (array, optional): float32 scale of the shared
                product, shape (1,), for an nvfp4 shared expert.

        Returns:
            array: mixed output [T, N] in x.dtype.
      )");

  m.def(
      "gather_qmv_mix_ns_kq",
      &mlx_kquant::gather_qmv_mix_ns_kq,
      "x"_a,
      "w"_a,
      "kquant_type"_a,
      "indices"_a,
      "scores"_a,
      nb::kw_only(),
      "lora_a"_a = nb::none(),
      "lora_b"_a = nb::none(),
      "lora_ids"_a = nb::none(),
      "lora_table"_a = nb::none(),
      "lora_rows"_a = nb::none(),
      "out_scale"_a = nb::none(),
      "absent"_a = false,
      "stream"_a = nb::none(),
      R"(
        Gathered down projection with the routing mix folded in, no shared
        expert: each of the S routed slots is accumulated in f32 weighted by
        its score, replacing gather + (y * scores).sum.

        Args:
            x (array): activations [T, S, K], float16/bfloat16.
            w (array): uint8 wire bytes (n_experts, N, bytes_per_row).
            kquant_type (str): expert codec with a fused kernel.
            indices (array): expert indices [T, S].
            scores (array): mix weights [T, S]; cast to float32.
            lora_a (array, optional): per-expert LoRA A^T [E, K, r] in the
                activation dtype; with ``lora_b`` the gathered LoRA delta is
                added on the output inside the same op.
            lora_b (array, optional): per-expert LoRA B^T [E, r, N].
            lora_ids (array, optional): the adapter's expert per row, same
                shape as ``indices`` (default: ``indices``).
            lora_table (array, optional): 1-D int remap applied to the ids
                (arena slot -> expert); entries < 0 skip the row.
            lora_rows (array, optional): float32 per-row scale shaped like
                ``indices``; 0 skips a row.
            out_scale (array, optional): as for gather_qmv_kq, the scale of
                each routed product before the mix.
            absent (bool): an index with bit 31 set (0x80000000) names no
                expert: its slot adds nothing and no weights are read for
                it. Takes no LoRA.

        Returns:
            array: mixed output [T, N] in x.dtype.
      )");

  m.def(
      "moe_router_topk",
      &mlx_kquant::moe_router_topk,
      "logits"_a,
      "top_k"_a,
      "norm_topk_prob"_a = true,
      "shared_gate"_a = true,
      "per_expert_scale"_a = nb::none(),
      "bias"_a = nb::none(),
      "scoring"_a = "softmax",
      "scale"_a = 1.0f,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Router top-k in one dispatch: f32 scoring over the first E columns
        (softmax, sqrtsoftplus = sqrt(softplus(x)) for deepseek-v4, or
        sigmoid for deepseek-v3 / glm5 noaux-tc routing),
        top_k selection (min-index tie-break) optionally ranked by
        score + bias, optional renormalization, an optional per-expert
        scale applied to the picked scores, a uniform scale on emitted
        routed scores, and (when shared_gate) the sigmoid of column E (the
        shared-expert gate logit) in the last scores slot.

        Args:
            logits (array): router logits [T, E + shared_gate]; E <= 1024.
            top_k (int): experts per token, <= 16.
            norm_topk_prob (bool): renormalize picked scores. Required for
                sqrtsoftplus (renorm carries the model's 1e-20 guard).
            shared_gate (bool): logits carry a trailing shared-gate column.
            per_expert_scale (array, optional): [E] multiplier on picked
                scores, applied after renormalization; cast to float32.
            bias (array, optional): [E] selection bias
                (e_score_correction_bias); emitted scores stay unbiased.
            scoring (str): "softmax", "sqrtsoftplus" or "sigmoid".
            scale (float): uniform multiplier on emitted routed scores
                (routed_scaling_factor).

        A row whose remaining logits are all NaN takes the lowest expert
        ids not yet picked, so indices are always in [0, E); the scores
        of such picks are NaN.

        Returns:
            tuple: (indices [T, top_k] uint32,
            scores [T, top_k + shared_gate] float32).
      )");

  m.def(
      "moe_router_matmul_topk",
      &mlx_kquant::moe_router_matmul_topk,
      "x"_a,
      "weight"_a,
      "top_k"_a,
      "norm_topk_prob"_a = true,
      "shared_gate"_a = true,
      "per_expert_scale"_a = nb::none(),
      "bias"_a = nb::none(),
      "scoring"_a = "softmax",
      "scale"_a = 1.0f,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        moe_router_topk on the logits x @ weight.T, computed by the op in
        float32: a single dispatch at decode for float32 weights (MMA) or
        float16/bfloat16 weights with K % 128 == 0 (lane), and two dispatches
        otherwise, with no exposed logits array. The logits differ from an
        mlx matmul's at rounding level, so two experts whose scores are that
        close may swap.

        Args:
            x (array): activations [T, D], float32/float16/bfloat16;
                T <= 32, D a multiple of 4.
            weight (array): float32/float16/bfloat16 router weight
                [E + shared_gate, D], the shared-gate row last; E <= 1024.
            top_k, norm_topk_prob, shared_gate, per_expert_scale, bias,
            scoring, scale: as for moe_router_topk.

        Returns:
            tuple: (indices [T, top_k] uint32,
            scores [T, top_k + shared_gate] float32).
      )");

  m.def(
      "hadamard_rotate",
      &mlx_kquant::hadamard_rotate,
      "x"_a,
      "signs"_a = nb::none(),
      nb::kw_only(),
      "block"_a,
      "perm"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Signed block Walsh-Hadamard rotation of activation rows, the
        run-time half of a Hadamard-folded weight: each contiguous
        ``block``-wide chunk of the last axis becomes H (signs * x) with H
        the normalized natural-order Walsh-Hadamard matrix (self-inverse).
        All math in f32, one rounding to x.dtype at the store.

        Args:
            x (array): [..., K], float16/bfloat16/float32, K a multiple of
                block.
            signs (array, optional): float32 [K] vector of +1/-1 applied
                before the transform; identity when absent.
            block (int): transform width, one of 256, 512, 1024, 2048, 4096.
            perm (tuple, optional): (rep, nk, hd) with rep * nk * hd == K;
                the row is first read in grouped head order
                (tiled [rep, nk, hd] -> [nk, rep, hd]) and signs index the
                permuted position.

        Returns:
            array: same shape and dtype as x.
      )");

  m.def(
      "glu_hadamard",
      &mlx_kquant::glu_hadamard,
      "x"_a,
      "gate"_a,
      "signs"_a = nb::none(),
      nb::kw_only(),
      "block"_a,
      "activation"_a = "silu",
      "stream"_a = nb::none(),
      R"(
        A gated activation fused with the signed block Walsh-Hadamard
        rotation of hadamard_rotate: H (signs * (act(gate) * x)), the input
        of a Hadamard-folded projection, in one dispatch. All math in f32,
        one rounding to x.dtype.

        Args:
            x (array): [..., K], float16/bfloat16/float32, K a multiple of
                block.
            gate (array): same shape and dtype as x.
            signs (array, optional): float32 [K] vector of +1/-1 applied
                before the transform; identity when absent.
            block (int): transform width, one of 256, 512, 1024, 2048, 4096.
            activation (str): "silu" (swiglu, act(g) = g * sigmoid(g)) or
                "sigmoid" (an output gate). Default "silu".

        Returns:
            array: same shape and dtype as x.
      )");

  m.def(
      "add_rmsnorm",
      &mlx_kquant::add_rmsnorm,
      "h"_a,
      "residual"_a,
      "weight"_a,
      "eps"_a,
      "scale"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused post-norm residual: (residual + rms_norm(h, weight)) * scale
        in one dispatch, all math in f32.

        Args:
            h (array): [..., D], float16/bfloat16.
            residual (array): same shape and dtype as h.
            weight (array): [D] norm weight, same dtype as h.
            eps (float): rms_norm epsilon.
            scale (array, optional): size-1 epilogue scalar, same dtype as
                h; 1.0 when absent.

        Returns:
            array: same shape and dtype as h.
      )");

  m.def(
      "rmsnorm_multi3",
      &mlx_kquant::rmsnorm_multi3,
      "x"_a,
      "w0"_a,
      "w1"_a,
      "w2"_a,
      "eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Three rms_norms of one tensor in one dispatch, sharing the
        mean-square reduction of x.

        Args:
            x (array): [..., D], float16/bfloat16.
            w0 (array): [D] norm weight, same dtype as x.
            w1 (array): [D] norm weight, same dtype as x.
            w2 (array): [D] norm weight, same dtype as x.
            eps (float): rms_norm epsilon.

        Returns:
            tuple: (rms_norm(x, w0), rms_norm(x, w1), rms_norm(x, w2)).
      )");

  m.def(
      "rmsnorm2_add",
      &mlx_kquant::rmsnorm2_add,
      "a"_a,
      "wa"_a,
      "b"_a,
      "wb"_a,
      "eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused branch merge: rms_norm(a, wa) + rms_norm(b, wb) in one
        dispatch, all math in f32.

        Args:
            a (array): [..., D], float16/bfloat16.
            wa (array): [D] norm weight, same dtype as a.
            b (array): same shape and dtype as a.
            wb (array): [D] norm weight, same dtype as a.
            eps (float): rms_norm epsilon.

        Returns:
            array: same shape and dtype as a.
      )");

  m.def(
      "add_rmsnorm_norm",
      &mlx_kquant::add_rmsnorm_norm,
      "h"_a,
      "residual"_a,
      "weight"_a.none(),
      "next_weight"_a,
      "eps"_a,
      "scale"_a = nb::none(),
      "next_eps"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Residual add (with optional post-norm on h) plus the norm that reads
        it next, in one dispatch. It computes
        out = (residual + rms_norm(h, weight)) * scale (or
        out = (residual + h) * scale when weight is None) and
        rms_norm(out, next_weight). Every step rounds to the input dtype
        where the unfused mx.fast.rms_norm, add and multiply ops round, so
        both outputs are bit-identical to that composition. CPU streams,
        rows wider than 16384 and GPUs whose pipeline cannot hold the
        threadgroup run the composition itself.

        Args:
            h (array): [..., D], float16/bfloat16.
            residual (array): same shape and dtype as h.
            weight (array, optional): [D] norm weight for h, same dtype as h,
                or None to add h directly without a post-norm.
            next_weight (array): [D] norm weight for out, same dtype as h.
            eps (float): rms_norm epsilon for h.
            scale (array, optional): size-1 scalar multiplying the sum, same
                dtype as h; no multiply when absent.
            next_eps (float, optional): rms_norm epsilon for out; eps when
                absent.

        Returns:
            list(array): [out, rms_norm(out, next_weight)], each the shape
            and dtype of h.
      )");

  m.def(
      "hc_front_reduce",
      &mlx_kquant::hc_front_reduce,
      "x"_a,
      "fn"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Hyper-connection front reduction for the fused M=1 decode route:
        the 24 mix dots of x against fn plus the row sum of squares
        (deferred rms factor). hc_mult 4 only.

        Args:
            x (array): [..., 4, D] streams, float16/bfloat16, D % 8 == 0,
                D <= 8192.
            fn (array): [24, 4 * D] float32 mix matrix.

        Returns:
            tuple: (mixes_raw f32 [..., 24], sumsq f32 [..., 1]).
      )");

  m.def(
      "hc_front_expand_reduce",
      &mlx_kquant::hc_front_expand_reduce,
      "x_sub"_a,
      "resid"_a,
      "post"_a,
      "comb"_a,
      "fn"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        The previous cycle's hc_expand fused ahead of the front reduction:
        one dispatch expands (x_sub, resid, post, comb) to h, writes it,
        and reduces the mix dots and sum of squares of h.

        Args:
            x_sub (array): [..., D] sublayer output.
            resid (array): [..., 4, D] residual streams.
            post (array): [..., 4] float32.
            comb (array): [..., 4, 4] float32.
            fn (array): [24, 4 * D] float32 mix matrix.

        Returns:
            tuple: (h [..., 4, D], mixes_raw f32 [..., 24],
            sumsq f32 [..., 1]); h is bit-identical to the unfused expand.
      )");

  m.def(
      "hc_sinkhorn_collapse",
      &mlx_kquant::hc_sinkhorn_collapse,
      "x"_a,
      "mixes_raw"_a,
      "sumsq"_a,
      "scale"_a,
      "base"_a,
      "w"_a,
      "iters"_a,
      "hc_eps"_a,
      "norm_eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Sinkhorn mix normalization plus stream collapse with the sublayer
        RMSNorm folded into the single output rounding. The deferred front
        rms factor enters through sumsq and multiplies the three scales.

        Args:
            x (array): [..., 4, D] streams, float16/bfloat16.
            mixes_raw (array): [..., 24] float32 from the front reduction.
            sumsq (array): [..., 1] float32 row sum of squares.
            scale (array): [3] float32 pre/post/comb scales.
            base (array): [24] float32 mix biases.
            w (array): [D] sublayer norm weight, same dtype as x.
            iters (int): sinkhorn iterations.
            hc_eps (float): sinkhorn epsilon.
            norm_eps (float): rms_norm epsilon.

        Returns:
            tuple: (collapsed [..., D], post f32 [..., 4],
            comb f32 [..., 4, 4]).
      )");

  m.def(
      "hc_front_expand_collapse",
      &mlx_kquant::hc_front_expand_collapse,
      "x_sub"_a,
      "resid"_a,
      "post"_a,
      "comb"_a,
      "fn"_a,
      "scale"_a,
      "base"_a,
      "w"_a,
      "iters"_a,
      "hc_eps"_a,
      "norm_eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        hc_front_expand_reduce and hc_sinkhorn_collapse as one dispatch.
        Every threadgroup of a row runs the front reduction, publishes its
        mix dot and increments the row's device arrival counter; the last
        one to arrive runs the collapse instead of the host launching a
        second kernel. No threadgroup waits, so any row count works.

        Args:
            x_sub (array): [..., D] sublayer output.
            resid (array): [..., 4, D] residual streams.
            post (array): [..., 4] float32.
            comb (array): [..., 4, 4] float32.
            fn (array): [24, 4 * D] float32 mix matrix.
            scale (array): [3] float32 pre/post/comb scales.
            base (array): [24] float32 mix biases.
            w (array): [D] sublayer norm weight, same dtype as resid.
            iters (int): sinkhorn iterations.
            hc_eps (float): sinkhorn epsilon.
            norm_eps (float): rms_norm epsilon.

        Returns:
            tuple: (h [..., 4, D], collapsed [..., D], post f32 [..., 4],
            comb f32 [..., 4, 4]); bit-identical to the split pair.
      )");

  m.def(
      "hc_sinkhorn_collapse_lag",
      &mlx_kquant::hc_sinkhorn_collapse_lag,
      "x"_a,
      "mixes_raw"_a,
      "sumsq"_a,
      "scale"_a,
      "base"_a,
      "w"_a,
      "pre_in"_a,
      "iters"_a,
      "hc_eps"_a,
      "norm_eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Lagged sinkhorn mix normalization plus stream collapse with folded
        RMSNorm: emits this sublayer's pre and collapses x with pre_in.

        Args:
            x (array): [..., 4, D] streams, float16/bfloat16.
            mixes_raw (array): [..., 24] float32 from the front reduction.
            sumsq (array): [..., 1] float32 row sum of squares.
            scale (array): [3] float32 pre/post/comb scales.
            base (array): [24] float32 mix biases.
            w (array): [D] sublayer norm weight, same dtype as x.
            pre_in (array): [..., 4] float32 pre weights from the previous
                sublayer.
            iters (int): sinkhorn iterations.
            hc_eps (float): sinkhorn epsilon.
            norm_eps (float): rms_norm epsilon.

        Returns:
            tuple: (collapsed [..., D], pre f32 [..., 4], post f32 [..., 4],
            comb f32 [..., 4, 4]).
      )");

  m.def(
      "hc_front_expand_collapse_lag",
      &mlx_kquant::hc_front_expand_collapse_lag,
      "x_sub"_a,
      "resid"_a,
      "post"_a,
      "comb"_a,
      "fn"_a,
      "scale"_a,
      "base"_a,
      "w"_a,
      "pre_in"_a,
      "iters"_a,
      "hc_eps"_a,
      "norm_eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        hc_front_expand_reduce and hc_sinkhorn_collapse_lag as one dispatch.

        Args:
            x_sub (array): [..., D] sublayer output.
            resid (array): [..., 4, D] residual streams.
            post (array): [..., 4] float32.
            comb (array): [..., 4, 4] float32.
            fn (array): [24, 4 * D] float32 mix matrix.
            scale (array): [3] float32 pre/post/comb scales.
            base (array): [24] float32 mix biases.
            w (array): [D] sublayer norm weight, same dtype as resid.
            pre_in (array): [..., 4] float32 pre weights from the previous
                sublayer.
            iters (int): sinkhorn iterations.
            hc_eps (float): sinkhorn epsilon.
            norm_eps (float): rms_norm epsilon.

        Returns:
            tuple: (h [..., 4, D], collapsed [..., D], pre f32 [..., 4],
            post f32 [..., 4], comb f32 [..., 4, 4]); numerically equivalent
            to the split pair (floating-point reduction order differs).
      )");

  m.def(
      "hc_expand",
      &mlx_kquant::hc_expand,
      "x"_a,
      "resid"_a,
      "post"_a,
      "comb"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Expand the sublayer output back to four streams:
        out[i] = post[i] * x + sum_j comb[j][i] * resid[j].

        Args:
            x (array): [..., D] sublayer output.
            resid (array): [..., 4, D] residual streams.
            post (array): [..., 4] float32.
            comb (array): [..., 4, 4] float32.

        Returns:
            array: [..., 4, D], dtype of resid.
      )");

  m.def(
      "hc_lowrank_norm",
      &mlx_kquant::hc_lowrank_norm,
      "h"_a,
      "gamma"_a,
      "eps"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Grouped rms norm for the low-rank hyper-connection (qwen4exp):
        one statistic per stream, gamma gain over all streams. One
        dispatch, materializing xn once for the front and epilogue.

        Args:
            h (array): [..., 4, D] residual streams, float32 or the gamma
                dtype. D % 64 == 0, D <= 8192.
            gamma (array): [4 * D] norm gain, float16/bfloat16.
            eps (float): rms epsilon.

        Returns:
            array: xn [..., 4, D] in the h dtype.
      )");

  m.def(
      "hc_lowrank_front",
      &mlx_kquant::hc_lowrank_front,
      "xn"_a,
      "w_down"_a,
      "w_inject"_a,
      "lo_dtype"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused low-rank hyper-connection front (qwen4exp): the q8_0 down
        qmv over xn with silu(x / 4), plus the float32 inject dots
        2 * sigmoid(x / 4). One dispatch.

        Args:
            xn (array): [..., 4, D] normed streams (hc_lowrank_norm
                output), float32 or lo_dtype. D % 64 == 0, D <= 8192.
            w_down (array): [LR, 4 * D / 32 * 34] uint8 q8_0 wire.
                LR % 32 == 0, LR <= 512.
            w_inject (array): [4, 4 * D] float32.
            lo_dtype (Dtype): float16 or bfloat16; the down qmv output
                rounds here before silu (the kq qmv promotion).

        Returns:
            tuple: (lo [..., LR] lo_dtype, inj f32 [..., 4]).
      )");

  m.def(
      "hc_lowrank_epilogue",
      &mlx_kquant::hc_lowrank_epilogue,
      "lo"_a,
      "w_up"_a,
      "xn"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fused low-rank hyper-connection epilogue (qwen4exp): the q8_0 up
        projection of lo, sigmoid gate against xn, mean over the 4 streams.
        Uses a fused NAX prefill kernel for half-float streams above 16 rows
        on NAX GPUs. One dispatch.

        Args:
            lo (array): [..., LR] float16/bfloat16 (hc_lowrank_front
                output).
            w_up (array): [4 * D, LR / 32 * 34] uint8 q8_0 wire.
            xn (array): [..., 4, D] normed streams (hc_lowrank_norm
                output).

        Returns:
            array: mixed [..., D] in the xn dtype.
      )");

  m.def(
      "hc_lowrank_mix",
      &mlx_kquant::hc_lowrank_mix,
      "h"_a,
      "gamma"_a,
      "w_down"_a,
      "w_inject"_a,
      "w_up"_a,
      "eps"_a,
      nb::kw_only(),
      "down_type"_a = "",
      "inject_type"_a = "",
      "up_type"_a = "",
      "mixed_dtype"_a = nb::none(),
      "combine_out"_a = nb::none(),
      "combine_inj"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        The low-rank hyper-connection mixer (qwen4exp) as one op:
        hc_lowrank_norm, hc_lowrank_front and hc_lowrank_epilogue, with a
        row's bits those of the three ops at any row count. On float32 or
        half-float streams with q8_0 or half-float down and up weights and a
        float32 or half-float inject, where the epilogue runs its simdgroup
        kernel (KQ_HC_EPI_LPR, by default on GPUs with the tensor-op units),
        the norm folds into the front: two dispatches, whose bits differ from
        the three ops' at rounding level, at one row from those at more rows
        and, on GPUs with more than 40 cores, at 2 to 6 rows from those at 7
        or more. KQ_HC_MIX_FN=0 keeps the three ops. Each weight may also be
        wire of any kquant type of hc_lowrank_mix_codecs() or a float32,
        float16 or bfloat16 array. When combine_out and combine_inj are
        passed on float32 or half-float streams, the preceding residual
        combine h + combine_out * combine_inj folds into the front/norm and
        the combined streams are returned as a third element in the h dtype.
        The MMA epilogue tiles up to rows <= 256.

        Args:
            h (array): [..., 4, D] residual streams, float32 or the gamma
                dtype. D % 64 == 0, D <= 8192.
            gamma (array): [4 * D] norm gain, float16/bfloat16.
            w_down (array): [LR, 4 * D] weight. LR % 32 == 0, LR <= 512.
            w_inject (array): [4, 4 * D] weight.
            w_up (array): [4 * D, LR] weight; its blocks must divide LR.
            eps (float): rms epsilon.
            down_type (str): kquant type of uint8 w_down wire; "" reads
                q8_0. Ignored for a float weight.
            inject_type (str): the same for w_inject.
            up_type (str): the same for w_up.
            mixed_dtype (Dtype, optional): dtype of the mixed row. On
                float32 streams the gamma dtype makes the epilogue write
                the row in it: the bits of mixed.astype(gamma.dtype), with
                no dispatch added. Default: the h dtype.
            combine_out (array, optional): [..., D] previous block output
                (float32 or gamma dtype) to combine with h before mixing.
            combine_inj (array, optional): [..., 4] float32 inject weights
                for combine_out.

        Returns:
            tuple: (mixed [..., D] in mixed_dtype, inj [..., 4] in the
            dtype of h @ w_inject.T: the h dtype for wire), plus combined
            streams hn [..., 4, D] in the h dtype when combine_out/combine_inj
            are provided.
      )");

  m.def(
      "hc_lowrank_mix_codecs",
      &mlx_kquant::hc_lowrank_mix_codecs,
      R"(
        The weight codecs hc_lowrank_mix reads.

        Returns:
            list[str]: kquant types and f32, f16, bf16.
      )");

  m.def(
      "get_cb_caps",
      &mlx_kquant::get_cb_caps,
      R"(
        Read the command-buffer split caps the calling thread encodes
        with: its own caps from set_thread_cb_caps if it holds any, else
        the global caps.

        Returns:
            tuple: (max_ops_per_buffer, max_mb_per_buffer).
      )");

  // Recorded graphs are held in a table and named by index, so the Python
  // side needs no new type.
  m.def(
      "fuse_graph",
      [](const std::vector<mx::array>& inputs,
         const std::vector<mx::array>& outputs,
         bool serial,
         bool direct,
         int level,
         int params,
         const std::vector<std::tuple<int, int, int>>& param_ranges,
         bool bound) {
        auto& tab = kq_fused_table();
        std::vector<mlx_kquant::FusedParamRange> ranges;
        for (auto& [slot, lo, hi] : param_ranges) {
          ranges.push_back({slot, lo, hi});
        }
        tab.push_back(mlx_kquant::fuse_graph(
            inputs, outputs, serial, direct, level, params, ranges, bound));
        return int(tab.size()) - 1;
      },
      "inputs"_a,
      "outputs"_a,
      "serial"_a = false,
      "direct"_a = false,
      "level"_a = 2,
      "params"_a = -1,
      "param_ranges"_a = std::vector<std::tuple<int, int, int>>{},
      "bound"_a = false,
      R"(
        params=i: input i is the record's parameter block, an evaluated
        int32 vector whose slots hold the values that change between
        replays (an offset, a length). Kernel entry points that take
        ``params`` and a slot read them from it, and a custom Metal kernel
        takes the block as a buffer. param_ranges lists (slot, lo, hi): the
        values a slot may take; any other slot keeps its recorded value.
        fused_call raises ValueError for a block outside that. Those entry
        points read the block on the host: one that reads it from an
        input other than params raises ValueError here (a held block is
        fine).

        Record the lazy graph between inputs and outputs. Returns a handle
        for fused_call. Evaluated arrays the graph reads (weights) are held
        by the record, not copied.

        direct=True: on a GPU stream, the first eval of the record writes
        down the Metal calls its primitives make, and later evals replay
        those calls without running the primitives. Bits are unchanged.
        It needs env_cache(True) and a graph of the primitive types kq
        lists as safe to replay; any other record keeps running its
        primitives (see fused_direct_info). A graph built from Python
        values (an offset, a length) holds them as recorded: make one
        record per value. A call that reads other mlx config values than
        the replay was learned under (mx.config on the calling thread:
        the TF32, SDPA and conv keys) learns again.

        level=2 (the default): the record runs its primitives in barrier
        groups: every kernel that reads nothing written since the last
        memory barrier first, then the next group. level=1: by depth from
        the inputs, independent ones next to each other. level=0: in the
        order a walk from the outputs gives (one branch to its end, then
        the next), which puts a barrier after each step of a branch. Bits
        are the same at every level.

        bound=True: a record a bound session replays (bound_call). Its
        direct list also takes Sign, Abs, Sqrt, Maximum, Sum and
        Convolution, so it replays direct inside an eval too.
      )");
  m.def(
      "fused_call",
      [](int handle, const std::vector<mx::array>& inputs) {
        auto& tab = kq_fused_table();
        if (handle < 0 || handle >= int(tab.size()) || !tab[handle]) {
          throw std::invalid_argument("[mlx_kquant.fused_call] bad handle.");
        }
        return mlx_kquant::fused_call(tab[handle], inputs);
      },
      "handle"_a,
      "inputs"_a,
      R"(
        The outputs of a recorded graph for new inputs of the recorded
        shapes and dtypes, as one primitive that runs the recorded
        primitives in order. Bits equal the graph's.
      )");
  m.def(
      "fused_info",
      [](int handle) {
        auto& tab = kq_fused_table();
        if (handle < 0 || handle >= int(tab.size()) || !tab[handle]) {
          throw std::invalid_argument("[mlx_kquant.fused_info] bad handle.");
        }
        return std::make_tuple(
            mlx_kquant::fused_nodes(tab[handle]),
            mlx_kquant::fused_constants(tab[handle]),
            mlx_kquant::fused_used_inputs(tab[handle]));
      },
      "handle"_a,
      "(primitive names in run order, count of held constants, per input "
      "whether the graph reads it).");
  m.def(
      "fused_direct_info",
      [](int handle) {
        auto& tab = kq_fused_table();
        if (handle < 0 || handle >= int(tab.size()) || !tab[handle]) {
          throw std::invalid_argument(
              "[mlx_kquant.fused_direct_info] bad handle.");
        }
        auto i = mlx_kquant::fused_direct_info(tab[handle]);
        nb::dict d;
        d["state"] = i.state;
        d["reason"] = i.reason;
        d["primitives"] = i.primitives;
        d["replays"] = i.replays;
        d["plain_runs"] = i.plain_runs;
        d["opened"] = i.opened;
        d["calls_recorded"] = i.calls_recorded;
        d["calls"] = i.calls;
        d["dispatches"] = i.dispatches;
        d["barriers"] = i.barriers;
        d["barriers_recorded"] = i.barriers_recorded;
        d["scratch_buffers"] = i.scratch_buffers;
        d["scratch_bytes"] = i.scratch_bytes;
        d["kept_bytes"] = i.kept_bytes;
        d["program_bytes"] = i.program_bytes;
        d["pool_bytes"] = i.pool_bytes;
        return d;
      },
      "handle"_a,
      R"(
        What a direct record has learned, as a dict. state is "" (not
        direct), "new", "replay", "refused" or "waiting" (lever cache off);
        reason and primitives say why a record was refused.
        calls_recorded and calls are the Metal calls per eval as the
        primitives make them and as replayed, barriers_recorded and
        barriers the memory barriers among them. opened counts the replays
        that took a barrier ahead of the record, by mlx's rule for a
        dispatch: each sent one call more than calls. scratch_bytes is
        what the record needs of the buffer pool its thread shares between
        records, pool_bytes the size of all pools of the process (those of
        bindings too), kept_bytes what the record holds itself.
      )");
  m.def(
      "fused_direct_calls",
      [](int handle) {
        auto& tab = kq_fused_table();
        if (handle < 0 || handle >= int(tab.size()) || !tab[handle]) {
          throw std::invalid_argument(
              "[mlx_kquant.fused_direct_calls] bad handle.");
        }
        return mlx_kquant::fused_direct_calls(tab[handle]);
      },
      "handle"_a,
      "The Metal calls a direct record replays, one string a call, with "
      "buffers named by role; empty until the record replays. Records of "
      "the same graph, shapes and levers give the same list.");
  m.def(
      "encoder_trace_begin",
      &mlx_kquant::encoder_trace_begin,
      "Debug: start writing down the Metal encoder calls of the default GPU "
      "stream. Evaluate with mx.async_eval under command buffer caps that "
      "keep one buffer, then call encoder_trace_end. Warm records only.");
  m.def(
      "encoder_trace_end",
      &mlx_kquant::encoder_trace_end,
      "Debug: stop the trace and return its calls, one string a call.");
  m.def(
      "fused_bind",
      [](int handle, const std::vector<mx::array>& inputs) {
        auto& tab = kq_fused_table();
        if (handle < 0 || handle >= int(tab.size()) || !tab[handle]) {
          throw std::invalid_argument("[mlx_kquant.fused_bind] bad handle.");
        }
        std::vector<mx::array> outputs;
        auto b = mlx_kquant::fused_bind(tab[handle], inputs, outputs);
        auto& bt = kq_binding_table();
        bt.push_back(std::move(b));
        return std::make_pair(int(bt.size()) - 1, outputs);
      },
      "handle"_a,
      "inputs"_a,
      R"(
        Bind a direct record that has its program to evaluated inputs, for
        replay from C++ with no eval (see kquant.h, bound replay). Returns
        (binding, outputs): the outputs are evaluated arrays over buffers
        allocated here, filled each time the binding is encoded and its
        command buffer completes. The binding holds its own buffers between
        kernels and its own arrival counters (quantized_matmul_rms_norm and
        its pair count their threadgroups), so two stages in flight share
        none. A counter returns to zero at the end of every call, but a
        command buffer that fails partway can leave a partial count that
        every later call would carry: after a command buffer the binding was
        encoded into fails, release the binding and bind again.
      )");
  m.def(
      "fused_patch",
      [](int binding, int slot, int value) {
        auto& bt = kq_binding_table();
        if (binding < 0 || binding >= int(bt.size()) || !bt[binding]) {
          throw std::invalid_argument("[mlx_kquant.fused_patch] bad binding.");
        }
        return mlx_kquant::fused_patch(*bt[binding], slot, value);
      },
      "binding"_a,
      "slot"_a,
      "value"_a,
      "Write one slot of a binding's parameter block. False, and nothing "
      "written, when the value is outside the range the record covers.");
  m.def(
      "fused_commit_detached",
      [](const std::vector<int>& bindings) {
        auto& bt = kq_binding_table();
        std::vector<std::shared_ptr<mlx_kquant::FusedBinding>> bs;
        for (int b : bindings) {
          if (b < 0 || b >= int(bt.size()) || !bt[b]) {
            throw std::invalid_argument(
                "[mlx_kquant.fused_commit_detached] bad binding.");
          }
          bs.push_back(bt[b]);
        }
        nb::gil_scoped_release release;
        return mlx_kquant::fused_commit_detached(
            bs, mx::default_stream(mx::Device::gpu));
      },
      "bindings"_a,
      "Test helper: encode the bindings in order into one command buffer on "
      "a new thread without the GIL, commit and wait. Call mx.synchronize() "
      "first. Returns one bool a binding (False: a slot was out of range). "
      "A failed buffer marks every binding encoded into it failed and "
      "raises, and a commit of a binding so marked raises: release it and "
      "bind again.");
  m.def(
      "_binding_encode",
      [](int binding) {
        auto& bt = kq_binding_table();
        if (binding < 0 || binding >= int(bt.size()) || !bt[binding]) {
          throw std::invalid_argument(
              "[mlx_kquant._binding_encode] bad binding.");
        }
        auto b = bt[binding];
        nb::gil_scoped_release release;
        return mlx_kquant::fused_encode_alone(
            *b, mx::default_stream(mx::Device::gpu));
      },
      "binding"_a,
      "Test hook: fused_encode of the binding into a command buffer of its "
      "own, committed and waited for. Call mx.synchronize() first. Returns "
      "what fused_encode returns, and raises what it raises.");
  m.def(
      "_binding_fail",
      [](int binding, const std::string& what) {
        auto& bt = kq_binding_table();
        if (binding < 0 || binding >= int(bt.size()) || !bt[binding]) {
          throw std::invalid_argument(
              "[mlx_kquant._binding_fail] bad binding.");
        }
        mlx_kquant::fused_fail(*bt[binding], what.empty() ? "test" : what);
      },
      "binding"_a,
      "what"_a,
      "Test hook: the next fused_commit_detached of the binding takes its "
      "buffer, once completed, as failed with Metal's description `what`.");
  m.def(
      "bound_session",
      []() {
        auto& st = kq_session_table();
        st.push_back(mlx_kquant::bound_session());
        return int(st.size()) - 1;
      },
      R"(
        A session of bound replays (see kquant.h, bound session). It takes
        the GPU stream of the first record it is called with. One thread a
        session.
      )");
  m.def(
      "bound_call",
      [](int session,
         int handle,
         const std::vector<mx::array>& inputs) -> nb::object {
        auto& st = kq_session_table();
        auto& tab = kq_fused_table();
        if (session < 0 || session >= int(st.size()) || !st[session] ||
            handle < 0 || handle >= int(tab.size()) || !tab[handle]) {
          throw std::invalid_argument("[mlx_kquant.bound_call] bad handle.");
        }
        auto s = st[session];
        auto tape = tab[handle];
        std::vector<mx::array> outputs;
        int rc = 0;
        {
          nb::gil_scoped_release release;
          rc = mlx_kquant::bound_call(*s, tape, inputs, outputs);
        }
        if (rc != 0) {
          return nb::int_(rc);
        }
        return nb::cast(outputs);
      },
      "session"_a,
      "handle"_a,
      "inputs"_a,
      R"(
        Encode one replay of a direct record onto the session's open command
        buffer (with the GIL released). Returns the outputs (arrays mlx takes
        for evaluated, read by an mlx eval; see bound_wait for host reads), or
        an int code when the record cannot be replayed now and nothing was
        encoded (3: an input is lazy; see kquant.h). Call bound_commit before
        any mlx eval or host read.
      )");
  m.def(
      "bound_call_chain",
      [](int session,
         const std::vector<int>& handles,
         const std::vector<mx::array>& init_carry,
         const std::vector<std::vector<mx::array>>& step_extras,
         const std::vector<int>& out_carry_counts,
         const std::vector<bool>& commit_before) {
        auto& st = kq_session_table();
        auto& tab = kq_fused_table();
        if (session < 0 || session >= int(st.size()) || !st[session]) {
          throw std::invalid_argument(
              "[mlx_kquant.bound_call_chain] bad session.");
        }
        const size_t n = handles.size();
        if (step_extras.size() != n || out_carry_counts.size() != n ||
            (!commit_before.empty() && commit_before.size() != n)) {
          throw std::invalid_argument(
              "[mlx_kquant.bound_call_chain] mismatched chain lengths.");
        }
        std::vector<std::shared_ptr<const mlx_kquant::FusedTape>> tapes;
        tapes.reserve(n);
        for (int h : handles) {
          if (h < 0 || h >= int(tab.size()) || !tab[h]) {
            throw std::invalid_argument(
                "[mlx_kquant.bound_call_chain] bad handle.");
          }
          tapes.push_back(tab[h]);
        }
        auto s = st[session];
        mlx_kquant::BoundChainResult res;
        {
          nb::gil_scoped_release release;
          res = mlx_kquant::bound_call_chain(
              *s,
              tapes,
              init_carry,
              step_extras,
              out_carry_counts,
              commit_before);
        }
        return nb::make_tuple(
            res.completed, res.rc, nb::cast(res.carry), nb::cast(res.extras));
      },
      "session"_a,
      "handles"_a,
      "init_carry"_a,
      "step_extras"_a,
      "out_carry_counts"_a,
      "commit_before"_a = std::vector<bool>{},
      R"(
        Encode a consecutive sequence of direct records in one GIL-released C++
        call, carrying the first out_carry_counts[i] outputs of step i into step
        i + 1 and committing before steps where commit_before[i] is true.
        Validates chain lengths and out_carry_counts before encoding or
        committing any step. When rc != 0 at step `completed`,
        commit_before[completed] (if true) has already committed; otherwise
        call bound_commit before reading carried outputs from an MLX eval.
        Returns (completed, rc, carry, extras).
      )");
  m.def(
      "bound_copy",
      [](int session, const std::vector<mx::array>& inputs) -> nb::object {
        auto& st = kq_session_table();
        if (session < 0 || session >= int(st.size()) || !st[session]) {
          throw std::invalid_argument("[mlx_kquant.bound_copy] bad session.");
        }
        auto s = st[session];
        auto stream = mx::default_stream(mx::Device::gpu);
        std::vector<mx::array> outputs;
        int rc = 0;
        {
          nb::gil_scoped_release release;
          rc = mlx_kquant::bound_copy(*s, stream, inputs, outputs);
        }
        if (rc != 0) {
          return nb::int_(rc);
        }
        return nb::cast(outputs);
      },
      "session"_a,
      "inputs"_a,
      R"(
        Copies of row contiguous arrays (evaluated or in flight) into new
        buffers, as one blit encoder on the session's open command buffer.
        Returns the copies, or an int code and nothing encoded (2: not row
        contiguous, 3: an input is lazy).
      )");
  m.def(
      "bound_commit",
      [](int session) {
        auto& st = kq_session_table();
        if (session < 0 || session >= int(st.size()) || !st[session]) {
          throw std::invalid_argument("[mlx_kquant.bound_commit] bad session.");
        }
        auto s = st[session];
        nb::gil_scoped_release release;
        return mlx_kquant::bound_commit(*s);
      },
      "session"_a,
      "End and commit the session's open command buffer. False when none "
      "is open. Raises RuntimeError, worded as mlx words a failed command "
      "buffer, once a buffer of the session has failed (an open buffer is "
      "committed first).");
  m.def(
      "bound_wait",
      [](int session) {
        auto& st = kq_session_table();
        if (session < 0 || session >= int(st.size()) || !st[session]) {
          throw std::invalid_argument("[mlx_kquant.bound_wait] bad session.");
        }
        auto s = st[session];
        nb::gil_scoped_release release;
        mlx_kquant::bound_wait(*s);
      },
      "session"_a,
      "Wait until every command buffer the session committed has completed: "
      "ahead of a host read of a bound output that no mlx eval precedes, and "
      "after a host read that waited for the session's work, to learn whether "
      "it ran. Raises RuntimeError, worded as mlx words a failed command "
      "buffer, once a buffer of the session has failed.");
  m.def(
      "bound_session_info",
      [](int session) {
        auto& st = kq_session_table();
        if (session < 0 || session >= int(st.size()) || !st[session]) {
          throw std::invalid_argument(
              "[mlx_kquant.bound_session_info] bad session.");
        }
        auto i = mlx_kquant::bound_session_info(*st[session]);
        nb::dict d;
        d["calls"] = i.calls;
        d["commits"] = i.commits;
        d["refused"] = i.refused;
        d["last_refusal"] = i.last_refusal;
        d["last_lazy_input"] = i.last_lazy_input;
        d["open_calls"] = i.open_calls;
        d["open_dispatches"] = i.open_dispatches;
        d["encoders"] = i.encoders;
        d["copies"] = i.copies;
        d["fence_waits"] = i.fence_waits;
        d["pool_bytes"] = i.pool_bytes;
        d["in_flight"] = i.in_flight;
        return d;
      },
      "session"_a,
      "Counters of a bound session.");
  m.def(
      "_bound_fail",
      [](int session, const std::string& what, bool next) {
        auto& st = kq_session_table();
        if (session < 0 || session >= int(st.size()) || !st[session]) {
          throw std::invalid_argument("[mlx_kquant._bound_fail] bad session.");
        }
        mlx_kquant::bound_fail(
            *st[session], what.empty() ? "test" : what, next);
      },
      "session"_a,
      "what"_a,
      "next"_a = true,
      "Test hook: next=True, the next buffer the session commits completes "
      "as failed with Metal's description `what`; next=False, the session is "
      "as after such a buffer completed.");
  m.def(
      "_direct_pool_programs",
      [](mx::StreamOrDevice s) {
        return mlx_kquant::direct_pool_programs(mx::to_stream(s).index);
      },
      "stream"_a,
      "Test hook: (entries, live) of the calling thread's pool for GPU "
      "stream `stream`: the direct programs it holds buffers for, and of "
      "those the ones not yet dropped. A dropped program leaves the pool "
      "as it goes, so the two are equal.");
  m.def(
      "_direct_program_pools",
      [](int handle) {
        auto& tab = kq_fused_table();
        if (handle < 0 || handle >= int(tab.size()) || !tab[handle]) {
          throw std::invalid_argument(
              "[mlx_kquant._direct_program_pools] bad handle.");
        }
        return mlx_kquant::direct_program_pools(tab[handle]);
      },
      "handle"_a,
      "Test hook: (entries, live) of the pools the record's program is "
      "assigned in; (0, 0) with no program.");
  m.def(
      "_direct_assign_fault",
      &mlx_kquant::direct_assign_fault,
      "n"_a,
      "Test hook: of the buffers this thread's direct replays and bound "
      "calls make for their pools from now, the n-th (from 0) raises; -1 "
      "for none. Once.");
  m.def(
      "bound_session_close",
      [](int session) {
        auto& st = kq_session_table();
        if (session >= 0 && session < int(st.size()) && st[session]) {
          mlx_kquant::bound_close(*st[session]);
          st[session].reset();
        }
      },
      "session"_a,
      "Drop a bound session. A buffer it holds open is committed first, and "
      "a failure of the session is not raised here.");
  m.def(
      "fused_binding_info",
      [](int binding) {
        auto& bt = kq_binding_table();
        if (binding < 0 || binding >= int(bt.size()) || !bt[binding]) {
          throw std::invalid_argument(
              "[mlx_kquant.fused_binding_info] bad binding.");
        }
        auto i = mlx_kquant::fused_binding_info(*bt[binding]);
        nb::dict d;
        d["output_bytes"] = i.output_bytes;
        d["param_bytes"] = i.param_bytes;
        d["blob_bytes"] = i.blob_bytes;
        d["scratch_bytes"] = i.scratch_bytes;
        d["pool_bytes"] = i.pool_bytes;
        return d;
      },
      "binding"_a,
      "Bytes a binding holds.");
  m.def(
      "fused_unbind",
      [](int binding) {
        auto& bt = kq_binding_table();
        if (binding >= 0 && binding < int(bt.size())) {
          bt[binding].reset();
        }
      },
      "binding"_a,
      "Drop a binding and the buffers it holds.");
  m.def(
      "fuse_release",
      [](int handle) {
        auto& tab = kq_fused_table();
        if (handle >= 0 && handle < int(tab.size())) {
          tab[handle].reset();
        }
      },
      "handle"_a,
      "Drop a recorded graph and the arrays it holds.");
  m.def(
      "env_cache",
      [](bool on) { return mlx_kquant::kq_env_cache(on); },
      "on"_a,
      "Turn the cache of KQ_* environment reads on or off and drop what it "
      "holds; returns the previous setting. Off by default: every lever is "
      "read from the environment on every call. After env_cache(True) a "
      "lever is read once per thread; call env_cache(True) again after "
      "changing a lever to have it read again.");

  m.def(
      "cb_commit_mark",
      [](const mx::array& x) { return mlx_kquant::cb_commit_mark(x); },
      "x"_a,
      R"(
        x unchanged, as a node that is a command buffer boundary: when it
        is evaluated on the GPU, mlx ends and commits the buffer encoded
        so far (nothing happens on an empty buffer or on the CPU). With
        the caps of set_cb_caps set high for an eval, the marks in its
        graph are its only boundaries.
      )");
  m.def(
      "cb_commit_marks",
      []() { return mlx_kquant::cb_commit_marks(); },
      "Boundaries cb_commit_mark has made in this process.");
  m.def(
      "cb_probe",
      [](const mx::array& x) { return mlx_kquant::cb_probe(x); },
      "x"_a,
      R"(
        x unchanged, as a node whose GPU eval logs the commits the
        evaluating thread has made (cb_probe_log). It encodes nothing, so
        it moves no boundary. For tests of how an eval splits into command
        buffers.

        The probe runs on the default stream, or on s when it is built
        inside mx.stream(s). A probe on another stream than the work it
        follows adds a fence between the two streams. The thread keeps one
        count, summed over every stream it has probed since its log was
        last read, and a stream's commits count from that stream's first
        probe on. Probes on the default stream, the default stream again
        and a new stream can log [0, 3, 3]: the third entry is the count of
        the default stream's commits, the new stream's own adding none yet.
      )");
  m.def(
      "cb_probe_log",
      &mlx_kquant::cb_probe_log,
      R"(
        Return and clear the calling thread's cb_probe log.

        Returns:
            list[int]: one entry per probe evaluated on the GPU, in order:
            the number of command buffers this thread committed between the
            first probe and this one, however far apart the probes are,
            summed over the streams its probes ran on, each counted from
            its own first probe.
      )");
  m.def(
      "set_cb_caps",
      &mlx_kquant::set_cb_caps,
      "max_ops"_a,
      "max_mb"_a,
      R"(
        Set MLX's global command-buffer split caps at runtime, over
        MLX_MAX_OPS_PER_BUFFER and MLX_MAX_MB_PER_BUFFER. Decode wants
        coarse buffers, deep prefill fine ones, so servers flip these per
        phase. A thread that holds caps of its own (set_thread_cb_caps)
        keeps them.

        Args:
            max_ops (int): ops per command buffer, in [1, 2^30].
            max_mb (int): MB per command buffer, in [1, 2^30].

        Returns:
            tuple: the previous global (max_ops, max_mb). An
            mx.config.scoped_update of these keys on the calling thread
            shows through.
      )");
  m.def(
      "set_thread_cb_caps",
      &mlx_kquant::set_thread_cb_caps,
      "max_ops"_a,
      "max_mb"_a,
      R"(
        Set command-buffer split caps for the calling thread only. They
        replace the thread's earlier caps from this call, win over the
        global caps, and apply to every eval the thread runs until
        clear_thread_cb_caps. A thread that exits holding caps leaks a
        few bytes and does not crash.

        Args:
            max_ops (int): ops per command buffer, in [1, 2^30].
            max_mb (int): MB per command buffer, in [1, 2^30].

        Returns:
            tuple: the caps the thread encoded with before the call.
      )");
  m.def(
      "clear_thread_cb_caps",
      &mlx_kquant::clear_thread_cb_caps,
      R"(
        Drop the calling thread's caps from set_thread_cb_caps, so it
        encodes with the global caps again. A no-op on a thread that holds
        none.
      )");

  m.def(
      "skinny_matmul",
      &mlx_kquant::skinny_matmul,
      "x"_a,
      "w"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        y = x @ w.T at token widths 1..16 against a small-N, large-K
        weight in nn.Linear layout, f32 accumulate. Fills the GEMV-to-GEMM
        cliff MLX hits at M >= 2 on these shapes.

        Args:
            x (array): [..., M, K], 1 <= M <= 16, K a multiple of 4;
                float16/bfloat16/float32.
            w (array): [N, K] weight, dtype matching x or float32;
                float16 or bfloat16 also with float32 x.

        Returns:
            array: [..., M, N]; float32 when either operand is, else the
            x dtype.
      )");

  m.def(
      "kv_append",
      &mlx_kquant::kv_append,
      "buf"_a,
      "x"_a,
      "offset"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "params"_a = nb::none(),
      "offset_slot"_a = 0,
      R"(
        Append rows to a KV cache buffer without copying the buffer. With
        ``params`` (an evaluated int32 parameter block, see fuse_graph) the
        offset is read from ``params[offset_slot]`` when the kernel is
        encoded.

        Writes x into rows [offset, offset + x.shape[2]) of axis 2 of buf
        and returns an array that shares buf's data. Every array that
        shares that buffer sees the new rows, including ones built before
        the call, while a view of the rows below offset still reads its
        old rows. The caller must make sure no other holder reads or
        writes the rows it appends. A buf that is not row-contiguous is
        copied first. Inference only.

        Args:
            buf (array): cache buffer [B, H, capacity, D]; a 1-, 2- or
                4-byte dtype.
            x (array): rows [B, H, n, D] in the dtype of buf; any strides.
            offset (int): first row to write; offset + n <= capacity.

        Returns:
            array: buf's shape and dtype, sharing buf's data.
      )");

  m.def(
      "kv_append_batch",
      &mlx_kquant::kv_append_batch,
      "bufs"_a,
      "x"_a,
      "offsets"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Append rows of x [B, H, n, D] into B independent [1, H, cap_i, D]
        buffers at per-row offsets without copying the buffers.
      )");

  nb::class_<mlx_kquant::KVStream>(m, "KVStream")
      .def(
          nb::init<int, int, int, mlx::core::Dtype>(),
          "heads"_a,
          "width"_a,
          "tokens_per_row"_a,
          "dtype"_a)
      .def_rw("heads", &mlx_kquant::KVStream::heads)
      .def_rw("width", &mlx_kquant::KVStream::width)
      .def_rw("tokens_per_row", &mlx_kquant::KVStream::tokens_per_row)
      .def_rw("dtype", &mlx_kquant::KVStream::dtype);

  nb::class_<mlx_kquant::KVPoolRef>(m, "KVPoolRef")
      .def(
          nb::init<
              std::vector<mlx::core::array>,
              std::vector<int64_t>,
              std::vector<int64_t>,
              mlx::core::array,
              int,
              std::vector<mlx_kquant::KVStream>,
              mlx::core::array,
              int,
              int>(),
          "slabs"_a,
          "extent_pages"_a,
          "region_offsets"_a,
          "table"_a,
          "pool_page_rows"_a,
          "streams"_a,
          "params"_a,
          "row_slot"_a = 0,
          "len_slot"_a = -1)
      .def_rw("slabs", &mlx_kquant::KVPoolRef::slabs)
      .def_rw("extent_pages", &mlx_kquant::KVPoolRef::extent_pages)
      .def_rw("region_offsets", &mlx_kquant::KVPoolRef::region_offsets)
      .def_rw("table", &mlx_kquant::KVPoolRef::table)
      .def_rw("pool_page_rows", &mlx_kquant::KVPoolRef::pool_page_rows)
      .def_rw("streams", &mlx_kquant::KVPoolRef::streams)
      .def_rw("params", &mlx_kquant::KVPoolRef::params)
      .def_rw("row_slot", &mlx_kquant::KVPoolRef::row_slot)
      .def_rw("len_slot", &mlx_kquant::KVPoolRef::len_slot);

  m.def(
      "kv_append_strided",
      &mlx_kquant::kv_append_strided,
      "buf"_a,
      "x"_a,
      "offset"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "params"_a = nb::none(),
      "offset_slot"_a = 0,
      R"(
        Append rows to a head-strided KV slab view without copying the buffer.

        buf must have shape [B, H, capacity, width] and strides
        [H * head_stride, head_stride, width, 1] with head_stride >= capacity *
        width, at any itemsize-aligned byte offset. Writes x [B, H, n, width]
        into rows [offset, offset + n) in place and returns an array sharing
        buf's buffer, offset, and strides. Every array sharing the underlying
        buffer sees the write. The caller must ensure no other holder reads or
        writes the rows being appended. With params (evaluated int32 vector)
        the offset is read from params[offset_slot] at encode time.
      )");

  m.def(
      "kv_pool_view",
      &mlx_kquant::kv_pool_view,
      "slab"_a,
      "extent_pages"_a,
      "pool_page_rows"_a,
      "kv_stream"_a,
      "region_offset"_a,
      "row0"_a,
      "rows"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Zero-copy strided view [1, heads, rows, width] of stream rows
        [row0, row0 + rows) inside one slab extent.
      )");

  m.def(
      "kv_pool_gather",
      &mlx_kquant::kv_pool_gather,
      "pool"_a,
      "start"_a,
      "count"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Gather logical token rows [start, start + count) across all streams of
        a paged KV pool row into contiguous [1, heads, count / tokens_per_row,
        width] arrays. Unmapped or out-of-bounds page entries return 0xFF bytes
        (NaN in float streams, all bits set in integer streams).
      )");

  m.def(
      "kv_pool_gather_rows",
      &mlx_kquant::kv_pool_gather_rows,
      "pool"_a,
      "indices"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Gather arbitrary logical stream rows named by 1-D [N] or 2-D [B, N]
        int32/uint32 indices across all streams of a paged KV pool, returning
        contiguous [B, heads, N, width] arrays per stream (B=1 for 1-D).
        Negative int32 indices write zeros. When pool.len_slot >= 0, rows at
        or past params[len_slot + b] // tokens_per_row (and unmapped or
        out-of-bounds pages) write 0xFF bytes without reading table entries
        past ceil(row_end / stream_page_rows).
      )");

  m.def(
      "kv_pool_scatter",
      &mlx_kquant::kv_pool_scatter,
      "pool"_a,
      "xs"_a,
      "start"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Scatter per-stream [1, heads, rows, width] arrays into a paged KV pool
        row starting at logical token offset start. Writes in place and returns
        every slab sharing its buffer. The caller must ensure no other holder
        reads or writes the destination rows. Validates target pages on the
        host when table and params are evaluated.
      )");

  m.def(
      "kv_pool_append",
      &mlx_kquant::kv_pool_append,
      "pool"_a,
      "xs"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Append per-stream [B, heads, rows, width] arrays into a paged KV pool
        at each batch row's live length (params[len_slot + b] into table row
        params[row_slot + b]). Rows with negative params[row_slot + b] or
        negative params[len_slot + b] are treated as no-op rows. Writes in
        place and returns every slab sharing its buffer. The caller must ensure
        no other holder reads or writes the destination rows. Validates target
        pages and batch-row disjointness on the host when table and params are
        evaluated.
      )");

  m.def(
      "sdpa_decode_gqa_pool",
      [](mx::array q,
         const mlx_kquant::KVPoolRef& pool,
         float scale,
         const std::optional<mx::array>& sinks,
         int splits,
         int tile_c,
         const std::optional<mx::array>& starts,
         const std::optional<mx::array>& ends,
         const std::optional<mx::array>& pages,
         int max_kv_len,
         bool return_lse,
         int k_stream_idx,
         int v_stream_idx,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_decode_gqa_pool_lse(
              std::move(q),
              pool,
              scale,
              sinks,
              splits,
              tile_c,
              starts,
              ends,
              pages,
              max_kv_len,
              k_stream_idx,
              v_stream_idx,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_decode_gqa_pool(
            std::move(q),
            pool,
            scale,
            sinks,
            splits,
            tile_c,
            starts,
            ends,
            pages,
            max_kv_len,
            k_stream_idx,
            v_stream_idx,
            s));
      },
      "q"_a,
      "pool"_a,
      "scale"_a,
      "sinks"_a = nb::none(),
      "splits"_a = 0,
      "tile_c"_a = 0,
      "starts"_a = nb::none(),
      "ends"_a = nb::none(),
      "pages"_a = nb::none(),
      nb::kw_only(),
      "max_kv_len"_a = 0,
      "return_lse"_a = false,
      "k_stream_idx"_a = 0,
      "v_stream_idx"_a = 1,
      "stream"_a = nb::none(),
      R"(
        Decode/verify GQA attention over a dense (K, V) or 6-stream affine
        8-bit group-64 (kw, ks, kb, vw, vs, vb) paged KV pool. Optional
        k_stream_idx and v_stream_idx select the K and V streams in dense
        pools (supporting 1-stream K == V MLA and N-stream pools).

        Takes a KVPoolRef in place of contiguous k and v tensors, with
        extent-class specialization (1, 4, or 16 bound slabs) and
        bounds-checked page table reads (p < ceil(row_end / pool_page_rows)).
        Supports B >= 1, head_dim in {64, 128, 256, 512}, qL in [1, 4],
        optional sinks, starts, ends (overriding params[len_slot + b]),
        per-tile pages, and return_lse.

        max_kv_len is a hard upper bound on every row's length (not a hint):
        pass max_kv_len > 0 whenever ends/params lengths are unevaluated (0
        with unevaluated lengths raises ValueError), and rebuild any replayed
        graph before a row grows past max_kv_len. Known lengths outside
        [0, min(max_kv_len, table_cols * pool_page_rows)] raise ValueError.
        Runtime or replayed lengths outside that range (or unmapped pages in
        the active range) return NaN in output and lse for that row.
      )");

  m.def(
      "sdpa_fa_verify_pool",
      [](mx::array q,
         const mlx_kquant::KVPoolRef& pool,
         float scale,
         int q_len,
         int splits,
         const std::optional<mx::array>& starts,
         const std::optional<mx::array>& ends,
         int window,
         int max_kv_len,
         bool return_lse,
         int k_stream_idx,
         int v_stream_idx,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_fa_verify_pool_lse(
              std::move(q),
              pool,
              scale,
              q_len,
              splits,
              starts,
              ends,
              window,
              max_kv_len,
              k_stream_idx,
              v_stream_idx,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_fa_verify_pool(
            std::move(q),
            pool,
            scale,
            q_len,
            splits,
            starts,
            ends,
            window,
            max_kv_len,
            k_stream_idx,
            v_stream_idx,
            s));
      },
      "q"_a,
      "pool"_a,
      "scale"_a,
      "q_len"_a,
      "splits"_a = 0,
      nb::kw_only(),
      "starts"_a = nb::none(),
      "ends"_a = nb::none(),
      "window"_a = 0,
      "max_kv_len"_a = 0,
      "return_lse"_a = false,
      "k_stream_idx"_a = 0,
      "v_stream_idx"_a = 1,
      "stream"_a = nb::none(),
      R"(
        Batched speculative-verify attention over a dense (K, V) paged KV
        pool. Optional k_stream_idx and v_stream_idx select the K and V
        streams (supporting 1-stream K == V MLA and N-stream pools).

        Mirrors sdpa_fa_verify (B >= 1, q_len up to 64 or 32 at head_dim 512,
        single-dispatch q_chunks, optional per-row starts/ends and sliding
        window, return_lse) with extent-class specialization (1, 4, or 16 bound
        slabs) and bounds-checked page table reads (p < ceil(row_end /
        pool_page_rows)).

        max_kv_len is a hard upper bound on every row's length (not a hint):
        pass max_kv_len > 0 whenever ends/params lengths are unevaluated (0
        with unevaluated lengths raises ValueError), and rebuild any replayed
        graph before a row grows past max_kv_len. Known lengths outside
        [0, min(max_kv_len, table_cols * pool_page_rows)] raise ValueError.
        Runtime or replayed lengths outside that range (or unmapped pages in
        the active range) return NaN in output and lse for that row.
      )");

  m.def(
      "sdpa_paged_rows_pool",
      &mlx_kquant::sdpa_paged_rows_pool,
      "q"_a,
      "pool"_a,
      "scale"_a,
      "pages"_a,
      "ends"_a = nb::none(),
      "splits"_a = 0,
      "page_rows"_a = 0,
      "tail_page"_a = false,
      "window"_a = -1,
      nb::kw_only(),
      "k_stream_idx"_a = 0,
      "v_stream_idx"_a = 1,
      "max_kv_len"_a = 0,
      "stream"_a = nb::none(),
      R"(
        Paged block-sparse attention over a dense KVPoolRef. Mirrors
        sdpa_paged_rows (head_dim in {64, 128, 256, 512}, per-query or
        per-head pages, optional ends overriding params[len_slot + b],
        tail_page, window) with extent-class specialization (1, 4, 16)
        and CPU fallback.

        max_kv_len is a hard token upper bound: pass max_kv_len > 0 whenever
        ends or params lengths are unevaluated and rebuild any direct-replayed
        graph before a row grows past max_kv_len. Evaluated lengths outside
        [0, min(max_kv_len, table_cols * pool_page_rows)] raise ValueError.
        Runtime or replayed overflow, invalid table rows, or unmapped active
        pages return NaN for that query row.
      )");

  m.def(
      "sdpa_fa_indexed_pool",
      &mlx_kquant::sdpa_fa_indexed_pool,
      "q"_a,
      "pool"_a,
      "idx"_a,
      "scale"_a,
      "splits"_a = 0,
      nb::kw_only(),
      "ends"_a = nb::none(),
      "kv_stream_idx"_a = 0,
      "max_kv_len"_a = 0,
      "stream"_a = nb::none(),
      R"(
        Index-gathered attention over a 1-head 512-wide latent stream in a
        KVPoolRef (K == V). Mirrors sdpa_fa_indexed with NAX and simdgroup
        paths, extent-class specialization (1, 4, 16), optional ends, and
        CPU fallback.

        max_kv_len is a hard token upper bound: pass max_kv_len > 0 whenever
        ends or params lengths are unevaluated and rebuild any direct-replayed
        graph before the row grows past max_kv_len. Evaluated lengths outside
        [0, min(max_kv_len, table_cols * pool_page_rows)] raise ValueError.
        Runtime or replayed overflow, invalid table rows, or unmapped active
        pages return NaN.
      )");

  m.def(
      "qsa_batch_dense_attend_pool",
      &mlx_kquant::qsa_batch_dense_attend_pool,
      "q"_a,
      "pool"_a,
      "scale"_a,
      nb::kw_only(),
      "causal"_a = false,
      "k_stream_idx"_a = 0,
      "v_stream_idx"_a = 1,
      "max_kv_len"_a = 0,
      "stream"_a = nb::none(),
      R"(
        Batched dense attention over a KVPoolRef for q [B, H, L, D] in
        float32 or cache dtype (float16/bfloat16), supporting causal or
        non-causal masking, extent classes 1/4/16, and CPU fallback.

        max_kv_len is a hard token upper bound: pass max_kv_len > 0 when
        params is unevaluated and rebuild any direct-replayed graph before a
        row grows past max_kv_len. Evaluated lengths outside [0,
        min(max_kv_len, table_cols * pool_page_rows)] raise ValueError.
        Runtime or replayed overflow, invalid table rows, or unmapped active
        pages return NaN for that batch row.
      )");

  m.def(
      "qsa_batch_sparse_attend_pool",
      &mlx_kquant::qsa_batch_sparse_attend_pool,
      "q"_a,
      "pool"_a,
      "pages"_a,
      "scale"_a,
      nb::kw_only(),
      "page_rows"_a = 4,
      "tail_page"_a = true,
      "causal"_a = false,
      "k_stream_idx"_a = 0,
      "v_stream_idx"_a = 1,
      "max_kv_len"_a = 0,
      "stream"_a = nb::none(),
      R"(
        Batched sparse attention over a KVPoolRef using per-(batch, query)
        selected page lists [B, L, n_pages] in int32 or uint32. Preserves
        fp32 Q and NAX MQA (G multiple of 16, D == 256) dispatch with
        extent classes 1/4/16 and CPU fallback.

        max_kv_len is a hard token upper bound: pass max_kv_len > 0 when
        params is unevaluated and rebuild any direct-replayed graph before a
        row grows past max_kv_len. Evaluated lengths outside [0,
        min(max_kv_len, table_cols * pool_page_rows)] raise ValueError.
        Runtime or replayed overflow, invalid table rows, or unmapped active
        pages return NaN for that row.
      )");

  m.def(
      "dsa_indexer_score_decode_pool",
      &mlx_kquant::dsa_indexer_score_decode_pool,
      "queries"_a,
      "pool"_a,
      "weights"_a,
      "q_offset"_a,
      "ratio"_a,
      nb::kw_only(),
      "stream_idx"_a = 0,
      "cand"_a = nb::none(),
      "max_kv_len"_a = 0,
      "q_offset_slot"_a = -1,
      "stream"_a = nb::none(),
      R"(
        Decode-width lightning-indexer scores over a paged KV pool key stream
        (stream_idx, heads=1, width=128, tokens_per_row >= 1) for H in
        {4, 8, 16, 32, 64} and runtime qL in [1, 8], with GPU and CPU paths.
        Supports optional cand [B, qL, NC], float32 head weights, and GPU
        per-row q_offset via q_offset_slot in pool.params. max_kv_len is a hard
        token upper bound (pass max_kv_len > 0 when params is unevaluated or
        for direct replay, and rebuild any replayed graph before a row grows
        past max_kv_len). Evaluated lengths outside [0, min(max_kv_len,
        table_cols * pool_page_rows)] raise ValueError. Runtime out-of-range
        lengths, invalid table rows, negative q_offset, or unmapped active
        pages return NaN, while masked or out-of-range candidate columns
        return finite_min.
      )");

  m.def(
      "qsa_batch_sparse_select_pool",
      &mlx_kquant::qsa_batch_sparse_select_pool,
      "queries"_a,
      "pool"_a,
      "weights"_a,
      "q_offsets"_a,
      "ratio"_a,
      "topk"_a,
      nb::kw_only(),
      "stream_idx"_a = 0,
      "max_kv_len"_a = 0,
      "q_offset_slot"_a = -1,
      "stream"_a = nb::none(),
      R"(
        Batched sparse indexer scoring and radix top-k over a paged KV pool
        key stream (stream_idx, heads=1, width=128, tokens_per_row >= 1),
        returning int32 [B, L, topk] for H in {4, 8, 16, 32, 64}, L in [1, 8],
        and topk in {511, 512, 2048}, with GPU and CPU paths. Pass q_offsets=[]
        when q_offset_slot >= 0. Pass max_kv_len=0 with evaluated params for
        tight per-row scratch and top-k (excluded from direct graph replay), or
        max_kv_len > 0 for lazy params and direct graph replay.

        max_kv_len is a hard token upper bound: evaluated lengths outside
        [0, min(max_kv_len, table_cols * pool_page_rows)] raise ValueError,
        and callers must rebuild any direct-replayed graph before a row grows
        past max_kv_len. At runtime or under replay, any (b, j) row that
        encounters a NaN score (length out of bounds, invalid table row,
        negative q_offset_slot, or unmapped active page) poisons the entire
        (b, j) output row with -1 (0xFFFFFFFFu), which
        qsa_batch_sparse_attend_pool skips.
      )");

  m.def(
      "sdpa_sparse_decode_pool",
      &mlx_kquant::sdpa_sparse_decode_pool,
      "q"_a,
      "window"_a,
      "pool"_a,
      "idx"_a,
      "scale"_a,
      "sinks"_a = nb::none(),
      "win_mask"_a = nb::none(),
      "sel_mask"_a = nb::none(),
      "splits"_a = 0,
      nb::kw_only(),
      "score_tail"_a = 0,
      "rope_freqs"_a = nb::none(),
      "rope_offsets"_a = nb::none(),
      "rope_o_inv"_a = false,
      "o_groups"_a = 0,
      "o_group_first"_a = false,
      "pool_stream_idx"_a = 0,
      "scales_stream_idx"_a = -1,
      "max_pool_rows"_a = 0,
      "stream"_a = nb::none(),
      R"(
        Sparse MLA decode attention over a contiguous local window plus a
        paged KVPoolRef latent stream (D=512 unpacked or FP4 packed with
        scales_stream_idx >= 0, or D=576 with score_tail=64 unpacked).
        Supports NAX and ALU split/merge paths, extent classes 1/4/16,
        sinks, masks, tail-RoPE, o_groups, and CPU fallback.

        max_pool_rows is a hard upper bound in stream rows (tokens //
        tokens_per_row): pass max_pool_rows > 0 when params is unevaluated and
        rebuild any direct-replayed graph before a row grows past
        max_pool_rows. Evaluated row lengths past max_pool_rows or table
        capacity raise ValueError. Runtime or replayed overflow, invalid table
        rows, or unmapped selected pages return NaN for that query row.
      )");

  m.def(
      "sdpa_sparse_prefill_pool",
      &mlx_kquant::sdpa_sparse_prefill_pool,
      "q"_a,
      "window"_a,
      "pool"_a,
      "idx"_a,
      "scale"_a,
      "band"_a,
      "sinks"_a = nb::none(),
      "sel_mask"_a = nb::none(),
      nb::kw_only(),
      "score_tail"_a = 0,
      "left_padding"_a = nb::none(),
      "pool_stream_idx"_a = 0,
      "scales_stream_idx"_a = -1,
      "max_pool_rows"_a = 0,
      "stream"_a = nb::none(),
      R"(
        Sparse MLA prefill attention over a banded local window plus a
        paged KVPoolRef latent stream (D=512 unpacked or FP4 packed with
        scales_stream_idx >= 0, or D=576 with score_tail=64 unpacked).
        Supports NAX and ALU prefill paths, extent classes 1/4/16, sinks,
        sel_mask, left_padding, and CPU fallback.

        max_pool_rows is a hard upper bound in stream rows (tokens //
        tokens_per_row): pass max_pool_rows > 0 when params is unevaluated and
        rebuild any direct-replayed graph before a row grows past
        max_pool_rows. Evaluated row lengths past max_pool_rows or table
        capacity raise ValueError. Runtime or replayed overflow, invalid table
        rows, or unmapped selected pages return NaN for that query row.
      )");

  m.def(
      "sdpa_decode_gqa_kvarn_pool",
      [](mx::array q,
         const mlx_kquant::KVPoolRef& pool,
         mx::array stage_k,
         mx::array stage_v,
         float scale,
         int k_bits,
         int v_bits,
         const std::optional<mx::array>& sinks,
         int splits,
         int tile_c,
         const std::optional<mx::array>& starts,
         const std::optional<mx::array>& ends,
         int tail_rows,
         bool full_visibility,
         int max_kv_len,
         bool return_lse,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_decode_gqa_kvarn_pool_lse(
              std::move(q),
              pool,
              std::move(stage_k),
              std::move(stage_v),
              scale,
              k_bits,
              v_bits,
              sinks,
              splits,
              tile_c,
              starts,
              ends,
              tail_rows,
              full_visibility,
              max_kv_len,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_decode_gqa_kvarn_pool(
            std::move(q),
            pool,
            std::move(stage_k),
            std::move(stage_v),
            scale,
            k_bits,
            v_bits,
            sinks,
            splits,
            tile_c,
            starts,
            ends,
            tail_rows,
            full_visibility,
            max_kv_len,
            s));
      },
      "q"_a,
      "pool"_a,
      "stage_k"_a,
      "stage_v"_a,
      "scale"_a,
      "k_bits"_a,
      "v_bits"_a,
      "sinks"_a = nb::none(),
      "splits"_a = 0,
      "tile_c"_a = 0,
      "starts"_a = nb::none(),
      "ends"_a = nb::none(),
      nb::kw_only(),
      "tail_rows"_a = 0,
      "full_visibility"_a = false,
      "max_kv_len"_a = 0,
      "return_lse"_a = false,
      "stream"_a = nb::none(),
      R"(
        Decode/verify GQA attention over a 4-stream KVarN sealed-record paged
        KV pool ([codes_k, axes_k, codes_v, axes_v], tokens_per_row = 128,
        pool_page_rows % 128 == 0) plus per-row float16 stage_k/stage_v
        [B, n_kv_heads, sink_cap + 128, D].

        Supports B >= 1, head_dim in {128, 256, 512}, qL in [1, 4],
        k_bits/v_bits in {2, 3, 4, 5, 6, 8}, optional sinks, starts, ends,
        tail_rows, full_visibility, and return_lse.

        max_kv_len is a hard upper bound on every row's length (not a hint):
        pass max_kv_len > 0 whenever ends/params lengths are unevaluated, and
        rebuild any replayed graph before a row grows past max_kv_len. Known
        lengths outside [0, min(max_kv_len, sink_cap + table_cols *
        pool_page_rows + 127)] raise ValueError. Runtime or replayed lengths
        outside that range (or unmapped record pages in the active range)
        return NaN in output and lse for that row.
      )");

  m.def(
      "sdpa_fa_verify_kvarn_pool",
      [](mx::array q,
         const mlx_kquant::KVPoolRef& pool,
         mx::array stage_k,
         mx::array stage_v,
         float scale,
         int q_len,
         int k_bits,
         int v_bits,
         int splits,
         const std::optional<mx::array>& starts,
         const std::optional<mx::array>& ends,
         int window,
         int tail_rows,
         bool full_visibility,
         int max_kv_len,
         bool return_lse,
         mx::StreamOrDevice s) -> nb::object {
        if (return_lse) {
          auto outs = mlx_kquant::sdpa_fa_verify_kvarn_pool_lse(
              std::move(q),
              pool,
              std::move(stage_k),
              std::move(stage_v),
              scale,
              q_len,
              k_bits,
              v_bits,
              splits,
              starts,
              ends,
              window,
              tail_rows,
              full_visibility,
              max_kv_len,
              s);
          return nb::make_tuple(outs[0], outs[1]);
        }
        return nb::cast(mlx_kquant::sdpa_fa_verify_kvarn_pool(
            std::move(q),
            pool,
            std::move(stage_k),
            std::move(stage_v),
            scale,
            q_len,
            k_bits,
            v_bits,
            splits,
            starts,
            ends,
            window,
            tail_rows,
            full_visibility,
            max_kv_len,
            s));
      },
      "q"_a,
      "pool"_a,
      "stage_k"_a,
      "stage_v"_a,
      "scale"_a,
      "q_len"_a,
      "k_bits"_a,
      "v_bits"_a,
      "splits"_a = 0,
      nb::kw_only(),
      "starts"_a = nb::none(),
      "ends"_a = nb::none(),
      "window"_a = 0,
      "tail_rows"_a = 0,
      "full_visibility"_a = false,
      "max_kv_len"_a = 0,
      "return_lse"_a = false,
      "stream"_a = nb::none(),
      R"(
        Batched speculative-verify attention over a 4-stream KVarN
        sealed-record paged KV pool plus per-row float16 stage_k/stage_v.

        Supports B >= 1, head_dim in {128, 256, 512}, q_len up to 64 (32 at
        head_dim 512), k_bits/v_bits in {2, 3, 4, 5, 6, 8}, optional starts,
        ends, window, tail_rows, full_visibility, and return_lse.

        max_kv_len is a hard upper bound on every row's length (same
        ValueError, runtime NaN, and direct-replay rebuild contract as
        sdpa_decode_gqa_kvarn_pool).
      )");

  m.def(
      "kv_pool_copy_rows",
      &mlx_kquant::kv_pool_copy_rows,
      "slabs"_a,
      "extent_pages"_a,
      "region_offsets"_a,
      "streams"_a,
      "moves"_a,
      "pool_page_rows"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Copy rows across paged KV pool slabs in parallel for all streams.
        moves is an int32 [n, 3] array of (src_page, dst_page, rows). All
        dst_page entries in one call must be distinct and disjoint from all
        src_page entries. Split overlapping moves into separate waves. Writes
        in place and returns every slab sharing its buffer. The caller must
        ensure no other holder reads or writes the destination rows. Validates
        page bounds and move disjointness on the host when moves is evaluated.
      )");

  m.def(
      "kv_pool_fill",
      &mlx_kquant::kv_pool_fill,
      "slabs"_a,
      "extent_pages"_a,
      "region_offsets"_a,
      "streams"_a,
      "ranges"_a,
      "pool_page_rows"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Fill paged KV pool rows with 0xFF across all streams (NaN in float
        dtypes, all bits set in integer streams). ranges is an int32 [n, 3]
        array of (page, first_row, rows). Writes in place and returns every
        slab sharing its buffer. The caller must ensure no other holder reads
        or writes the filled rows. Validates page, row bounds, and
        tokens_per_row alignment (first_row and rows divisible by each
        stream's tokens_per_row) on the host when ranges is evaluated. Lazy
        unaligned ranges round inward to fully covered records.
      )");

  nb::class_<mlx_kquant::KVPageIOItem>(m, "KVPageIOItem")
      .def(nb::init<>())
      .def(
          nb::init<int, int64_t, int, int64_t, uint32_t>(),
          "fd"_a,
          "page_id"_a,
          "valid_rows"_a,
          "file_offset"_a,
          "expected_crc"_a = 0u)
      .def_rw("fd", &mlx_kquant::KVPageIOItem::fd)
      .def_rw("page_id", &mlx_kquant::KVPageIOItem::page_id)
      .def_rw("valid_rows", &mlx_kquant::KVPageIOItem::valid_rows)
      .def_rw("file_offset", &mlx_kquant::KVPageIOItem::file_offset)
      .def_rw("expected_crc", &mlx_kquant::KVPageIOItem::expected_crc);

  nb::class_<mlx_kquant::KVPageIOResult>(m, "KVPageIOResult")
      .def(nb::init<>())
      .def_rw(
          "bytes_transferred", &mlx_kquant::KVPageIOResult::bytes_transferred)
      .def_rw("crc32c", &mlx_kquant::KVPageIOResult::crc32c)
      .def_rw("failed_idx", &mlx_kquant::KVPageIOResult::failed_idx)
      .def_rw("failed_errno", &mlx_kquant::KVPageIOResult::failed_errno);

  nb::class_<mlx_kquant::KVSidecarTensorDesc>(m, "KVSidecarTensorDesc")
      .def(nb::init<>())
      .def(
          nb::init<uint32_t, int32_t, uint16_t, int, std::vector<int64_t>>(),
          "tensor_tag"_a,
          "layer_idx"_a,
          "dtype_code"_a,
          "ndim"_a,
          "shape"_a)
      .def_rw("tensor_tag", &mlx_kquant::KVSidecarTensorDesc::tensor_tag)
      .def_rw("layer_idx", &mlx_kquant::KVSidecarTensorDesc::layer_idx)
      .def_rw("dtype_code", &mlx_kquant::KVSidecarTensorDesc::dtype_code)
      .def_rw("ndim", &mlx_kquant::KVSidecarTensorDesc::ndim)
      .def_rw("shape", &mlx_kquant::KVSidecarTensorDesc::shape);

  m.def(
      "crc32c",
      [](nb::handle data, uint32_t init) {
        const bool sw_crc =
            (mlx_kquant::kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
        PyBufferGuard guard(data.ptr());
        const auto* ptr = static_cast<const uint8_t*>(guard.view.buf);
        const size_t len = static_cast<size_t>(guard.view.len);
        if (len >= 4096) {
          nb::gil_scoped_release nogil;
          return mlx_kquant::crc32c_impl(ptr, len, init, sw_crc);
        }
        return mlx_kquant::crc32c_impl(ptr, len, init, sw_crc);
      },
      "data"_a,
      "init"_a = 0u,
      R"(
        Compute Castagnoli CRC32C (RFC 3720) over any C-contiguous Python
        buffer (bytes, bytearray, memoryview, or ndarray).

        Pass the previous return value as init to hash incrementally across
        chunks. Releases the GIL for buffers of 4096 bytes or more while
        holding the buffer pin. Uses ARM CRC32 hardware instructions when
        available, or the slice-by-8 software path when KQ_KV_DISK_SW_CRC32=1
        is set.
      )");

  m.def(
      "kv_pool_pwrite_pages",
      [](const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
         const std::vector<int64_t>& extent_pages,
         const std::vector<std::vector<int64_t>>& layer_region_offsets,
         const std::vector<std::vector<mlx_kquant::KVStream>>& layer_streams,
         int pool_page_rows,
         const std::vector<mlx_kquant::KVPageIOItem>& items,
         const std::vector<nb::bytes>& page_hashes,
         const nb::bytes& layout_sig_hash,
         int64_t align_bytes,
         int num_threads) {
        const bool sw_crc =
            (mlx_kquant::kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
        std::vector<std::array<uint8_t, 16>> hashes;
        hashes.reserve(page_hashes.size());
        for (const auto& h : page_hashes) {
          hashes.push_back(
              bytes_to_hash16(h, "kv_pool_pwrite_pages", "page_hashes[i]"));
        }
        const auto layout_hash = bytes_to_hash16(
            layout_sig_hash, "kv_pool_pwrite_pages", "layout_sig_hash");
        // Verify and promote slabs while holding the GIL so no unscheduled or
        // in-flight array reaches off-GIL C++ code.
        for (const auto& slabs : layer_slabs) {
          for (const auto& sl : slabs) {
            if (sl.has_value() && !sl->is_available()) {
              throw std::invalid_argument(
                  "[mlx_kquant.kv_pool_pwrite_pages] slab must be evaluated "
                  "and available (call mx.eval first).");
            }
          }
        }
        nb::gil_scoped_release nogil;
        return mlx_kquant::kv_pool_pwrite_pages_impl(
            layer_slabs,
            extent_pages,
            layer_region_offsets,
            layer_streams,
            pool_page_rows,
            items,
            hashes,
            layout_hash,
            align_bytes,
            num_threads,
            sw_crc);
      },
      "layer_slabs"_a,
      "extent_pages"_a,
      "layer_region_offsets"_a,
      "layer_streams"_a,
      "pool_page_rows"_a,
      "items"_a,
      nb::kw_only(),
      "page_hashes"_a,
      "layout_sig_hash"_a,
      "align_bytes"_a = 16384,
      "num_threads"_a = 1,
      R"(
        Pack and write paged KV slab pages directly to POSIX file descriptors
        through 16 KiB-aligned 4 MiB strip buffers with PG09 footers and
        Castagnoli CRC32C checksums. Releases the GIL.

        All non-None slabs must be evaluated and row-contiguous. Dropped
        extents are represented by None slabs paired with extent_pages[e] == 0.
        Each item writes payload bytes in (layer, stream, head) order followed
        by a 64-byte PG09 footer, zero-padded to align_bytes (a power of 2 in
        [4096, 67108864], default 16384). Returns KVPageIOResult with per-item
        CRC32C digests and any I/O failure indices and errnos. Set
        KQ_KV_DISK_SW_CRC32=1 to force the software CRC32C path.
      )");

  m.def(
      "kv_pool_pread_pages",
      [](const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
         const std::vector<int64_t>& extent_pages,
         const std::vector<std::vector<int64_t>>& layer_region_offsets,
         const std::vector<std::vector<mlx_kquant::KVStream>>& layer_streams,
         int pool_page_rows,
         const std::vector<mlx_kquant::KVPageIOItem>& items,
         const std::vector<nb::bytes>& expected_page_hashes,
         const nb::bytes& layout_sig_hash,
         bool verify_crc,
         int num_threads,
         int64_t align_bytes) {
        const bool sw_crc =
            (mlx_kquant::kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
        std::vector<std::array<uint8_t, 16>> hashes;
        hashes.reserve(expected_page_hashes.size());
        for (const auto& h : expected_page_hashes) {
          hashes.push_back(bytes_to_hash16(
              h, "kv_pool_pread_pages", "expected_page_hashes[i]"));
        }
        const auto layout_hash = bytes_to_hash16(
            layout_sig_hash, "kv_pool_pread_pages", "layout_sig_hash");
        for (const auto& slabs : layer_slabs) {
          for (const auto& sl : slabs) {
            if (sl.has_value() && !sl->is_available()) {
              throw std::invalid_argument(
                  "[mlx_kquant.kv_pool_pread_pages] slab must be evaluated "
                  "and available (call mx.eval first).");
            }
          }
        }
        nb::gil_scoped_release nogil;
        return mlx_kquant::kv_pool_pread_pages_impl(
            layer_slabs,
            extent_pages,
            layer_region_offsets,
            layer_streams,
            pool_page_rows,
            items,
            hashes,
            layout_hash,
            verify_crc,
            num_threads,
            align_bytes,
            sw_crc);
      },
      "layer_slabs"_a,
      "extent_pages"_a,
      "layer_region_offsets"_a,
      "layer_streams"_a,
      "pool_page_rows"_a,
      "items"_a,
      nb::kw_only(),
      "expected_page_hashes"_a,
      "layout_sig_hash"_a,
      "verify_crc"_a = true,
      "num_threads"_a = 4,
      "align_bytes"_a = 16384,
      R"(
        Read and unpack PG09 page records directly into evaluated paged KV
        slabs through 16 KiB-aligned 4 MiB strip buffers. Releases the GIL.

        Destination page_id entries must be unique across items. align_bytes
        must be a power of 2 in [4096, 67108864] (default 16384). When
        verify_crc is true, checks footer CRC32C, payload CRC32C, and
        item.expected_crc. When verify_crc is false, still verifies PG09 magic,
        zero flags and reserved fields, valid_rows, payload_bytes,
        expected_page_hashes, and layout_sig_hash. Failed items report POSIX
        errno, -1 for CRC mismatch, or -2 for short read or corrupt frame in
        failed_errno. A failed read may leave partial or corrupt bytes in rows
        [0, valid_rows) of that destination slot, so callers must discard
        failed pages. Rows past valid_rows are always left untouched. Set
        KQ_KV_DISK_SW_CRC32=1 to force the software CRC32C path.
      )");

  m.def(
      "kv_sidecar_pwrite",
      [](int fd,
         const nb::bytes& header_meta_bytes,
         const std::vector<mx::array>& arrays,
         const std::vector<mlx_kquant::KVSidecarTensorDesc>& tensor_descs,
         const nb::bytes& cache_hash,
         int64_t align_bytes) {
        const bool sw_crc =
            (mlx_kquant::kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
        std::vector<uint8_t> hdr(header_meta_bytes.size());
        if (!hdr.empty()) {
          std::memcpy(hdr.data(), header_meta_bytes.data(), hdr.size());
        }
        const auto hash =
            bytes_to_hash16(cache_hash, "kv_sidecar_pwrite", "cache_hash");
        for (size_t t = 0; t < arrays.size(); ++t) {
          if (!arrays[t].is_available()) {
            throw std::invalid_argument(
                "[mlx_kquant.kv_sidecar_pwrite] arrays[" + std::to_string(t) +
                "] must be evaluated and available (call mx.eval first).");
          }
        }
        nb::gil_scoped_release nogil;
        return mlx_kquant::kv_sidecar_pwrite_impl(
            fd, hdr, arrays, tensor_descs, hash, align_bytes, sw_crc);
      },
      "fd"_a,
      "header_meta_bytes"_a,
      "arrays"_a,
      "tensor_descs"_a,
      "cache_hash"_a,
      nb::kw_only(),
      "align_bytes"_a = 16384,
      R"(
        Stream an SD09 sidecar file in a single aligned forward pass through a
        16 KiB-aligned 4 MiB strip buffer and release the GIL.

        All input arrays must be evaluated, and non-empty arrays must be
        row-contiguous (zero-size arrays of any stride are accepted). Validates
        the SD09 header, desc_table_offset, and tensor shapes (0 to 8 dims),
        writes 64-byte-aligned tensor payloads, appends the 96-byte descriptor
        table with per-tensor CRC32C checksums and the 64-byte ST09 trailer,
        and zero-pads to align_bytes (a power of 2 in [4096, 67108864], default
        16384). Raises RuntimeError on pwrite failure. Returns
        (disk_bytes, payload_crc32c). Set KQ_KV_DISK_SW_CRC32=1 to force the
        software CRC32C path.
      )");

  m.def(
      "array_pread_new",
      [](const std::vector<int64_t>& shape,
         mx::Dtype dtype,
         int fd,
         int64_t file_offset,
         uint32_t expected_crc,
         bool verify_crc) {
        const bool sw_crc =
            (mlx_kquant::kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
        nb::gil_scoped_release nogil;
        return mlx_kquant::array_pread_new_impl(
            shape, dtype, fd, file_offset, expected_crc, verify_crc, sw_crc);
      },
      "shape"_a,
      "dtype"_a,
      "fd"_a,
      "file_offset"_a,
      "expected_crc"_a = 0u,
      "verify_crc"_a = true,
      R"(
        Allocate an exclusive MLX array and read its raw bytes from fd at
        file_offset through a 16 KiB-aligned 4 MiB bounce buffer. Releases the
        GIL.

        Handles zero-size shapes without reading fd. Raises ValueError on
        invalid arguments, size overflow, short read, or CRC32C mismatch when
        verify_crc is true, and RuntimeError on pread failure. Set
        KQ_KV_DISK_SW_CRC32=1 to force the software CRC32C path.
      )");

  m.def(
      "slot_write",
      &mlx_kquant::slot_write,
      "buf"_a,
      "x"_a,
      "slots"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Scatter rows of x [M, ...] into pool buf [Cap, ...] at int32 row
        indices slots [M] without copying buf. Returns a view sharing buf.
      )");

  m.def(
      "qsa_batch_dense_attend",
      &mlx_kquant::qsa_batch_dense_attend,
      "q"_a,
      "kbs"_a,
      "kts"_a,
      "vbs"_a,
      "vts"_a,
      "bls"_a,
      "lens"_a,
      "scale"_a,
      nb::kw_only(),
      "causal"_a = false,
      "stream"_a = nb::none(),
      R"(
        Batched dense segmented attention over B independent (kb, kt, vb, vt)
        caches for q [B, H, L, D], with causal or non-causal masking.
      )");

  m.def(
      "qsa_batch_sparse_attend",
      &mlx_kquant::qsa_batch_sparse_attend,
      "q"_a,
      "kbs"_a,
      "kts"_a,
      "vbs"_a,
      "vts"_a,
      "bls"_a,
      "lens"_a,
      "pages"_a,
      "scale"_a,
      nb::kw_only(),
      "page_rows"_a = 4,
      "tail_page"_a = true,
      "causal"_a = false,
      "stream"_a = nb::none(),
      R"(
        Batched sparse segmented attention over B independent (kb, kt, vb, vt)
        caches using per-(batch, query) selected page lists [B, L, n_pages]
        in int32 or uint32 (negative int32 entries are skipped). On tensor-op
        GPUs, G >= 16 (multiple of 16), H % 16 == 0, D == 256, matching
        q/cache dtype, and B * (H // 16) * L >= 32 dispatch to the NAX MQA
        kernel unless KQ_QSA_MQA_NAX=0.
      )");

  m.def(
      "qsa_batch_sparse_select",
      &mlx_kquant::qsa_batch_sparse_select,
      "queries"_a,
      "bbs"_a,
      "bts"_a,
      "weights"_a,
      "q_offsets"_a,
      "ratio"_a,
      "topk"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Batched sparse indexer scoring and radix top-k over B independent
        segmented (base, tail) pooled block caches, returning int32 [B, L, topk]
        for H in {4, 8, 16, 32, 64}.
      )");

  m.def(
      "file_rows",
      &mlx_kquant::file_rows,
      "ids"_a,
      "path"_a,
      "offset"_a,
      "row_bytes"_a,
      "rows"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Read rows of a table straight from a file.

        The table is rows of row_bytes bytes starting at byte offset of
        the file. The rows are read in parallel on a CPU stream, as a
        graph node: the call returns at once and the reads start when ids
        is ready, so a decode loop keeps building its next step. Nothing
        of the table is mapped or wired. A row id outside [0, rows), or a
        row the read fails on, comes back as zeros and adds to
        file_rows_failures().

        Args:
            ids (array): integer row ids, any shape.
            path (str): the file.
            offset (int): byte offset of row 0.
            row_bytes (int): bytes per row.
            rows (int): rows in the table.
            stream: a CPU stream; the default CPU stream when unset.

        Returns:
            array: uint8 [*ids.shape, row_bytes].
      )");

  m.def(
      "file_rows_cache_stats",
      []() {
        auto s = mlx_kquant::file_rows_cache_stats();
        return std::make_tuple(s.hits, s.misses, s.bytes);
      },
      R"(
        The row cache of file_rows (KQ_FILE_ROWS_CACHE=N slots a table).

        Returns:
            tuple: rows served from the cache, rows read from the file
            while it was on, bytes the cache holds.
      )");

  m.def(
      "file_rows_failures",
      &mlx_kquant::file_rows_failures,
      R"(
        Rows file_rows returned as zeros since the process started.

        Returns:
            int: the count; it only grows.
      )");

  m.def(
      "buffer_id",
      [](mlx::core::array a) { return mlx_kquant::buffer_id(a); },
      "a"_a,
      R"(
        An id for the MLX allocation that holds an array's data.

        Two arrays alive at the same time get the same id exactly when
        they hold the same allocation: a view and the array it views, or
        kv_append's output and the buffer it wrote into. Reads the
        array's bookkeeping only, so it never evaluates the array or
        waits on work in flight. Call it from the thread that evaluates
        the array.

        Args:
            a (array): any array.

        Returns:
            int | None: the id, or None while the array has no memory
            (not yet evaluated, or empty).
      )");

  m.def(
      "route_shed",
      &mlx_kquant::route_shed,
      "indices"_a,
      "scores"_a,
      "slot_table"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        GPU-side routed-expert slot remap + residency shed for streamed MoE
        decode. Remaps routed expert ids to arena slots via slot_table
        (expert id -> slot, negative = non-resident), sheds every
        non-resident expert (a lazy graph cannot demand-read disk),
        renormalizes kept gate weights mass-preserving
        (score * S_all / S_kept), and reports misses for between-token
        prestaging. Shed entries keep a valid slot (the row's first kept
        slot, else 0) with a zero mix weight, so downstream gather kernels
        need no changes. All-miss rows return an all-zero mix.

        Args:
            indices (array): expert indices [T, R], uint32. R <= 64.
            scores (array): gate scores [T, R], float32.
            slot_table (array): [n_experts], int32; slot index or negative.

        Returns:
            tuple: (slots u32 [T, R], mix f32 [T, R],
            miss_ids i32 [T, R] front-packed descending-score with -1 pad,
            miss_scores f32 [T, R] aligned with 0 pad).
      )");

  m.def(
      "gather_qmm",
      &mlx_kquant::gather_qmm,
      "x"_a,
      "w"_a,
      "scales"_a,
      "kquant_type"_a,
      "lhs_indices"_a = nb::none(),
      "rhs_indices"_a = nb::none(),
      "transpose"_a = true,
      "sorted_indices"_a = false,
      nb::kw_only(),
      "out_scale"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Gather (mixture-of-experts) quantized matmul for GGUF K-quant weights.

        Args:
            x (array): float activations, at least 2-D.
            w (array): uint8 K-quant wire bytes shaped
                (n_experts, out_dims, bytes_per_row).
            scales (array): vestigial placeholder; ignored by the kernel.
            kquant_type (str): codec name, e.g. ``"q4_k"``.
            lhs_indices (array, optional): uint32 indices selecting x rows.
                Defaults to a plain arange.
            rhs_indices (array, optional): uint32 indices selecting expert
                weight matrices. Defaults to a plain arange.
            transpose (bool): whether each expert ``w`` is transposed
                ([out, in]). Default True.
            sorted_indices (bool): hint that the defaulted indices are sorted.
            out_scale (array, optional): float32 scale of each product, shape
                (1,), (out_dims,), (n_experts, 1) or (n_experts, out_dims):
                a row is the scale of the expert it is indexed by. nvfp4
                with ``transpose=True`` only (the ``.scale`` of an NVFP4
                GGUF).

        Returns:
            array: the gathered matmul result (x.dtype, float32 -> bfloat16).
      )");

  m.def(
      "expert_tile_map",
      &mlx_kquant::expert_tile_map,
      "indices"_a,
      "n_experts"_a,
      nb::kw_only(),
      "tile_rows"_a = 64,
      "stream"_a = nb::none(),
      R"(
        Build the gather_qmm_seg tile map from expert-sorted routing indices.

        Args:
            indices (array): 1-D uint32 expert ids, sorted ascending.
            n_experts (int): total expert count (sizes the map bound).
            tile_rows (int): tile height, 16, 32, 64, or 128. Pass the same
                value to gather_qmm_seg or planar_int8_gather_seg.

        Returns:
            tuple: (map, counts) -- uint32 [cap, 3] tile table of
            (expert, row_start, num_rows) tiling each segment into
            tile_rows-row tiles where only the last tile of a segment can be
            partial, plus
            uint32 [1] valid-tile count. Slots past the count are
            uninitialized; tile order is unspecified.
      )");

  m.def(
      "gather_qmm_seg",
      &mlx_kquant::gather_qmm_seg,
      "x"_a,
      "w"_a,
      "scales"_a,
      "kquant_type"_a,
      "map"_a,
      "counts"_a,
      nb::kw_only(),
      "tile_rows"_a = 64,
      "x_rows"_a = nb::none(),
      "out_scale"_a = nb::none(),
      "relu2_limit"_a = nb::none(),
      "stream"_a = nb::none(),
      R"(
        Segment-walking gather GEMM for expert-sorted MoE prefill.

        Args:
            x (array): float activations [rows, K], rows pre-sorted by
                expert, or with x_rows the unsorted activations [n, K].
            w (array): uint8 K-quant wire bytes shaped
                (n_experts, out_dims, bytes_per_row).
            scales (array): vestigial placeholder; ignored by the kernel.
            kquant_type (str): codec name, e.g. ``"iq2_xxs"``.
            map (array): uint32 [n_tiles, 3] rows of
                (expert, row_start, num_rows), num_rows <= tile_rows. Only the last
                tile of a segment may be partial; its dead row fragments are
                skipped in the MMA.
            counts (array): uint32 [1] valid-tile count. Valid tiles never
                span experts and must cover every sorted row exactly once
                (uncovered output rows are left unwritten). Use
                expert_tile_map to build both.
            tile_rows (int): the map's tile height, 64 or 128. Pass the
                value the map was built with; seg_tile_rows picks one.
            x_rows (array, optional): integer [rows], the x row each sorted
                row reads, each in [0, n) (not checked). An x row may be read
                by several sorted rows or by none. The matrix-unit kernel
                reads the rows in place; the other paths gather them first.
            out_scale (array, optional): as for gather_qmm, the row of
                each tile's expert.
            relu2_limit (float, optional): if set, applies clamped squared
                ReLU (relu(limit * tanh(x / limit))^2 for limit > 0, or
                relu(x)^2 for limit == 0). Must be finite, >= 0, and
                non-subnormal.

        Returns:
            array: [rows, out_dims], one row per sorted row (x.dtype,
            float32 -> bfloat16). Metal-only.
      )");

  m.def(
      "seg_tile_rows",
      &mlx_kquant::seg_tile_rows,
      "rows"_a,
      "n_experts"_a,
      "k"_a,
      "kquant_type"_a,
      R"(
        Tile height for expert_tile_map and gather_qmm_seg.

        128 where gather_qmm_seg runs its NAX kernel (seg_nax_enabled) and
        the mean rows per expert reach 96 (120 when k < 1024 and the
        codec's K tile stays 64), else 64. KQ_SEG_TILE_ROWS=64 or 128 (read
        live) pins it.

        Args:
            rows (int): expert-sorted rows (tokens times top-k).
            n_experts (int): experts in the weight stack.
            k (int): reduction size (input features).
            kquant_type (str): codec name.

        Returns:
            int: 64 or 128.
      )");

  m.def(
      "quantize",
      &mlx_kquant::quantize,
      "w"_a,
      "kquant_type"_a,
      "imatrix"_a = nb::none(),
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Encode a float weight tensor into GGUF K-quant wire bytes (CPU or Metal).

        Args:
            w (array): float weights; last dim a multiple of the codec's
                weights_per_block.
            kquant_type (str): codec name, e.g. ``"q4_k"``, ``"q8_0"``.
            imatrix (array, optional): 1-D float32 importance vector of length
                K = ``w.shape[-1]`` to steer the encoder.

        Returns:
            tuple[array, array]: ``(wq, scales)`` where ``wq`` is the uint8 wire
            bytes and ``scales`` is a vestigial uint8 placeholder of shape [1]
            (K-quant scales live inside ``wq``).
      )");

  // --- GGUF loader ---
  m.def(
      "load_gguf",
      [](const std::string& path,
         bool zero_copy,
         const std::vector<std::string>& skip,
         const std::vector<std::string>& untracked) {
        // Parse + mmap wrap can take seconds per shard; without the GIL
        // released a background load freezes the interpreter's UI threads.
        mlx_kquant::GgufLoadResult res = [&] {
          nb::gil_scoped_release nogil;
          return mlx_kquant::load_gguf(path, zero_copy, skip, untracked);
        }();

        nb::dict arrays;
        for (auto& [name, arr] : res.arrays) {
          arrays[nb::str(name.c_str())] = nb::cast(arr);
        }
        nb::dict codecs;
        for (auto& [name, codec] : res.codecs) {
          codecs[nb::str(name.c_str())] = nb::str(codec.c_str());
        }
        nb::dict metadata;
        for (auto& [key, value] : res.metadata) {
          metadata[nb::str(key.c_str())] = meta_to_py(value);
        }
        nb::dict shapes;
        for (auto& [name, dims] : res.tensor_shapes) {
          shapes[nb::str(name.c_str())] = nb::cast(dims);
        }
        return nb::make_tuple(arrays, codecs, metadata, shapes);
      },
      "path"_a,
      "zero_copy"_a = true,
      "skip"_a = std::vector<std::string>{},
      nb::kw_only(),
      "untracked"_a = std::vector<std::string>{},
      R"(
        Load a GGUF file's tensors and metadata directly from gguflib's mmap.

        With ``zero_copy=True`` (default) each tensor array is a no-copy view
        over the mmap (a Metal newBufferWithBytesNoCopy per tensor, kept mapped
        until the last viewing array is freed) - no per-tensor allocation or
        byte-copy. Each view's buffer is in MLX's residency sets, as a buffer
        MLX allocates is, so a wired limit raised with ``mx.set_wired_limit``
        wires it up to the limit, and it leaves the sets when the last viewing
        array is freed. With ``zero_copy=False`` every tensor is memcpy'd out
        of the mmap (~15 GB/s). Tensors that can't be wrapped no-copy, or that
        start off the byte boundary their codec's GPU kernels need, fall back
        to the copy path transparently.

        Args:
            path (str): GGUF file path.
            zero_copy (bool): view the mmap instead of copying (default True).
            skip (list[str]): tensor names to load no array for. Their shape
                and codec are still reported. Use it for a tensor the caller
                reads itself, such as a lookup table past the device max
                buffer length, which no MTLBuffer can hold.
            untracked (list[str]): tensor names to load as no-copy views
                whose Metal buffer MLX's allocator never tracks. Unlike the
                other views, the buffer joins none of MLX's residency sets,
                so a raised wired limit does not wire it, and
                ``mx.get_active_memory()`` does not count it. Use it for a
                large table read a few rows at a time on a CPU stream, whose
                pages should stay pageable. A GPU read of the view wires the
                whole buffer, not only the rows it reads, from the read
                until a short while after it; only reads on a CPU stream
                leave the pages pageable throughout. A listed tensor that
                cannot get such a view (no Metal backend, or a tensor the
                loader would copy) raises ``RuntimeError`` rather than load
                as a tracked copy. Needs ``zero_copy=True``. Names the file
                lacks are ignored, and a name also in ``skip`` is skipped.

        Returns:
            tuple[dict, dict, dict, dict]: ``(arrays, codecs, metadata, shapes)``:
              - arrays: tensor name -> mx.array. K-quant tensors are uint8 wire
                bytes (MLX axis order, byte-packed last dim) each with a 1-byte
                ``<prefix>.scales`` placeholder; F32/F16/BF16/I8/I16/I32 tensors
                keep their native dtype.
              - codecs: K-quant tensor name -> codec name ("q4_k", ...).
              - metadata: GGUF KV key -> decoded value (int/float/bool/str/list).
              - shapes: tensor name -> logical shape (GGUF native, innermost-first
                order; matches gguf-py ReaderTensor.shape).
      )");

  m.def(
      "zero_copy_view_count",
      &mlx_kquant::zero_copy_view_count,
      "Number of live zero-copy GGUF tensor views (registered mmap ranges).");

  m.def(
      "_mlx_residency",
      &mlx_kquant::mlx_residency_probe,
      "set_cap"_a = -1,
      "Test hook: MLX's residency sets as (bytes wired by MLX's count, sets, "
      "per-set cap, bytes Metal reports in the sets), or (-1, 0, 0, -1) when "
      "MLX keeps none (no Metal, or a GPU or OS without them). A set_cap of 0 "
      "or more first sets the per-set cap later inserts use; the cap returned "
      "is the one before.");

  m.def(
      "verify_zero_copy_views",
      [](nb::list items, std::vector<std::string> no_alias) {
        std::vector<std::pair<std::string, mx::array>> pairs;
        pairs.reserve(nb::len(items));
        for (nb::handle h : items) {
          auto t = nb::cast<nb::sequence>(h);
          pairs.emplace_back(
              nb::cast<std::string>(t[0]), nb::cast<mx::array>(t[1]));
        }
        return mlx_kquant::verify_zero_copy_views(pairs, no_alias);
      },
      "items"_a,
      "no_alias"_a = std::vector<std::string>{},
      R"(
        Check (name, array) pairs against the live zero-copy GGUF mappings.

        Returns a list of problem strings, one per violation: an array whose
        buffer sits inside a mapped GGUF tensor range but whose dtype differs
        from the wire dtype recorded at load (integer-to-integer reinterprets
        allowed), or an array named in ``no_alias`` that aliases any mapping
        (loader transforms must produce owned buffers). An empty list means
        clean. This detects buffer donation into the file mapping: a donated
        dtype-changing copy leaves an array typed X over wire bytes typed Y,
        and the write is dropped on read-only shared mappings. Arrays must be
        evaluated first. Metadata-only; no tensor data is read.

        Args:
            items (list[tuple[str, array]]): named arrays to check, e.g.
                ``mlx.utils.tree_flatten(model.parameters())``.
            no_alias (list[str]): names that must not alias any mapping.

        Returns:
            list[str]: problem descriptions; empty when clean.
      )");

  // --- feeder-loop support: writable zero-copy buffers + shared events ---

  m.def(
      "arena_alloc",
      [](const std::vector<int>& shape, int itemsize) {
        mlx::core::Dtype dt = mlx::core::uint8;
        switch (itemsize) {
          case 1:
            break;
          case 2:
            dt = mlx::core::uint16;
            break;
          case 4:
            dt = mlx::core::uint32;
            break;
          case 8:
            dt = mlx::core::uint64;
            break;
          default:
            throw std::invalid_argument(
                "[mlx_kquant.arena_alloc] itemsize must be 1, 2, 4 or 8.");
        }
        // With a wired limit set, MLX wires the new buffer here.
        auto [arr, addr] = [&] {
          nb::gil_scoped_release nogil;
          return mlx_kquant::arena_alloc(
              mlx::core::Shape(shape.begin(), shape.end()), dt);
        }();
        PyObject* mv = PyMemoryView_FromMemory(
            reinterpret_cast<char*>(addr),
            static_cast<Py_ssize_t>(arr.nbytes()),
            PyBUF_WRITE);
        if (mv == nullptr) {
          throw nb::python_error();
        }
        return nb::make_tuple(arr, nb::steal(mv));
      },
      "shape"_a,
      "itemsize"_a = 1,
      R"(
        Allocate a page-aligned host buffer wrapped zero-copy as a Metal
        shared-storage unsigned-integer array (dtype uint8/16/32/64 per
        ``itemsize``; wider itemsizes let a >2 GiB slot fit int32 shape dims).
        Releases the GIL while it allocates.

        Returns (array, memoryview): the same bytes seen from both sides,
        the memoryview always byte-addressed over the full allocation.
        The writable memoryview is the CPU feeder's window (os.preadv into
        slices of it reads disk straight into GPU-visible memory); the array
        is what kernels consume. The memoryview is valid only while the array
        is alive - hold them together. Writes become safely visible to GPU
        work encoded after an event_wait whose value the writer signals
        (shared_event_set) after writing; nothing else orders them.
      )");

  m.def(
      "residency_insert",
      [](mlx::core::array a) {
        nb::gil_scoped_release nogil;
        return mlx_kquant::residency_insert(a);
      },
      "a"_a,
      "Stage ``a``'s underlying Metal buffer for the device residency set "
      "(wired for the buffer's lifetime once residency_commit runs), so "
      "command buffers stop re-wiring its pages on every use. The array "
      "must have materialized data (evaluate first). Releases the GIL. "
      "False on non-Metal builds or missing data.");

  m.def(
      "residency_commit",
      &mlx_kquant::residency_commit,
      nb::call_guard<nb::gil_scoped_release>(),
      "Commit staged residency_insert additions and request residency. "
      "Releases the GIL, so other Python threads run while new pages are "
      "wired. False on non-Metal builds.");

  m.def(
      "residency_erase",
      [](mlx::core::array a) {
        nb::gil_scoped_release nogil;
        return mlx_kquant::residency_erase(a);
      },
      "a"_a,
      "Stage removal of ``a``'s buffer from the residency set (call before "
      "dropping a member buffer; takes effect at the next commit). "
      "Releases the GIL. False on non-Metal builds or missing data.");

  // --- shared-event stream primitives (feeder loop) ---

  m.def(
      "shared_event_create",
      &mlx_kquant::shared_event_create,
      "Create a process-wide MTLSharedEvent (signaled value 0); returns an "
      "opaque handle for the other shared_event_*/event_* calls. Metal-only.");

  m.def(
      "shared_event_destroy",
      &mlx_kquant::shared_event_destroy,
      "handle"_a,
      "Release a shared event. Live command buffers keep their own "
      "reference; encoding against a destroyed handle throws.");

  m.def(
      "shared_event_set",
      &mlx_kquant::shared_event_set,
      "handle"_a,
      "value"_a,
      "Host-side signal: set the event's value. Releases any encoded "
      "event_wait on a value <= the one set; setting 2**64 - 1 is the "
      "poison that un-wedges every wait on the event (watchdog recovery).");

  m.def(
      "shared_event_read",
      &mlx_kquant::shared_event_read,
      "handle"_a,
      "Current signaled value of the event (non-blocking).");

  m.def(
      "shared_event_wait",
      &mlx_kquant::shared_event_wait,
      "handle"_a,
      "value"_a,
      "timeout_ms"_a = -1,
      nb::call_guard<nb::gil_scoped_release>(),
      "Block the calling thread until the event reaches ``value``; releases "
      "the GIL. ``timeout_ms < 0`` waits forever. Returns False on timeout.");

  m.def(
      "event_signal",
      &mlx_kquant::event_signal,
      "x"_a,
      "handle"_a,
      "value"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Identity op on ``x`` that encodes an MTLSharedEvent signal at its
        position in evaluation order: the event reaches ``value`` only after
        all GPU work encoded before it (e.g. the router whose output the
        feeder is about to read) has completed. The result aliases ``x`` and
        must feed downstream compute or be evaluated - an unused output
        encodes nothing. On the CPU stream it is a plain identity.
      )");

  m.def(
      "event_wait",
      &mlx_kquant::event_wait,
      "x"_a,
      "handle"_a,
      "value"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      R"(
        Identity op on ``x`` that encodes an MTLSharedEvent wait at its
        position in evaluation order: GPU work encoded after it (e.g. an
        expert kernel reading staged weights) stalls until the event reaches
        ``value`` - normally from shared_event_set on the feeder thread, or
        the 2**64 - 1 poison to drain a wedged buffer. The result aliases
        ``x`` and must feed downstream compute or be evaluated. On the CPU
        stream it is a plain identity.
      )");
}
