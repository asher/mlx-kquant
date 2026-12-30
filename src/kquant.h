// Public C++ surface for mlx-kquant: the kq.* ops and their Primitive
// subclasses (toolchain self-checks, dequantize, quantized_matmul, gather_qmm,
// and quantize).
#pragma once

#include <array>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace mlx_kquant {

// ----------------------------- toolchain self-checks
// -----------------------------

// Directory containing the bundled mlx_kquant.metallib (colocated with
// _ext.so).
std::string metallib_dir();

// Load the bundled metallib via MLX's Metal device. Throws on failure.
// Returns false only on a non-Metal build.
bool metallib_loads();

// Sorted names of the kernels in the bundled metallib (empty on non-Metal
// builds).
std::vector<std::string> metallib_kernels();

// True in a build with the CMake option KQ_PROBE_KERNELS=ON: the metallib
// carries the probe tiles and the levers that select them are read.
bool probe_kernels();

// True when the GPU supports the NAX (tensor-core) matmul kernels (false on
// non-Metal builds and pre-NAX GPUs).
bool nax_available();

// GPU core count from the IOKit accelerator entry (KQ_GPU_CORES overrides
// it); 0 when unknown.
int gpu_core_count();

// The GPU's threadgroup memory limit in bytes; 0 on non-Metal builds.
int max_threadgroup_memory();

// Largest N at which the M=1 mat-vec takes the fine (2 rows per threadgroup)
// tiling for this codec; 0 means coarse. The calibrated ceiling unless
// KQ_GPU_CORES is set, which scales it by cores/40. On Metal only.
int qmv_fine_max_n(const std::string& kquant_type);

// The NAX qmm_t large-M row of a codec: bm, bn, wm, wn, swizzle_log, min_m,
// min_n, max_k and inherited (1 when the tile and floor are its loader
// class's); empty on non-Metal builds.
std::vector<int> nax_large_row(const std::string& kquant_type);

// The row that runs a plain transposed quantized_matmul as dequantize then
// the stock matmul by default, for an architecture string (as
// get_architecture gives it), NAX, a codec, the rows of x, N and K: min_m,
// min_k, max_k, min_n and max_n. Empty where the qmm_t kernel runs: on NAX
// GPUs, outside applegpu_g13 to g16 with a suffix other than p, for a codec
// without a row, below its floor in M and outside the K and N range.
std::vector<int> alu_dequantize_row(
    const std::string& arch,
    bool nax,
    const std::string& kquant_type,
    int M,
    int N,
    int K);

// Whether a plain transposed quantized_matmul on a 2-D weight on a GPU
// stream takes the dequantize route, for an architecture string, NAX, the
// KQ_DEQUANT_ROUTE mode ("auto", "off" or "force"), whether KQ_QMM_TILE
// pins the tile, a codec, the rows of x, N and K. The op decides with this.
bool dequantize_route_takes(
    const std::string& arch,
    bool nax,
    const std::string& mode,
    bool pinned,
    const std::string& kquant_type,
    int M,
    int N,
    int K);

// The K-lanes per output row (8 or 16) of the c32 MoE GLU gathers on a GPU
// with this architecture string (as get_architecture gives it), when
// KQ_MOE_NX does not force one.
int moe_c32_nx(const std::string& arch);

// Whether this codec has the one-row qmv_c32 kernel (the grid codecs and
// stq1_0).
bool codec_has_qmv_c32(const std::string& codec);

// Whether the MoE gathers of this codec take the c32 kernels at t = 1 by
// default on a GPU with this architecture string.
bool moe_c32_on(const std::string& arch, const std::string& codec);

// Whether the one-row quantized_matmul of this codec takes the c32 kernel by
// default on a GPU with this architecture string.
bool qmv_c32_on(const std::string& arch, const std::string& codec);

// Every kernel name the split-K dispatchers can build (qmm_splitk,
// qmm_nax_splitk, verify_mma, verify_nax and their fold), for the kernel
// name tests; empty on non-Metal builds.
std::vector<std::string> split_kernel_names();

// True when gather_qmm's sorted-rhs NAX GEMM leaf can serve `kquant_type`
// here: NAX hardware present, the codec ships NAX kernels, and KQ_DISABLE_NAX
// is unset (read live). Callers with their own sorted-prefill arms (e.g. the
// gather_qmm_seg switch arm) defer to gather_qmm when this holds.
bool nax_gather_enabled(const std::string& kquant_type);

// True when gather_qmm_seg runs its NAX kernel for `kquant_type` at input
// width `k`: nax_gather_enabled holds, k % 64 == 0, and
// KQ_DISABLE_GATHER_SEG_NAX is unset (read once; any value sets it).
// KQuantSwitchLinear's sorted arm takes its rows-per-expert rule here.
bool seg_nax_enabled(const std::string& kquant_type, int k);

// ----------------------------- ops -----------------------------

// Dequantize GGUF K-quant wire bytes `w` (uint8, last dim a multiple of the
// codec's bytes_per_block) into a float array. `scales` is a vestigial
// placeholder - K-quant scales live inside `w`; the argument exists only for
// buffer-signature parity with the Metal kernel and is otherwise ignored.
// group_size/bits are derived from `kquant_type`. Default output dtype is
// float16.
mx::array dequantize(
    const mx::array& w,
    const mx::array& scales,
    const std::string& kquant_type,
    std::optional<mx::Dtype> dtype = std::nullopt,
    mx::StreamOrDevice s = {});

// Quantized matmul: x (float) @ dequant(w). `w` is uint8 K-quant wire bytes,
// `scales` a vestigial placeholder (see dequantize). transpose=true means
// `w` is laid out [N, K] (the row-major weight convention). Output dtype is
// x.dtype(), except float32 x is promoted to bfloat16.
// group_size/bits are derived from `kquant_type`.
// Optional LoRA epilogue (lora_a [K, r], lora_b [r, N] in the activation
// dtype, lora_rows f32 [rows] per-row scale): out += lora_rows * (x @
// lora_a) @ lora_b as a second dispatch on the same output, any codec and
// route, zero extra graph ops. Inference-only (vjp throws with it set).
// Stacked adapters: lora_a [S, K, r] and lora_b [S, r, N] with lora_ids
// uint32 [rows], the stack entry of each row, remapped through lora_table
// (1-D, entries < 0 skip the row) when given.
// Optional out_scale (float32, [1] or [N], nvfp4 with transpose=true only):
// the product is out_scale * (x @ dequant(w)^T), scaled in the kernel
// before its one store and before the LoRA delta is added.
mx::array quantized_matmul(
    mx::array x,
    mx::array w,
    mx::array scales,
    const std::string& kquant_type,
    bool transpose = true,
    const std::optional<mx::array>& lora_a = std::nullopt,
    const std::optional<mx::array>& lora_b = std::nullopt,
    const std::optional<mx::array>& lora_rows = std::nullopt,
    const std::optional<mx::array>& lora_ids = std::nullopt,
    const std::optional<mx::array>& lora_table = std::nullopt,
    const std::optional<mx::array>& out_scale = std::nullopt,
    mx::StreamOrDevice s = {});

// Bias-fused quantized matmul: x (float) @ dequant(w) + bias, fusing the add
// into the same kernel dispatch instead of a separate elementwise op.
// Decode-only: x must carry exactly one row (x.shape(-2) == 1 after
// flattening leading batch dims), matching how KQuantLinear is called during
// B=1 token-at-a-time decode -- throws outside that shape. Only kquant_type
// "q8_0" is wired so far. transpose is always true (the only regime
// KQuantLinear uses); group_size/bits are derived from kquant_type. Callers
// should fall back to quantized_matmul() + a separate add for every other
// shape (prefill, verify/MTP) or codec.
mx::array quantized_matmul_qmv_bias(
    mx::array x,
    mx::array w,
    mx::array scales,
    mx::array bias,
    const std::string& kquant_type,
    const std::optional<mx::array>& lora_a = std::nullopt,
    const std::optional<mx::array>& lora_b = std::nullopt,
    const std::optional<mx::array>& lora_rows = std::nullopt,
    const std::optional<mx::array>& lora_ids = std::nullopt,
    const std::optional<mx::array>& lora_table = std::nullopt,
    mx::StreamOrDevice s = {});

// Gather (mixture-of-experts) quantized matmul: for each output row, select an
// expert weight matrix via `rhs_indices` and an x row via `lhs_indices`, then
// matmul. `w` is uint8 K-quant wire bytes shaped (n_experts, N, bytes_per_row);
// `scales` a vestigial placeholder (see dequantize). Either index defaults to a
// plain arange when omitted. `sorted_indices` enables an optimized path when
// the (defaulted) indices are sorted. Output dtype follows quantized_matmul.
// group_size/bits are derived from `kquant_type`. out_scale (nvfp4,
// transpose only) is float32 (1,), (N,), (E, 1) or (E, N) for E weight
// matrices: the result of an entry on matrix e is its product times
// out_scale, at row e for the last two shapes.
mx::array gather_qmm(
    mx::array x,
    mx::array w,
    mx::array scales,
    const std::string& kquant_type,
    std::optional<mx::array> lhs_indices = std::nullopt,
    std::optional<mx::array> rhs_indices = std::nullopt,
    bool transpose = true,
    bool sorted_indices = false,
    std::optional<mx::array> out_scale = std::nullopt,
    mx::StreamOrDevice s = {});

// Build the gather_qmm_seg tile map from expert-sorted routing indices, on
// GPU (no host sync). Returns {map, counts}: map uint32 [cap, 3] rows of
// (expert, row_start, num_rows) tiling each segment into tile_rows-row tiles
// (64 or 128) where only the last tile of a segment can be partial; counts
// uint32 [1] = the number of valid tiles. The cap is a shape-only upper
// bound; slots past counts are uninitialized and tile order is unspecified.
// Metal-only.
std::vector<mx::array> expert_tile_map(
    mx::array indices,
    int n_experts,
    int tile_rows = 64,
    mx::StreamOrDevice s = {});

// Segment-walking gather GEMM for expert-sorted MoE prefill. x is [R, K] rows
// pre-sorted by expert; w is uint8 wire bytes (n_experts, N, bytes_per_row);
// map / counts are the expert_tile_map outputs (or host-built equivalents):
// uint32 [*, 3] tile rows of (expert, row_start, num_rows <= tile_rows),
// tiles never spanning experts. tile_rows is the map's tile height, 64 or
// 128 (seg_tile_rows picks it). One dispatch computes
// y[row_start : row_start + num_rows] = x_seg @ dequant(w[expert]).T per tile
// at tiled-GEMM throughput; partial tiles skip dead row fragments in the MMA
// so ragged segments cost ~ceil(num_rows / 8) row fragments. Rows not
// covered by the valid tiles are left unwritten (the caller's map must cover
// every row exactly once). Output dtype follows quantized_matmul. With
// x_rows (1-D integers, one per sorted row), x is the unsorted rows and
// sorted row r is x[x_rows[r]]; the NAX kernel reads them in place, and on
// any other path the op gathers them first. out_scale as gather_qmm's,
// with the tile's expert. relu2_limit, when set, applies clamped squared
// ReLU (finite, >= 0, non-subnormal; 0 for relu(x)^2). Metal-only.
mx::array gather_qmm_seg(
    mx::array x,
    mx::array w,
    mx::array scales,
    const std::string& kquant_type,
    mx::array map,
    mx::array counts,
    int tile_rows = 64,
    std::optional<mx::array> x_rows = std::nullopt,
    std::optional<mx::array> out_scale = std::nullopt,
    std::optional<float> relu2_limit = std::nullopt,
    mx::StreamOrDevice s = {});

// gather_qmm_seg tile height for `rows` expert-sorted rows over n_experts
// experts at reduction size K: 128 where the NAX kernel runs
// (seg_nax_enabled) and the mean rows per expert reach 96 (120 when
// K < 1024 and the codec's K tile stays 64), else 64.
// KQ_SEG_TILE_ROWS=64|128 (read live) pins it. 64 on non-Metal builds.
int seg_tile_rows(
    int rows,
    int n_experts,
    int K,
    const std::string& kquant_type);

// Quantize (encode) a float weight tensor `w` into GGUF K-quant wire bytes.
// Returns {wq (uint8), scales_placeholder (uint8, shape [1])}: K-quant scales
// live inline in `wq`, so the second output is a vestigial placeholder kept for
// signature parity with dequantize/quantized_matmul. Optional `imatrix` (a 1-D
// float32 importance vector of length K = w.shape(-1)) steers the encoder.
// group_size/bits are derived from `kquant_type`. Runs on CPU or Metal. The
// last dim of `w` must be a multiple of the codec's weights_per_block.
std::vector<mx::array> quantize(
    const mx::array& w,
    const std::string& kquant_type,
    const std::optional<mx::array>& imatrix = std::nullopt,
    mx::StreamOrDevice s = {});

// Vector scaled-dot-product attention for large head dims (e.g. 512) that stock
// MLX's fused vector allowlist {64,96,128,256} excludes. q/k/v are float
// [B, n_q_heads, qL, D] / [B, n_kv_heads, kL, D] (GQA: n_q_heads % n_kv_heads
// == 0); q is made row-contiguous, k/v are read in place via their strides.
// `causal` applies an offset causal mask (query row i attends keys <= kL - qL +
// i). Returns the attention output [B, n_q_heads, qL, D]. Metal-only.
mx::array sdpa_vector(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    bool causal = true,
    mx::StreamOrDevice s = {});

// Decode/verify (qL 1..4) GQA attention tuned for long KV: fixed coarse
// contiguous key splits plus threadgroup-staged K/V tiles shared across the
// GQA group, so device memory reads the KV once per kv-head. Optional
// per-q-head attention sinks (an extra softmax logit with no value row).
// Optional per-batch-row key start offsets `starts` (int32 [B]) restrict row
// b's attention to keys [starts[b], kL) -- a left-padded batched KV cache --
// with fully padded-out key chunks skipped, not just masked. Values must be
// in [0, kL - qL]; out-of-range starts read as empty rows (zero output).
// Optional per-row key ends `ends` (int32 [B]) make kL the capacity bound:
// row b attends [starts[b], ends[b]) with its causal block at ends[b], so
// batched rows may differ in length without right-justification. Values
// are clamped to [0, kL]; a row needs at least qL keys above its start.
// q [B, n_q_heads, qL, D], k/v [B, n_kv_heads, kL, D] with contiguous D;
// head/seq strides are read in place. head_dim 64/128/256/512; gqa_factor
// <= 16. `splits` 0 picks the default; `tile_c` is the staged tile height
// (0 picks by head_dim). Metal-only.
mx::array sdpa_decode_gqa(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 32,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& k_scales = std::nullopt,
    const std::optional<mx::array>& k_biases = std::nullopt,
    const std::optional<mx::array>& v_scales = std::nullopt,
    const std::optional<mx::array>& v_biases = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    mx::StreamOrDevice s = {});

// sdpa_decode_gqa returning {out, lse}: lse [B, n_q_heads, qL] float32 is
// the natural-log softmax normalizer per query row (sinks included when
// present) -- the merge weight for combining attention over disjoint key
// regions (shared-prefix cascade).
std::vector<mx::array> sdpa_decode_gqa_lse(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 32,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& k_scales = std::nullopt,
    const std::optional<mx::array>& k_biases = std::nullopt,
    const std::optional<mx::array>& v_scales = std::nullopt,
    const std::optional<mx::array>& v_biases = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    mx::StreamOrDevice s = {});

// Decode/verify GQA attention over a KVarN-backed KV cache (kq_kvarn.h wire
// plus fp16 rotated stage), fused: sealed groups dequantize at tile stage,
// downstream attention is unchanged. Everything is rotated-domain: q must
// arrive WHT-rotated (kvarn_rotate) and the output is the rotated attention
// result (V rows are stored rotated), so the caller un-rotates it.
//
// Key layout (n = total keys): keys [0, min(n, sink_cap)) read stage rows
// [0, ..) directly (fp16 sink groups, sink_cap = stage rows - 128); the next
// floor((n - sink_cap) / 128) * 128 keys read sealed records in order; the
// remainder reads the live stage rows at [sink_cap, sink_cap + 128). Both
// stages are [B, Hkv, S_rows, D] fp16 with S_rows a multiple of 128 and
// >= 256. codes uint32 [B, Hkv, Gcap, (D / 128) * 512 * bits] (slice-minor
// records), axes fp16 [B, Hkv, Gcap, 3 * (D / 128), 128] per side (one
// scale/zp/other triplet per slice); Gcap only needs to cover the sealed
// groups. q [B, n_q_heads, qL, D] float16/bfloat16, qL 1 (decode) to 4
// (speculative-verify width). k_bits/v_bits in {2, 3, 4, 5, 6, 8} may
// differ. sinks/starts/splits/tile_c as sdpa_decode_gqa.
//
// Precision-tail body segments: n_attend > 0 walks only the first n_attend
// keys while the region map stays on the full n-key layout (the tail overlay
// covers the rest). full_visibility lifts the per-query causal clamp; it
// requires n_attend <= n - qL + 1 so every walked key precedes every query.
// Ragged batches: `ends` (int32 [B]) as sdpa_decode_gqa, with n the capacity
// bound and the region map derived from each row's own end; `tail_rows` is
// then the per-row form of n_attend (row b walks [starts[b], ends[b] -
// tail_rows)), never combined with it, and full_visibility requires
// tail_rows >= qL. head_dim 128, 256 or 512. Metal-only.
mx::array sdpa_decode_gqa_kvarn(
    mx::array q,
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
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    int n_attend = 0,
    bool full_visibility = false,
    const std::optional<mx::array>& ends = std::nullopt,
    int tail_rows = 0,
    mx::StreamOrDevice s = {});

// sdpa_decode_gqa_kvarn returning {out, lse}; lse as sdpa_decode_gqa_lse.
std::vector<mx::array> sdpa_decode_gqa_kvarn_lse(
    mx::array q,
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
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    int n_attend = 0,
    bool full_visibility = false,
    const std::optional<mx::array>& ends = std::nullopt,
    int tail_rows = 0,
    mx::StreamOrDevice s = {});

// Speculative-verify attention on the GPU matrix units for a GQA-folded query
// tile. The caller folds q [B, Hq, qL, D] -> [B, Hkv * q_chunks, n_rows, D]
// (kv-major heads, with each contiguous block of q_chunks groups sharing one
// KV head) and passes the original qL, so folded row r is causally clamped to
// key <= kL - qL + (r % qL). One tile streams each contiguous KV split once
// (S = Q @ K^T and O += P @ V on NAX or simdgroup_matrix, float32
// accumulators, online softmax per row); the per-split partials merge through
// the shared kq_sdpa_gqa 2-pass reduction. Supports B >= 1, head_dim in
// {64, 128, 256, 512}, n_rows <= 64 (<= 32 at head_dim 512), qL in
// [1, max_rows], kL >= qL. k/v are read in place via their head/seq strides
// (head_dim contiguous). `splits` 0 picks the default. Optional starts and
// ends (int32 [B]) and sliding window bound the keys as in sdpa_decode_gqa:
// row b attends [starts[b], ends[b]) with its causal block ending at ends[b],
// and kL is the capacity (head_dim 64 to 256). Metal-only.
mx::array sdpa_fa_verify(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    int q_len,
    int splits = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int window = 0,
    mx::StreamOrDevice s = {});

// Index-gathered attention over a shared K/V latent (absorbed MLA decode
// with a sparse key selection). q [1, Hq, Q, D] attends, for query j, the
// key rows of kv [1, 1, N, D] listed in idx [Q, M] (int32; a negative or
// out-of-range entry is a padded slot). K and V are the one latent array.
// Each 32-head strip of a query walks its split of the list reading every
// listed row once from the latent: on tensor-op GPUs through a NAX tile
// kernel whose eight simdgroups each own a 64-column eighth of the head
// dim (S^T = K @ Q^T per eighth, summed through threadgroup memory, then
// P @ V from the same resident fragments), elsewhere through the head_dim
// 512 simdgroup tile of sdpa_fa_verify. The per-split partials merge as
// sdpa_fa_verify. Head_dim 512, float16/bfloat16, B == 1, any Hq. Returns
// [1, Hq, Q, D]. KQ_SDPA_IDX_NAX=0 forces the simdgroup kernel. Metal-only.
mx::array sdpa_fa_indexed(
    mx::array q,
    mx::array kv,
    mx::array idx,
    float scale,
    int splits = 0,
    mx::StreamOrDevice s = {});

// Fused shared-prefix cascade decode attention. Every batch row attends one
// COMMON prefix (stored once, [1, Hkv, P, D]) plus its own private suffix
// ([B, Hkv, Sp, D], optional per-row `starts` for left padding). Internally:
// the fa row-tile pass walks the shared prefix ONCE for all B*gqa folded
// query rows, the decode pass covers the private region per row, and both
// partial sets fold through one merge pass (the splits machinery is the LSE
// merge). Equivalent to sdpa_decode_gqa over the concatenated KV, reading
// the prefix once instead of B times. q [B, Hq, qL, D], qL in [1, 8]
// (verify width: per-row end-aligned causal on the private suffix, full
// visibility of the shared prefix); B*gqa*qL <= 64 (32 at head_dim 512);
// gqa <= 16; gqa*ceil(qL/2) <= 32 at qL > 1; Sp >= qL. Returns {out} or
// {out, lse} (lse [B, Hq, qL]) with return_lse.
//
// Quantized KV (mlx affine wire, bits 8 / group 64): pass all eight of
// k/v x scales/biases x shared/priv and both slabs bind as packed uint32
// words ([.., S, D/4]) with per-group scale/bias arrays ([.., S, D/64],
// q's dtype); dequant happens at tile stage, downstream math unchanged.
// All-eight-or-none; head_dim 512 not supported with quantized KV.
// Metal-only.
std::vector<mx::array> sdpa_decode_gqa_cascade(
    mx::array q,
    mx::array k_shared,
    mx::array v_shared,
    mx::array k_priv,
    mx::array v_priv,
    float scale,
    const std::optional<mx::array>& starts = std::nullopt,
    int splits_shared = 0,
    int splits_priv = 0,
    int tile_c = 0,
    bool return_lse = false,
    const std::optional<mx::array>& k_shared_scales = std::nullopt,
    const std::optional<mx::array>& k_shared_biases = std::nullopt,
    const std::optional<mx::array>& v_shared_scales = std::nullopt,
    const std::optional<mx::array>& v_shared_biases = std::nullopt,
    const std::optional<mx::array>& k_priv_scales = std::nullopt,
    const std::optional<mx::array>& k_priv_biases = std::nullopt,
    const std::optional<mx::array>& v_priv_scales = std::nullopt,
    const std::optional<mx::array>& v_priv_biases = std::nullopt,
    mx::StreamOrDevice s = {});

// Sparse page-gather decode: attend only the C-row pages listed per
// (batch, kv-head). pages is int32 [B, n_kv_heads, n_pages] with page
// indices into the key axis (page size = the head dim's staged tile:
// 32 at D<=128, 16 at D=256, 8 at D=512; tile_c=4 picks a 4-row page
// at D=256). qL == 1 only; fp16/bf16 KV.
// Optional `starts` (int32 [B]) restricts row b to keys [starts[b], N)
// -- left-padded batches; pad positions inside selected pages score
// -inf, so selecting a partially padded page stays exact.
mx::array sdpa_decode_gqa_paged(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    mx::array pages,
    int splits = 0,
    int tile_c = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    mx::StreamOrDevice s = {});

// Block-sparse FA prefill for QSA-style block selection: q [1, Hq, L, D]
// with Hq == 12 * Hkv and D == 256 (qwen4exp shape), k/v [1, Hkv, S, D].
// Queries fold into windows of 4; window w attends ONLY the 4-row key
// pages in pages[w, :counts[w]] (int32, -1 padded to max_pages), with
// pmask (uint16, same shape) bit qi selecting membership for query qi of
// the window, plus each query's own incomplete tail block (causal). The
// builder must include the window's tail-span blocks in the list and set
// membership bits only for blocks complete at that query. offset is query
// row 0's global position (S - L for a standard prefill chunk).
mx::array sdpa_prefill_block_sparse(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    mx::array pages,
    mx::array pmask,
    mx::array counts,
    int offset,
    mx::StreamOrDevice s = {});

// Paged attention for several queries with a page list each: query l of
// q [B, Hq, L, D] attends ONLY the key rows of the pages in pages[b, l]
// (int32 [B, L, n_pages], or [B, Hkv, L, n_pages] for a list per kv head; a
// negative entry is skipped, and a page is listed at most once per query)
// that lie below ends[b, l] (int32 [B, L]; without it every listed row
// counts). A page is page_rows key rows: 0 picks the head dim's tile (32 at
// head_dim 64/128, 16 at 256, 8 at 512), and 4 is instantiated at head_dim
// 256. k, v [B, Hkv, S, D] are read in place. With k_tail, v_tail
// [B, Hkv, T, D], key row r reads k, v when r < base_len and row
// r - base_len of the tails otherwise, so a cache held as a base and a
// decode tail needs no copy. With tail_page each query's list has one more
// page, ends[b, l] / page_rows: the partial page its end falls in.
// window picks the form. 0: every query walks its own pages in its own
// threadgroups, so the grid grows with the query count. n > 0: windows of n
// queries (n <= 32) each walk the union of their pages once, and a K/V tile
// is staged once for every query of the window that listed it; head_dim 512
// and windows whose rows do not fit a threadgroup take the per-query form.
// -1 picks by query count, and KQ_PAGED_ROWS_WINDOW overrides it. Returns
// [B, Hq, L, D]. Metal-only.
mx::array sdpa_paged_rows(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    mx::array pages,
    const std::optional<mx::array>& ends = std::nullopt,
    const std::optional<mx::array>& k_tail = std::nullopt,
    const std::optional<mx::array>& v_tail = std::nullopt,
    int base_len = 0,
    int splits = 0,
    int page_rows = 0,
    bool tail_page = false,
    int window = -1,
    mx::StreamOrDevice s = {},
    // With params (an int32 parameter block, see fuse_graph), base_len is
    // read from params[base_len_slot] when the kernel is encoded; the
    // base_len argument is then the value at graph build, for the checks.
    const std::optional<mx::array>& params = std::nullopt,
    int base_len_slot = 0);

// Sliding-window causal prefill attention: q [B, Hq, qL, D] are the last qL
// of the kL positions of k, v [B, Hkv, kL, D]; query row r (r = row + kL - qL)
// sees keys r - window < c <= r, plus sinks [Hq] (optional) in the softmax
// denominator. Only the key blocks inside each query block's window are
// read. D 64, 128 or 256, float16 or bfloat16, Hq a multiple of Hkv. Output
// [B, Hq, qL, D] laid out as [B, qL, Hq, D], as mx.fast SDPA lays it out.
// starts (optional, int32 [B]) skips the keys below starts[b] in batch row b
// (a left-padded batch); a query row below its start reads zeros.
// Requires the tensor-op units (nax_available()).
mx::array sdpa_prefill_window(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    int window,
    std::optional<mx::array> sinks = std::nullopt,
    std::optional<mx::array> starts = std::nullopt,
    mx::StreamOrDevice s = {});

// Quantizes the operands of sdpa_qk8: q [B, H, qL, 128] and k [B, Hk, kL,
// 128], bfloat16, H a multiple of Hk. Each row of q times scale becomes int8
// codes with a float32 scale (max |x| / 127, rounded to nearest), and each
// row of k minus k's mean over its kL rows likewise. Returns (q8, q_scale,
// k8, k_scale) with q8 [B, H, qL, 128], q_scale [B, H, qL], k8 [B, Hk, kL,
// 128] and k_scale [B, Hk, kL]. Any Metal GPU.
std::tuple<mx::array, mx::array, mx::array, mx::array> sdpa_qk8_inputs(
    mx::array q,
    mx::array k,
    float scale,
    mx::StreamOrDevice s = {});

// Attention with int8 Q K^T and bfloat16 P V: softmax(dequant(q8) .
// dequant(k8)^T) v without a mask, the inputs from sdpa_qk8_inputs (the
// scale is in q8). v [B, Hk, kL, 128] bfloat16. q8, k8 and v are read
// through their batch, head and row strides; q_scale and k_scale, float32
// and positive as sdpa_qk8_inputs returns them, may be strided too and are
// copied when they are not row-major. A slice of query
// rows, q8[:, :, a:b] with q_scale[:, :, a:b], returns the bits of those
// rows of the whole call. Output [B, H, qL, 128] bfloat16 laid out as
// [B, qL, H, 128], as mx.fast SDPA lays it out. Lossy.
// Requires the tensor-op units (nax_available()).
mx::array sdpa_qk8(
    mx::array q8,
    mx::array q_scale,
    mx::array k8,
    mx::array k_scale,
    mx::array v,
    mx::StreamOrDevice s = {});

// Int8 codes and float32 scales of the rows of x, the operands of
// int8_matmul. x is bfloat16, float16 or float32 [..., K]; each row splits
// into groups of group_size columns (the whole row when nullopt; the last
// group may be short), and for each group m = max |x|, s = max(m / 127,
// FLT_MIN) (1 / 127 when m is 0), codes = clamp(rint(x / s), -127, 127),
// ties to even. The floor keeps s normal. group_size is a
// multiple of 32. Returns (codes int8 of x's shape, scales float32 [..., G])
// with G = ceil(K / group_size), 1 without a group. Any Metal GPU.
std::tuple<mx::array, mx::array> int8_quantize_rows(
    mx::array x,
    std::optional<int> group_size = std::nullopt,
    mx::StreamOrDevice s = {});

// y = x8 w8^T with x8 [..., K] and w8 [N, K] int8 from int8_quantize_rows,
// K a multiple of 32: y[r, c] = sum over groups g of (int32 sum over the
// group of x8[r, k] w8[c, k]) x_scales[r, g], times w_scales[c], each
// group's sum exact and the sum over groups in float32 in group order.
// Without a group (or group_size >= K), y = float(acc) * x_scales[r, 0] *
// w_scales[c]. x_scales float32 [..., G], w_scales float32 [N]. Output
// [..., N] in out_dtype (bfloat16, float16 or float32), row-major. Lossy
// against the float product. Requires the tensor-op units
// (nax_available()).
mx::array int8_matmul(
    mx::array x8,
    mx::array x_scales,
    mx::array w8,
    mx::array w_scales,
    std::optional<int> group_size = std::nullopt,
    mx::Dtype out_dtype = mx::bfloat16,
    mx::StreamOrDevice s = {});

// Planar INT8 ops: row-major int8 weights [..., K] with separate per-channel
// ([...]) or grouped ([..., G]) float32/float16/bfloat16 scales.
mx::array planar_int8_dequantize(
    mx::array w8,
    mx::array w_scales,
    mx::Dtype dtype = mx::bfloat16,
    mx::StreamOrDevice s = {});

mx::array planar_int8_matmul(
    mx::array x,
    mx::array w8,
    mx::array w_scales,
    const std::string& mode = "auto",
    mx::StreamOrDevice s = {},
    std::optional<float> relu2_limit = std::nullopt);

mx::array planar_int8_moe_glu_gather(
    mx::array x,
    mx::array w_gate,
    mx::array s_gate,
    mx::array w_up,
    mx::array s_up,
    mx::array indices,
    const std::string& activation = "silu",
    const std::optional<mx::array>& sw_gate = std::nullopt,
    const std::optional<mx::array>& ss_gate = std::nullopt,
    const std::optional<mx::array>& sw_up = std::nullopt,
    const std::optional<mx::array>& ss_up = std::nullopt,
    mx::StreamOrDevice s = {});

mx::array planar_int8_gather_qmv_mix(
    mx::array h,
    mx::array w_down,
    mx::array s_down,
    mx::array indices,
    mx::array scores,
    const std::optional<mx::array>& sw_down = std::nullopt,
    const std::optional<mx::array>& ss_down = std::nullopt,
    const std::optional<mx::array>& shexp_pre = std::nullopt,
    mx::StreamOrDevice s = {});

mx::array planar_int8_gather_seg(
    mx::array x,
    mx::array w8,
    mx::array w_scales,
    mx::array map,
    mx::array counts,
    int tile_rows = 64,
    const std::optional<mx::array>& x_rows = std::nullopt,
    const std::optional<mx::array>& x8 = std::nullopt,
    const std::optional<mx::array>& x_scales = std::nullopt,
    const std::string& mode = "auto",
    mx::StreamOrDevice s = {});

mx::array planar_int8_glu_matmul(
    mx::array x,
    mx::array w_gate,
    mx::array s_gate,
    mx::array w_up,
    mx::array s_up,
    const std::string& activation = "silu",
    const std::optional<mx::array>& x8 = std::nullopt,
    const std::optional<mx::array>& x_scales = std::nullopt,
    const std::string& mode = "auto",
    mx::StreamOrDevice s = {});

mx::array planar_int8_gather_seg_glu(
    mx::array x,
    mx::array w_gate,
    mx::array s_gate,
    mx::array w_up,
    mx::array s_up,
    mx::array map,
    mx::array counts,
    int tile_rows = 64,
    const std::string& activation = "silu",
    const std::optional<mx::array>& x_rows = std::nullopt,
    const std::optional<mx::array>& x8 = std::nullopt,
    const std::optional<mx::array>& x_scales = std::nullopt,
    const std::string& mode = "auto",
    mx::StreamOrDevice s = {});

// Single-pass MoE routing pack for segmented MoE kernels: counts expert hits,
// builds the (map, counts) tile table, token row gather map x_rows, and
// inverse scatter indices inv_order in one dispatch (n_experts <= 512 on GPU;
// falls back to argsort + expert_tile_map for larger n_experts).
// indices: 2-D uint32 or int32 [T, k].
// Returns {map [cap, 3] u32, counts [1] u32, x_rows [T*k] u32,
//          inv_order [T*k] u32}.
std::vector<mx::array> moe_pack_tiles(
    mx::array indices,
    int n_experts,
    int tile_rows = 16,
    mx::StreamOrDevice s = {});

// sdpa_fa_verify returning {out, lse}: lse [B, Hkv * q_chunks, n_rows] float32
// is the natural-log softmax normalizer per folded row (cascade merge weight).
std::vector<mx::array> sdpa_fa_verify_lse(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    int q_len,
    int splits = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int window = 0,
    mx::StreamOrDevice s = {});

// sdpa_fa_verify over a KVarN-backed KV cache: the same GQA-folded query
// tile (q [1, Hkv, G*q_len, D] in the rotated domain, q_len in [1, 8],
// G*q_len <= 64, or 32 at head_dim 512) on the matrix units, with sealed
// records dequantized at tile stage exactly as sdpa_decode_gqa_kvarn does.
// Operands, n, n_attend and full_visibility follow sdpa_decode_gqa_kvarn;
// the output is rotated-domain like the query. This is the verify-width
// route: the vector kernel's per-query cost climbs steeply past two
// queries, while the matrix tile prices extra rows at nearly zero.
// head_dim 128, 256 or 512. Metal-only.
mx::array sdpa_fa_verify_kvarn(
    mx::array q,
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
    int splits = 0,
    int n_attend = 0,
    bool full_visibility = false,
    mx::StreamOrDevice s = {});

// sdpa_fa_verify_kvarn returning {out, lse}; lse as sdpa_fa_verify_lse.
std::vector<mx::array> sdpa_fa_verify_kvarn_lse(
    mx::array q,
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
    int splits = 0,
    int n_attend = 0,
    bool full_visibility = false,
    mx::StreamOrDevice s = {});

// Fused MoE GLU gather on the MLX packed mxfp4 layout: gate and up expert
// matvecs (sharing each activation load), expert biases, and the clamped
// SwiGLU epilogue out = (min(g, limit) * sigmoid(alpha * g)) * (clip(u,
// +-limit) + 1) in one dispatch. Decode-shaped: x [T, K] (one row per token,
// shared across that token's R expert slots), indices [T, R]; weights uint32
// [E, N, K/8] + scales uint8 [E, N, K/32] (group 32, 4-bit), biases [E, N].
// Returns [T, R, N] in x.dtype. Metal-only.
mx::array moe_glu_gather(
    mx::array x,
    mx::array gate_w,
    mx::array gate_scales,
    mx::array gate_bias,
    mx::array up_w,
    mx::array up_scales,
    mx::array up_bias,
    mx::array indices,
    float alpha = 1.702f,
    float limit = 7.0f,
    mx::StreamOrDevice s = {});

// Gathered matvec with the expert bias fused, same packed-mxfp4 layout as
// moe_glu_gather. x [T, R, K] (one row per expert slot), indices [T, R].
// Returns [T, R, N] in x.dtype. Metal-only.
mx::array gather_qmv_bias(
    mx::array x,
    mx::array w,
    mx::array scales,
    mx::array bias,
    mx::array indices,
    mx::StreamOrDevice s = {});

// gather_qmv_bias with the routing mix folded in: x [T, S, K] (one row per
// routed slot), indices [T, S], scores [T, S] (cast to f32). Each slot's
// matvec + expert bias accumulates in f32 weighted by its score -- replaces
// gather_qmv_bias + (y * scores).sum(-2). Returns [T, N]. Metal-only.
mx::array gather_qmv_mix_bias(
    mx::array x,
    mx::array w,
    mx::array scales,
    mx::array bias,
    mx::array indices,
    mx::array scores,
    mx::StreamOrDevice s = {});

// K-quant counterpart of moe_glu_gather: gate and up expert matvecs on GGUF
// wire bytes (n_experts, out_dims, bytes_per_row) sharing each activation
// load, with the GLU epilogue act(g) * u fused (act: "silu", "gelu",
// "silu_limit" -- clamps g from above and u to +-limit before silu(g) * u,
// deepseek-v4 LimitedSwiGLU semantics, requires limit > 0 -- or
// "swiglu_clamp" -- gpt-oss clamped SwiGLU with per-(expert, out_dim) f32
// gate/up biases, sigmoid slope alpha and a (u + 1) linear term; requires
// both biases [E, N], limit > 0 and alpha > 0; mxfp4/nvfp4 only -- or
// "swiglu_oai" -- the same clamped SwiGLU without biases, MiniMax-M3;
// requires limit > 0 and alpha > 0, every codec). Biases are accepted only
// with act "swiglu_clamp". x [T, K], indices [T, R]. Returns
// [T, R, N]. Metal-only; requires K % 256 == 0 and a codec with the fused
// kernel wired (full GGUF matrix).
// Optional nvfp4 output scales gate_scale and up_scale, given together with
// one shape: float32 (1,), (N,), (E, 1) or (E, N). Each multiplies its
// projection's float32 sum before the biases and the activation.
// absent: an index with bit 31 set names no expert, and its (row, slot)
// output is zeros. Takes no biases.
mx::array moe_glu_gather_kq(
    mx::array x,
    mx::array gate_w,
    mx::array up_w,
    const std::string& kquant_type,
    mx::array indices,
    const std::string& act = "silu",
    float limit = 0.0f,
    const std::optional<mx::array>& gate_bias = std::nullopt,
    const std::optional<mx::array>& up_bias = std::nullopt,
    float alpha = 0.0f,
    const std::optional<mx::array>& gate_scale = std::nullopt,
    const std::optional<mx::array>& up_scale = std::nullopt,
    const std::string& up_kquant_type = "",
    bool absent = false,
    mx::StreamOrDevice s = {});

// True when the codec has the fused MoE GLU/gather kernel family above.
bool codec_has_moe_glu(const std::string& kquant_type);

// True when the routed GLU gathers have a kernel for a gate stack in
// gate_type and an up stack in up_type: moe_glu_gather_kq with no shared
// expert given, else moe_glu_gather_shexp_kq with the shared expert's gate
// and up in these codecs, shared_slots routed experts wide. One codec for
// gate and up answers as codec_has_moe_glu and shexp_glu_combo_has_kernel.
bool moe_glu_pair_has_kernel(
    const std::string& gate_type,
    const std::string& up_type,
    const std::string& shexp_gate_type = "",
    const std::string& shexp_up_type = "",
    int shared_slots = 1);

// True when the fused MoE gathers on kquant_type run the qf kernels (the
// codec's tuned qmv_fast loops) instead of the Ext kernels. KQ_MOE_QF=0 or a
// forced KQ_MOE_NX keeps the Ext kernels; both are read live once set.
// False on a build without Metal.
bool moe_qf_kernels(const std::string& kquant_type);

// True when moe_glu_gather_shexp_kq has a kernel for expert stacks in
// kquant_type with the shared expert's gate in shexp_gate_type and its up
// in shexp_up_type ("silu" and "swiglu_oai" only when the three are not one
// upcast pair), for a shared expert shared_slots routed experts wide.
bool shexp_glu_combo_has_kernel(
    const std::string& kquant_type,
    const std::string& shexp_gate_type,
    const std::string& shexp_up_type,
    int shared_slots = 1);

// True when gather_qmv_mix_kq has a kernel for expert stacks in kquant_type
// with the shared expert's down tensor in shexp_type, for a shared expert
// shared_slots routed experts wide. slot_width is the routed expert width
// (the down input width); each shared slot must start on a whole
// shexp_type block, so shared_slots > 1 needs it.
bool shexp_mix_combo_has_kernel(
    const std::string& kquant_type,
    const std::string& shexp_type,
    int shared_slots = 1,
    int slot_width = 0);

// True when gather_qmv_mix_kq runs that combination on its slot-parallel
// kernel at decode and verify widths.
bool shexp_mix_slot_parallel(
    const std::string& kquant_type,
    const std::string& shexp_type,
    int shared_slots = 1,
    int slot_width = 0);

// DeepSeek-V4-Flash sparse attention: sliding local window + gathered
// indexer-selected pooled rows + per-head sinks in one dispatch (flash
// online softmax, f32 accumulation). q [B, 64, qL, 512] (qL >= 1: decode,
// MTP verify and prefill all use this kernel), local_kv [B, 1, localL, 512]
// (K == V shared latent), pooled [B, P, 512], topk_indices [B, 1, qL, N]
// uint32 (invalid/masked slots < 0 or >= the causal pooled horizon
// (q_offset + pos + 1) / compress_ratio contribute nothing), sinks [64].
// Returns [B, 64, qL, 512]. Metal-only.
mx::array dsa_sparse_attention(
    mx::array q,
    mx::array local_kv,
    mx::array pooled,
    mx::array topk_indices,
    mx::array sinks,
    float scale,
    int q_offset,
    int compress_ratio,
    int local_window,
    mx::StreamOrDevice s = {});

// DeepSeek-V4-Flash lightning-indexer relevance scores (steel GEMM):
// out[b, 0, m, n] = sum_h relu(q[b, h, m, :] . k[b, 0, n, :]) * w_h_m.
// q [B, H, M, 128] (H 16, 32 or 64), k [B, 1, N, 128]; weights either
// [B, M, H] ("lh" layout) or [B, H, M, 1]. fp32 weights are read as
// fp32 and the scores take the type of q and k. Requires M % 64 == 0 and
// N % 64 == 0 (pad or fall back Python-side; decode pads the single query
// row to 64 and keeps row 0). causal masks n > causal_q_offset + m with
// -inf (causal_q_offset -1 means N - M); with skip_causal_future_store the
// fully-masked tiles are left unwritten instead (only valid when the
// consumer never reads them, e.g. a causal_valid_prefix top-k).
// causal_ratio is for pooled keys, one key per causal_ratio positions:
// the mask is n >= (causal_q_offset + m + 1) / causal_ratio, which is the
// rule above at 1. Above 1, causal_q_offset is read as given, -1 included.
// Returns [B, 1, M, N]. Metal-only.
mx::array dsa_indexer_scores(
    mx::array queries,
    mx::array keys,
    mx::array weights,
    bool causal = true,
    int unused_causal_prefix_topk = 0,
    bool skip_causal_future_store = false,
    int causal_q_offset = -1,
    int causal_ratio = 1,
    mx::StreamOrDevice s = {});

// Per-row top-k arg-select over 16-bit float scores (2-pass radix over the
// orderable bit transform; one threadgroup per row). scores [B, 1, L, K]
// fp16/bf16, topk in {511, 512, 2048}, K >= topk. The selected set matches a
// full sort; intra-row order does not (threshold ties admitted in scan
// order). bucketed emits >threshold before ==threshold deterministically.
// causal_valid_prefix clamps each row's scan to K - L + row%L + 1 entries
// (scores laid out with queries as trailing rows) and emits the identity
// prefix when the valid range fits inside topk. Returns [B, 1, L, topk]
// uint32. Metal-only.
mx::array dsa_topk_indices(
    mx::array scores,
    int topk,
    bool bucketed = false,
    bool causal_valid_prefix = false,
    mx::StreamOrDevice s = {});

// Streaming slab-wise indexer top-k: computes the top-k key block indices
// for queries [B, H, M, 128] (H in {4, 16, 32, 64}, any M >= 1) over keys
// [B, 1, N, 128] (any N >= topk) and weights [B, M, H] or [B, H, M, 1]
// without materializing the full [B, 1, M, N] score matrix. Keys are walked
// in bounded slabs of at most slab_cols columns (default: sized to keep
// transient score memory <= 128 MiB), scoring each slab with the MMA or
// steel indexer kernel, selecting slab top-k, and bitonic-merging into the
// global top-k. Returns [B, 1, M, topk] uint32. Metal-only.
mx::array dsa_indexer_topk(
    mx::array queries,
    mx::array keys,
    mx::array weights,
    int topk = 512,
    bool causal = true,
    int causal_q_offset = -1,
    int causal_ratio = 1,
    int slab_cols = 0,
    mx::StreamOrDevice s = {});

// Decode-width lightning-indexer scores, fused: sum_h relu(q_h . k_p) * w_h
// for qL <= 8 query rows over every pooled row without materializing the
// [H, P] per-head scores. queries [B, H, qL, 128] with H 4, 16, 32 or 64,
// keys [B, P, 128] (the pooled cache, rank 3), weights [B, qL, H] with any
// positive global scale
// folded out (top-k invariant). Pooled visibility follows
// PoolingCache.make_mask(qL, q_offset): row i is visible to query j iff
// i < (q_offset + j + 1) / ratio, and every row is visible when qL == 1;
// invisible rows score the dtype's finite min. Returns [B, 1, qL, P] scores
// shaped for dsa_topk_indices. With cand [B, qL, NC] (int32/uint32 key
// rows, the candidate list of a two-level top-k) column c of query j scores
// row cand[b, j, c] and the result is [B, 1, qL, NC]; a negative or
// out-of-range entry scores the finite min. keys_tail [B, PT, 128] continues
// keys: row P + i is its row i, and the result covers P + PT rows.
// Metal-only.
mx::array dsa_indexer_score_decode(
    mx::array queries,
    mx::array keys,
    mx::array weights,
    int q_offset,
    int ratio,
    const std::optional<mx::array>& cand = std::nullopt,
    const std::optional<mx::array>& keys_tail = std::nullopt,
    mx::StreamOrDevice s = {},
    // With params (an int32 parameter block, see fuse_graph), q_offset is
    // read from params[q_offset_slot] when the kernel is encoded.
    const std::optional<mx::array>& params = std::nullopt,
    int q_offset_slot = 0);

// DeepSeek-V4-Flash indexer activation QAT round-trip, fused: 128-wide
// Hadamard (mlx hadamard_n butterfly order and 1/sqrt(128) scale, exactly)
// then the per-32-block FP4-E2M1 round-trip (scale 2^ceil(log2(amax/6)),
// amax floor FLT_MIN*6, clamp +-6, tie-to-even threshold ladder). x is any
// shape with a trailing dim of 128; returns the same shape and dtype.
// Bit-compatible with the mx.hadamard_transform + compiled fp4-core chain.
// hadamard false skips the transform: the FP4 round-trip on the raw row
// (the V4.1 indexer form). Metal-only.
mx::array
dsa_indexer_qat(mx::array x, bool hadamard = true, mx::StreamOrDevice s = {});

// Emit variant of dsa_indexer_qat: same Hadamard + E2M1 quantization, but
// returns the quantized wire form instead of the dequantized round-trip:
// {codes int8 (x's shape; E2M1 values doubled, in [-12, 12]),
//  scales float32 (x's shape with trailing 128 -> 4; per-32-block
//  power-of-two scale pre-folded as scale * 0.5)}.
// dequant = codes * scales (repeated over each 32 block) reproduces
// dsa_indexer_qat(x) bit-exactly, except negatives snapped to zero
// re-dequantize as +0.0 where the round-trip stores -0.0 (value-equal;
// scores unaffected). Feed to dsa_indexer_scores_q. Metal-only.
std::vector<mx::array> dsa_indexer_qat_quant(
    mx::array x,
    mx::StreamOrDevice s = {});

// Pack variant of dsa_indexer_qat_quant WITHOUT the Hadamard: x rows are
// already rotated and on the E2M1 grid (e.g. pooled keys cached as the
// fp16 output of dsa_indexer_qat). Same wire form; fixed point on
// on-grid rows (dequant == x bit-exactly, +0.0 for -0.0). Scale caveat:
// a block whose max is exactly 3*2^k re-derives scale 2^(k-1) where the
// in-graph quant may have chosen 2^k (the original scale is not a
// function of the on-grid values); codes double and every downstream
// dequant/scores_q result is bit-identical either way. Metal-only.
std::vector<mx::array> dsa_indexer_qat_pack(
    mx::array x,
    mx::StreamOrDevice s = {});

// FP4 rows at rest: x [..., D] (D % 16 == 0) -> {codes uint8 [..., D / 2]
// (E2M1 nibbles, low nibble first), scales uint8 [..., D / 16] (one E4M3
// byte per 16 values)}. Rows on ds4's latent QAT grid (scale = e4m3(amax /
// 6), values e2m1(v / scale) * scale) pack exactly: latent_fp4_unpack
// returns them bit-for-bit (a group may re-derive a smaller scale with
// doubled codes; the products are the same). Other rows take the QAT
// projection. The sparse attention kernels read this form directly
// (sdpa_sparse_decode / sdpa_sparse_prefill pool_scales). Metal-only.
std::vector<mx::array> latent_fp4_pack(mx::array x, mx::StreamOrDevice s = {});
mx::array latent_fp4_unpack(
    mx::array codes,
    mx::array scales,
    mx::Dtype dtype = mx::float16,
    mx::StreamOrDevice s = {});

// dsa_indexer_scores on pre-quantized operands (no fp16 operand path, no
// internal quantize): codes_q int8 [B, H, M, 128] + scales_q f32
// [B, H, M, 4] and codes_k int8 [B, 1, N, 128] + scales_k f32 [B, 1, N, 4]
// in the dsa_indexer_qat_quant wire form. weights as in dsa_indexer_scores
// (fp16/bf16/fp32; fp32 is cast-free since the kernel reads weights as
// f32). Same causal semantics and padding contract. Output dtype follows
// fp16/bf16 weights, else float16. Scores are bit-identical to
// dsa_indexer_scores on the dequantized codes (int32-exact segment MMA,
// fp32 rescale/accumulation of dyadic products). Tensor-op hardware only.
mx::array dsa_indexer_scores_q(
    mx::array codes_q,
    mx::array scales_q,
    mx::array codes_k,
    mx::array scales_k,
    mx::array weights,
    bool causal = true,
    int unused_causal_prefix_topk = 0,
    bool skip_causal_future_store = false,
    int causal_q_offset = -1,
    mx::StreamOrDevice s = {});

// DeepSeek-V4-Flash main-attention KV QAT round-trip in one dispatch:
// per-64-block FP8-E4M3FN round-trip (scale 2^ceil(log2(amax/448)), amax
// floor 1e-4, clamp +-448, ties-to-even) on the leading dims, the trailing
// n_rot RoPE dims fp8-exempt, then the whole row rounded through fp16 (the
// f16 KV-cache step). x is any shape with trailing dim D where
// (D - n_rot) % block == 0; returns the same shape and dtype. Bit-compatible
// with the split + fp8-core + concat + astype chain. Set f16_round false
// for the compressor emit-path form, which stops at the fp8 result and
// passes the RoPE tail through unchanged. block is 64 (V4) or 32 (V4.1's
// whole-row window KV, with n_rot 0 and f16_round false). Metal-only.
mx::array dsa_kv_qat(
    mx::array x,
    int n_rot,
    bool f16_round = true,
    int block = 64,
    mx::StreamOrDevice s = {});

// KVarN KV-cache group quantizer (BeeLlama variant): per 128-token group
// of one kv-head slice, 16-iteration log-domain Sinkhorn variance
// normalization with best-imbalance selection, then per-row asymmetric
// RTN with the row scale/zero-point absorbed into fp16 axis vectors.
// x is the rotated fp16 stage [..., T, 128] with T % 128 == 0; vside
// selects tile orientation (false: K, rows = dims; true: V, rows =
// tokens). Returns {codes uint32 [..., T/128, 512*bits] (LSB-first row
// bitstream, row r at words [r*4*bits, (r+1)*4*bits)), axes float16
// [..., T/128, 3, 128] (scale_axis, zp_axis, other_axis)}.
// bits in {2, 3, 4, 5, 6, 8}. Oracle: tests/kvarn_ref.py. Metal-only.
std::vector<mx::array> kvarn_quantize(
    mx::array x,
    int bits,
    bool vside,
    int iterations = 16,
    mx::StreamOrDevice s = {});

// Dequantize kvarn_quantize records back to the rotated group
// [..., T/128 * 128, 128]: x = (q * scale_axis[row] + zp_axis[row]) *
// other_axis[col] with row = vside ? token : dim. out_dtype float16 or
// bfloat16. Metal-only.
mx::array kvarn_dequant(
    mx::array codes,
    mx::array axes,
    int bits,
    bool vside,
    mx::Dtype out_dtype = mx::float16,
    mx::StreamOrDevice s = {});

// K-quant gathered matvec (down projection), same wire layout. x [T, R, K]
// (one row per expert slot), indices [T, R]. Optional per-(expert, out_dim)
// f32 bias [E, N] added to each gathered row (mxfp4/nvfp4 only). Returns
// [T, R, N]. Metal-only.
// Optional per-expert LoRA epilogue (lora_a [E, K, r], lora_b [E, r, N];
// lora_ids [T, R] the adapter's expert per row, default `indices`;
// lora_table 1-D slot -> expert remap, entries < 0 skip the row; lora_rows
// f32 [T, R] per-row scale) added on the gathered output, zero extra ops.
// Optional nvfp4 out_scale, float32 (1,), (N,), (E, 1) or (E, N), multiplies
// the float32 sum before the bias; the LoRA delta is not scaled.
mx::array gather_qmv_kq(
    mx::array x,
    mx::array w,
    const std::string& kquant_type,
    mx::array indices,
    const std::optional<mx::array>& bias = std::nullopt,
    const std::optional<mx::array>& lora_a = std::nullopt,
    const std::optional<mx::array>& lora_b = std::nullopt,
    const std::optional<mx::array>& lora_ids = std::nullopt,
    const std::optional<mx::array>& lora_table = std::nullopt,
    const std::optional<mx::array>& lora_rows = std::nullopt,
    const std::optional<mx::array>& out_scale = std::nullopt,
    mx::StreamOrDevice s = {});

// moe_glu_gather_kq with the block's shared expert folded in as k extra
// slots: shexp_gate_w / shexp_up_w are 2-D wire-byte tensors
// [k * N, bytes_per_row(shexp codec)], N the expert stack width; shared
// slot j holds rows [j N, (j + 1) N).
// shexp_kquant_type defaults to kquant_type; a different codec (mixed-codec
// blocks, UD-style upcast shexp) must be q5_k, q6_k or q8_0. act
// "silu_limit" (deepseek-v4 LimitedSwiGLU) needs limit > 0 and clamps the
// routed and the shared slots alike; act "swiglu_oai" (MiniMax-M3) needs
// limit > 0 and alpha > 0 and runs every slot the same way too.
// Returns [T, R + k, N]; the last k slots are the shared expert.
// Optional nvfp4 output scales: gate_scale and up_scale for the expert
// stacks as in moe_glu_gather_kq, and shexp_gate_scale and shexp_up_scale,
// float32 (1,), for an nvfp4 shared expert. Each pair goes together.
mx::array moe_glu_gather_shexp_kq(
    mx::array x,
    mx::array gate_w,
    mx::array up_w,
    mx::array shexp_gate_w,
    mx::array shexp_up_w,
    const std::string& kquant_type,
    mx::array indices,
    const std::string& act = "silu",
    const std::string& shexp_kquant_type = "",
    float limit = 0.0f,
    const std::string& shexp_up_kquant_type = "",
    const std::optional<mx::array>& gate_scale = std::nullopt,
    const std::optional<mx::array>& up_scale = std::nullopt,
    const std::optional<mx::array>& shexp_gate_scale = std::nullopt,
    const std::optional<mx::array>& shexp_up_scale = std::nullopt,
    float alpha = 0.0f,
    const std::string& up_kquant_type = "",
    mx::StreamOrDevice s = {});

// Down projection with the routing mix folded in: x [T, S, K] (the last k
// slots = shared expert), shexp_w [N, bytes_per_row(k * K)], indices
// [T, S - k], scores [T, S] (routed weights then the shared-expert gate),
// or [T, S - k] with the shared slots at weight 1. Shared slot j reads
// columns [j K, (j + 1) K), so K must be whole shexp codec blocks.
// Accumulates all S slots in f32 and returns [T, N] -- replaces gather +
// (y * scores).sum + shared add. Metal-only.
// Optional nvfp4 output scales: out_scale for the expert stack, float32
// (1,), (N,), (E, 1) or (E, N), and shexp_scale, float32 (1,), for an nvfp4
// shared expert. Each multiplies its slots' weights.
mx::array gather_qmv_mix_kq(
    mx::array x,
    mx::array w,
    mx::array shexp_w,
    const std::string& kquant_type,
    mx::array indices,
    mx::array scores,
    const std::string& shexp_kquant_type = "",
    const std::optional<mx::array>& out_scale = std::nullopt,
    const std::optional<mx::array>& shexp_scale = std::nullopt,
    mx::StreamOrDevice s = {});

// No-shared-expert routing mix (gemma-style MoE): x [T, S, K], indices
// [T, S], scores [T, S]; every slot gathers from the expert stack and the
// score-weighted sum accumulates in f32. Returns [T, N]. Metal-only.
// Optional per-expert LoRA epilogue as in gather_qmv_kq, score-mixed into
// the [T, N] output (lora_ids/lora_rows shaped [T, S]).
// Optional nvfp4 out_scale as in gather_qmv_kq; the LoRA delta is not
// scaled. absent: an index with bit 31 set names no expert, and its slot
// adds nothing. Takes no LoRA.
mx::array gather_qmv_mix_ns_kq(
    mx::array x,
    mx::array w,
    const std::string& kquant_type,
    mx::array indices,
    mx::array scores,
    const std::optional<mx::array>& lora_a = std::nullopt,
    const std::optional<mx::array>& lora_b = std::nullopt,
    const std::optional<mx::array>& lora_ids = std::nullopt,
    const std::optional<mx::array>& lora_table = std::nullopt,
    const std::optional<mx::array>& lora_rows = std::nullopt,
    const std::optional<mx::array>& out_scale = std::nullopt,
    bool absent = false,
    mx::StreamOrDevice s = {});

// Router top-k in one dispatch: score E logit columns in f32 ("softmax" or
// "sqrtsoftplus" = sqrt(softplus(x)), deepseek-v4), pick the top_k largest
// (min-index tie-break), optionally renormalize the picked scores
// (norm_topk_prob; for softmax equals softmax over the selected raw logits
// -- the gemma router semantics; required for sqrtsoftplus, which has no
// global normalizer and renorms with the model's 1e-20 guard). Optional
// bias ([E] float, e_score_correction_bias) ranks selection by
// score + bias while emitted scores stay unbiased. With shared_gate
// (qwen3-next), logits are [T, E + 1], column E is the shared-expert gate
// logit and its sigmoid lands in the last scores slot; without, logits are
// [T, E] and scores are [T, top_k]. Optional per_expert_scale ([E] float)
// multiplies each picked score by its expert's scale (gemma); scale is a
// uniform multiplier on emitted routed scores (deepseek-v4
// routed_scaling_factor). Returns {indices [T, top_k] uint32, scores
// float32} -- exactly the inputs moe_glu_gather_shexp_kq /
// gather_qmv_mix*_kq consume. E <= 1024, top_k <= 16. Metal-only.
std::vector<mx::array> moe_router_topk(
    mx::array logits,
    int top_k,
    bool norm_topk_prob,
    bool shared_gate = true,
    const std::optional<mx::array>& per_expert_scale = std::nullopt,
    const std::optional<mx::array>& bias = std::nullopt,
    const std::string& scoring = "softmax",
    float scale = 1.0f,
    mx::StreamOrDevice s = {});

// moe_router_topk on the logits x @ weight.T, computed by the op in float32
// with the skinny_matmul kernels: two dispatches, no logits array. x is
// [T, D] float32/float16/bfloat16 with T <= 16 and D a multiple of 4,
// weight is float32 [E + shared_gate, D] with the shared-gate row last.
// The logits differ from an mlx matmul's at rounding level. Metal-only.
std::vector<mx::array> moe_router_matmul_topk(
    mx::array x,
    mx::array weight,
    int top_k,
    bool norm_topk_prob,
    bool shared_gate = true,
    const std::optional<mx::array>& per_expert_scale = std::nullopt,
    const std::optional<mx::array>& bias = std::nullopt,
    const std::string& scoring = "softmax",
    float scale = 1.0f,
    mx::StreamOrDevice s = {});

// Fused residual + RMSNorm glue (one dispatch each; see kq_norm_fused.h).
// rms_norm(x, w) = w * x * rsqrt(mean(x^2) + eps) over the last axis, all
// math in f32, matching mx::fast::rms_norm. float16/bfloat16 only; weights
// (and the optional scale) must match the activation dtype. Metal-only.

// out = (residual + rms_norm(h, weight)) * scale; scale is an optional
// size-1 array (gemma-4's layer_scalar), 1.0 when absent.
mx::array add_rmsnorm(
    mx::array h,
    mx::array residual,
    mx::array weight,
    float eps,
    const std::optional<mx::array>& scale = std::nullopt,
    mx::StreamOrDevice s = {});

// {rms_norm(x, w0), rms_norm(x, w1), rms_norm(x, w2)} sharing one
// mean-square reduction of x.
std::vector<mx::array> rmsnorm_multi3(
    mx::array x,
    mx::array w0,
    mx::array w1,
    mx::array w2,
    float eps,
    mx::StreamOrDevice s = {});

// out = rms_norm(a, wa) + rms_norm(b, wb).
mx::array rmsnorm2_add(
    mx::array a,
    mx::array wa,
    mx::array b,
    mx::array wb,
    float eps,
    mx::StreamOrDevice s = {});

// {out, rms_norm(out, next_weight)} with out = (residual + rms_norm(h,
// weight)) * scale (or out = (residual + h) * scale when weight is absent),
// which is a residual add and the norm that reads it next in one dispatch.
// Unlike the ops above, every step rounds to the activation dtype where the
// unfused mx::fast::rms_norm / add / multiply composition rounds, so both
// outputs are bit-identical to it. next_eps defaults to eps. CPU streams,
// rows wider than 16384 and GPUs whose pipeline cannot hold the threadgroup
// build that composition instead.
std::vector<mx::array> add_rmsnorm_norm(
    mx::array h,
    mx::array residual,
    const std::optional<mx::array>& weight,
    mx::array next_weight,
    float eps,
    const std::optional<mx::array>& scale = std::nullopt,
    std::optional<float> next_eps = std::nullopt,
    mx::StreamOrDevice s = {});

// Fused deepseek4 hyper-connection glue for the single-token decode route
// (hc_mult 4 only; see kq_hc_glue.h). x is [..., 4, D] with D % 8 == 0 and
// D <= 8192; fn is float32 [24, 4 * D]. Returns {mixes_raw f32 [..., 24],
// sumsq f32 [..., 1]}.
std::vector<mx::array>
hc_front_reduce(mx::array x, mx::array fn, mx::StreamOrDevice s = {});

// The previous cycle's expand fused ahead of the same front reduction.
// x_sub is [..., D], resid [..., 4, D], post f32 [..., 4], comb f32
// [..., 4, 4]. Returns {h [..., 4, D], mixes_raw f32 [..., 24],
// sumsq f32 [..., 1]}; h is bit-identical to hc_expand of the same carry.
std::vector<mx::array> hc_front_expand_reduce(
    mx::array x_sub,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::array fn,
    mx::StreamOrDevice s = {});

// Sinkhorn mix normalization + collapse to one stream with the sublayer
// RMSNorm (weight w, eps norm_eps) folded into the single output rounding.
// The deferred front rms factor enters through sumsq. scale is f32 [3],
// base f32 [24]. Returns {collapsed [..., D], post f32 [..., 4],
// comb f32 [..., 4, 4]}.
std::vector<mx::array> hc_sinkhorn_collapse(
    mx::array x,
    mx::array mixes_raw,
    mx::array sumsq,
    mx::array scale,
    mx::array base,
    mx::array w,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s = {});

// hc_front_expand_reduce and hc_sinkhorn_collapse as one dispatch: every
// threadgroup of a row publishes its mix dot and increments a per-row
// device arrival counter, and the last one to arrive runs the collapse
// instead of the host launching a second kernel. Nothing waits, so any
// row count works. Returns {h [..., 4, D], collapsed [..., D], post f32
// [..., 4], comb f32 [..., 4, 4]}, bit-identical to the split pair.
std::vector<mx::array> hc_front_expand_collapse(
    mx::array x_sub,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::array fn,
    mx::array scale,
    mx::array base,
    mx::array w,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s = {});

// Lagged sinkhorn+collapse (DeepSeek-V4.1): writes this sublayer's pre
// and collapses x using pre_in from the previous sublayer. Returns
// {collapsed [..., D], pre f32 [..., 4], post f32 [..., 4],
// comb f32 [..., 4, 4]}.
std::vector<mx::array> hc_sinkhorn_collapse_lag(
    mx::array x,
    mx::array mixes_raw,
    mx::array sumsq,
    mx::array scale,
    mx::array base,
    mx::array w,
    mx::array pre_in,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s = {});

// hc_front_expand_reduce and hc_sinkhorn_collapse_lag as one dispatch.
// Returns {h [..., 4, D], collapsed [..., D], pre f32 [..., 4],
// post f32 [..., 4], comb f32 [..., 4, 4]}, numerically equivalent to the
// split pair (floating-point reduction order differs).
std::vector<mx::array> hc_front_expand_collapse_lag(
    mx::array x_sub,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::array fn,
    mx::array scale,
    mx::array base,
    mx::array w,
    mx::array pre_in,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s = {});

// Expand the sublayer output x [..., D] back over resid [..., 4, D] with
// the pre/comb coefficients. Returns [..., 4, D].
mx::array hc_expand(
    mx::array x,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::StreamOrDevice s = {});

// Grouped rms norm for the qwen4exp low-rank hyper-connection: one
// statistic per stream of h [..., 4, D], gamma [4 * D] float16/bfloat16
// gain, output in the h dtype (float32 residual, or the gamma dtype at
// half). D % 64 == 0.
mx::array hc_lowrank_norm(
    mx::array h,
    mx::array gamma,
    float eps,
    mx::StreamOrDevice s = {});

// Fused low-rank hyper-connection front: the q8_0 down qmv over xn (the
// hc_lowrank_norm output) with silu(x / 4), plus the float32 inject dots
// 2 * sigmoid(x / 4). lowrank (w_down rows) % 32 == 0, at most 512.
// Returns {lo [..., LR] lo_dtype, inj f32 [..., 4]}.
std::vector<mx::array> hc_lowrank_front(
    mx::array xn,
    mx::array w_down,
    mx::array w_inject,
    mx::Dtype lo_dtype,
    mx::StreamOrDevice s = {});

// Epilogue: the q8_0 up qmv of lo, sigmoid gate against xn and the mean
// over the 4 streams. Returns mixed [..., D] in the xn dtype.
mx::array hc_lowrank_epilogue(
    mx::array lo,
    mx::array w_up,
    mx::array xn,
    mx::StreamOrDevice s = {});

// The whole low-rank hyper-connection mixer as one op: hc_lowrank_norm,
// hc_lowrank_front and hc_lowrank_epilogue on h [..., 4, D], with a row's
// bits those of the three ops at every row count. The operands are bound
// as they are (a row-major operand adds no node and no copy). Returns
// {mixed [..., D] in the h dtype, inj f32 [..., 4]}. On float32 streams
// mixed_dtype may name the gamma dtype: the epilogue then writes the mixed
// row in it, the bits of a cast of the float32 row, with no dispatch added.
std::vector<mx::array> hc_lowrank_mix(
    mx::array h,
    mx::array gamma,
    mx::array w_down,
    mx::array w_inject,
    mx::array w_up,
    float eps,
    const std::string& down_type = "",
    const std::string& inject_type = "",
    const std::string& up_type = "",
    const std::optional<mx::Dtype>& mixed_dtype = std::nullopt,
    const std::optional<mx::array>& combine_out = std::nullopt,
    const std::optional<mx::array>& combine_inj = std::nullopt,
    mx::StreamOrDevice s = {});

// The weight codecs hc_lowrank_mix reads: kquant types and f32, f16, bf16.
std::vector<std::string> hc_lowrank_mix_codecs();

// y = x @ w.T for token widths 1..16 against a small-N, large-K weight in
// nn.Linear layout ([N, K]). x is [..., M, K] with 1 <= M <= 16 and
// K % 4 == 0; x float16/bfloat16/float32, w matching x or float32, or
// float16/bfloat16 with float32 x; output float32 when either operand is,
// else x dtype. f32 accumulate. Fills the
// GEMV-to-GEMM cliff MLX's steel path hits at M >= 2 on these shapes
// (router gates, indexer weight projections, hyper-connection mixes at
// speculative verify widths).
mx::array skinny_matmul(mx::array x, mx::array w, mx::StreamOrDevice s = {});

// GPU-side routed-expert slot remap + residency shed for streamed MoE decode
// (the gpu-dispatch autonomous-token front end; see kq_route_shed.h).
// slot_table maps expert id -> arena slot, negative = non-resident. Every
// non-resident routed expert is shed (a lazy graph cannot demand-read disk);
// kept gate weights are renormalized mass-preserving (score * S_all/S_kept).
// Shed entries keep a valid slot (the row's first kept slot, else 0) with a
// zero mix weight so downstream gather kernels stay exact. Misses come back
// packed to the front of miss_ids/miss_scores in descending score order
// (prestage priority), -1 / 0 padded; the host consumes them between tokens.
// Over-budget accounting vs a keep-mass P is host-side arithmetic on
// miss_scores. Returns {slots u32 [T,R], mix f32 [T,R], miss_ids i32 [T,R],
// miss_scores f32 [T,R]}.
std::vector<mx::array> route_shed(
    mx::array indices,
    mx::array scores,
    mx::array slot_table,
    mx::StreamOrDevice s = {});

// Append x [B, H, n, D] into rows [offset, offset + n) of axis 2 of the KV
// cache buffer buf [B, H, cap, D], without copying buf. The output has
// buf's shape and dtype and shares buf's data, so every array sharing that
// buffer sees the new rows; a view of rows below offset reads its old rows.
// The caller must make sure no other holder reads or writes rows
// [offset, offset + n). A buf that is not row-contiguous is copied first.
// x must match buf in dtype and in axes 0, 1 and 3; 1-, 2- and 4-byte
// dtypes. Inference-only.
mx::array kv_append(
    mx::array buf,
    mx::array x,
    int64_t offset,
    mx::StreamOrDevice s = {},
    // With params (an int32 parameter block, see fuse_graph), the offset is
    // read from params[offset_slot] when the kernel is encoded; a record
    // must give that slot a range that keeps the rows inside buf.
    const std::optional<mx::array>& params = std::nullopt,
    int offset_slot = 0);

// Batched KV append: writes each row b of x [B, H, n, D] into
// bufs[b] [1, H, cap_b, D] at offsets[b] without copying bufs.
std::vector<mx::array> kv_append_batch(
    std::vector<mx::array> bufs,
    mx::array x,
    std::vector<int64_t> offsets,
    mx::StreamOrDevice s = {});

// Batched dense segmented attention over B independent (kb, kt, vb, vt)
// caches for q [B, H, L, D], with causal or non-causal masking.
mx::array qsa_batch_dense_attend(
    mx::array q,
    std::vector<mx::array> kbs,
    std::vector<mx::array> kts,
    std::vector<mx::array> vbs,
    std::vector<mx::array> vts,
    std::vector<int> bls,
    std::vector<int> lens,
    float scale,
    bool causal = false,
    mx::StreamOrDevice s = {});

// Batched sparse segmented attention over B independent (kb, kt, vb, vt)
// caches using per-(batch, query) selected page lists [B, L, n_pages].
mx::array qsa_batch_sparse_attend(
    mx::array q,
    std::vector<mx::array> kbs,
    std::vector<mx::array> kts,
    std::vector<mx::array> vbs,
    std::vector<mx::array> vts,
    std::vector<int> bls,
    std::vector<int> lens,
    mx::array pages,
    float scale,
    int page_rows = 4,
    bool tail_page = true,
    bool causal = false,
    mx::StreamOrDevice s = {});

// Batched sparse indexer scoring and top-k selection over B independent
// segmented (base, tail) pooled block caches, returning int32 [B, L, topk].
mx::array qsa_batch_sparse_select(
    mx::array queries,
    std::vector<mx::array> bbs,
    std::vector<mx::array> bts,
    mx::array weights,
    std::vector<int> q_offsets,
    int ratio,
    int topk,
    mx::StreamOrDevice s = {});

// Rows ids of a table stored in a file as rows of row_bytes bytes from byte
// offset: uint8 [*ids.shape, row_bytes], read with parallel preads on a CPU
// stream (the default CPU stream when s is unset). The read is a graph
// node, so it starts when ids is ready and never holds the caller. Nothing
// of the table is mapped or wired. A row past rows, or one the read fails
// on, comes back as zeros and adds to file_rows_failures().
mx::array file_rows(
    mx::array ids,
    const std::string& path,
    int64_t offset,
    int64_t row_bytes,
    int64_t rows,
    mx::StreamOrDevice s = {});

// Rows file_rows returned as zeros since the process started.
uint64_t file_rows_failures();
// The row cache of file_rows (KQ_FILE_ROWS_CACHE=N keeps the last row read
// in each of N slots a table, by row id; off when unset or 0): rows served
// from it, rows read from the file while it was on, and the bytes it holds.
struct FileRowsCacheStats {
  uint64_t hits{0};
  uint64_t misses{0};
  uint64_t bytes{0};
};
FileRowsCacheStats file_rows_cache_stats();

// An id for the MLX allocation that holds a's data, or nullopt while a has
// none (not yet evaluated, or empty). Two arrays alive at the same time
// get the same id exactly when they hold the same allocation: a view and
// the array it views, or kv_append's output and the buffer it wrote into. Reads
// a's bookkeeping only, so it never evaluates a or waits on work in flight.
// Call it on the thread that evaluates a.
std::optional<uintptr_t> buffer_id(const mx::array& a);

// ----------------------------- primitives -----------------------------

// Dequantize a single uint8 K-quant wire-byte tensor. Inference-only:
// jvp/vjp/vmap inherit the base-class throwing defaults.
class KQuantDequantize : public mx::Primitive {
 public:
  explicit KQuantDequantize(
      mx::Stream stream,
      std::string kquant_type,
      int group_size,
      int bits)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        group_size_(group_size),
        bits_(bits) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantDequantize";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  int group_size_;
  int bits_;
};

// Lays out the last two dims of a weight operand as dense rows, at eval.
// An op builder cannot do this from strides: an array without memory
// reports a dense layout whatever view it becomes. An input whose last two
// dims are dense rows passes through with its buffer, strides and offset.
// Any other input is copied row-major. With `whole`, an input passes
// through only when all of its dims are row-major. The vjp passes the
// cotangent through, as the values pass.
class KQuantMatrixDense : public mx::Primitive {
 public:
  explicit KQuantMatrixDense(mx::Stream stream, bool whole = false)
      : mx::Primitive(stream), whole_(whole) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }

  const char* name() const override {
    return "KQuantMatrixDense";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return whole_ == static_cast<const KQuantMatrixDense&>(other).whole_;
  }

 private:
  // True when the input passes through as it is.
  bool passes(const mx::array& in) const;

  bool whole_;
};

// Quantized matmul. vjp implements only the gradient wrt x (re-dispatch with
// the transpose flipped) so LoRA can train on a frozen kquant base; jvp/vmap
// and the gradient wrt the quantized weights/scales inherit the base-class
// throwing defaults. Split-k perf paths (qmm_splitk / qvm_split_k) are gated
// off - they depend on the unexported strided_reduce_general_dispatch; plain
// qmm/qvm produce identical results with less parallelism.
class KQuantMatmul : public mx::Primitive {
 public:
  explicit KQuantMatmul(
      mx::Stream stream,
      std::string kquant_type,
      int group_size,
      int bits,
      bool transpose,
      int lora_flags = 0,
      int out_scale_mode = 0)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        group_size_(group_size),
        bits_(bits),
        transpose_(transpose),
        lora_flags_(lora_flags),
        out_scale_mode_(out_scale_mode) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMatmul";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  // Gradient wrt x only (arg 0): re-dispatch the matmul with the transpose
  // flipped. The quantized weights/scales are frozen - arg 1/2 throw.
  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;

 private:
  std::string kquant_type_;
  int group_size_;
  int bits_;
  bool transpose_;
  int lora_flags_; // kq_lora_prep flags; 0 = no LoRA epilogue
  // kq_out_scale.h mode: 0 none, 1 one value, 2 one per column. The scale
  // is the last input.
  int out_scale_mode_;

  // The base route dispatch (Metal); eval_gpu runs it, then the epilogue.
  void eval_gpu_base(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs);
};

// The output of a matmul that runs as dequantize then the stock matmul,
// with the vjp of KQuantMatmul. inputs = {y, x, w, scales[, out_scale]},
// where y is the product under stop_gradient; the output shares y's buffer.
// The gradient wrt x runs the quantized matmul the other way, so no backward
// pass keeps the dense copy, and the gradient wrt w, scales or out_scale
// throws, as on the kernel.
// jvp and vmap throw the base-class text with the name KQuantMatmul.
class KQuantDequantRoute : public mx::Primitive {
 public:
  explicit KQuantDequantRoute(mx::Stream stream, std::string kquant_type)
      : mx::Primitive(stream), kquant_type_(std::move(kquant_type)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }

  const char* name() const override {
    return "KQuantDequantRoute";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return kquant_type_ ==
        static_cast<const KQuantDequantRoute&>(other).kquant_type_;
  }

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  // jvp and vmap refuse by the name KQuantMatmul, as the kernel path does,
  // so the error text does not depend on which path a call takes.
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

 private:
  std::string kquant_type_;
};

// Bias-fused decode-only (M=1) qmv/qmv_fast dispatch -- see
// quantized_matmul_qmv_bias() above for the shape contract eval_gpu enforces.
// Inference-only, like the SDPA primitive below: no vjp override, so a grad
// request throws via the base-class default (KQuantLinear always freezes
// weight/scales/bias, so this is never exercised in practice).
class KQuantQmvBias : public mx::Primitive {
 public:
  explicit KQuantQmvBias(
      mx::Stream stream,
      std::string kquant_type,
      int group_size,
      int bits,
      int lora_flags = 0)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        group_size_(group_size),
        bits_(bits),
        lora_flags_(lora_flags) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantQmvBias";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  int group_size_;
  int bits_;
  int lora_flags_;
};

// Vector SDPA for large head dims. Inference-only: jvp/vjp/vmap inherit the
// base-class throwing defaults. eval_cpu throws (Metal-only kernel).
class KQuantSDPA : public mx::Primitive {
 public:
  explicit KQuantSDPA(mx::Stream stream, float scale, bool causal)
      : mx::Primitive(stream), scale_(scale), causal_(causal) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPA";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  bool causal_;
};

// Decode-time GQA attention (see sdpa_decode_gqa). Optional inputs follow
// q, k, v in a fixed order (sinks, then starts); presence flags are carried
// here, not inferred from the input count. Inference-only.
class KQuantSDPAGQA : public mx::Primitive {
 public:
  explicit KQuantSDPAGQA(
      mx::Stream stream,
      float scale,
      int splits,
      int tile_c,
      bool has_sinks,
      bool has_starts,
      bool has_kv_q8 = false,
      bool return_lse = false,
      bool paged = false,
      bool has_kvarn = false,
      int kvarn_k_bits = 0,
      int kvarn_v_bits = 0,
      int kvarn_n = 0,
      int kvarn_n_attend = 0,
      bool kvarn_full_vis = false,
      bool has_ends = false,
      int kvarn_tail_rows = 0)
      : mx::Primitive(stream),
        scale_(scale),
        splits_(splits),
        tile_c_(tile_c),
        has_sinks_(has_sinks),
        has_starts_(has_starts),
        paged_(paged),
        has_kv_q8_(has_kv_q8),
        return_lse_(return_lse),
        has_kvarn_(has_kvarn),
        kvarn_k_bits_(kvarn_k_bits),
        kvarn_v_bits_(kvarn_v_bits),
        kvarn_n_(kvarn_n),
        kvarn_n_attend_(kvarn_n_attend),
        kvarn_full_vis_(kvarn_full_vis),
        has_ends_(has_ends),
        kvarn_tail_rows_(kvarn_tail_rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAGQA";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int splits_;
  int tile_c_;
  bool has_sinks_;
  bool has_starts_;
  bool paged_ = false;
  bool has_kv_q8_;
  bool return_lse_;
  bool has_kvarn_ = false;
  int kvarn_k_bits_ = 0;
  int kvarn_v_bits_ = 0;
  int kvarn_n_ = 0;
  int kvarn_n_attend_ = 0;
  bool kvarn_full_vis_ = false;
  bool has_ends_ = false;
  int kvarn_tail_rows_ = 0;
};

// Simdgroup-matrix FA verify attention (see sdpa_fa_verify). Inference-only.
class KQuantSDPAFAVerify : public mx::Primitive {
 public:
  explicit KQuantSDPAFAVerify(
      mx::Stream stream,
      float scale,
      int q_len,
      int splits,
      bool return_lse = false,
      bool has_kvarn = false,
      int kvarn_k_bits = 0,
      int kvarn_v_bits = 0,
      int kvarn_n = 0,
      int kvarn_n_attend = 0,
      bool kvarn_full_vis = false,
      bool has_starts = false,
      bool has_ends = false,
      int window = 0)
      : mx::Primitive(stream),
        scale_(scale),
        q_len_(q_len),
        splits_(splits),
        return_lse_(return_lse),
        has_kvarn_(has_kvarn),
        kvarn_k_bits_(kvarn_k_bits),
        kvarn_v_bits_(kvarn_v_bits),
        kvarn_n_(kvarn_n),
        kvarn_n_attend_(kvarn_n_attend),
        kvarn_full_vis_(kvarn_full_vis),
        has_starts_(has_starts),
        has_ends_(has_ends),
        window_(window) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAFAVerify";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int q_len_;
  int splits_;
  bool return_lse_;
  bool has_kvarn_ = false;
  int kvarn_k_bits_ = 0;
  int kvarn_v_bits_ = 0;
  int kvarn_n_ = 0;
  int kvarn_n_attend_ = 0;
  bool kvarn_full_vis_ = false;
  // Plain K/V only: inputs [q, k, v, starts?, ends?].
  bool has_starts_ = false;
  bool has_ends_ = false;
  int window_ = 0;
};

// Chunked KDA prefill: the per-key-channel gated delta rule
//   S_t = S_{t-1} diag(g_t) + beta_t (v_t - S_{t-1} diag(g_t) k_t) k_t^T,
//   o_t = S_t q_t
// over q, k, v [B, T, H, 128] (float16/bfloat16/float32), log_g [B, T, H,
// 128] (the per-channel log decay, any float dtype), beta [B, T, H] and the
// incoming state [B, H, 128, 128] (fp32). Returns (o [B, T, H, 128] in the
// q dtype, state_out [B, H, 128, 128] fp32). Tensor-op GPUs run one
// threadgroup per (batch, head) over 32-token chunks with the state resident
// in fragment registers and bf16 product operands (kq_kda_chunk_nax.h:
// about 4e-3 relative of the token-by-token recurrence, flat in T; log_g
// above about -5.5 per token); the CPU path is the sequential recurrence
// in fp32. Other GPUs raise: check nax_available() and keep the sequential
// kernel there. T is padded to whole chunks internally.
std::vector<mx::array> kda_chunk(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array log_g,
    mx::array beta,
    mx::array state,
    mx::StreamOrDevice s = {});

// kda_chunk with the decay formed inside the kernel from the gate
// pre-activation: log_g = lb * sigmoid(a_scale[h] * (a + dt_bias[h, d]))
// with a [B, T, H, 128] in the q dtype, a_scale [H] and dt_bias [H * 128]
// (any float dtype, used in fp32). Same outputs and numerics as kda_chunk
// on that log gate, without the fp32 gate tensor.
std::vector<mx::array> kda_chunk_gated(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array a,
    mx::array a_scale,
    mx::array dt_bias,
    mx::array beta,
    mx::array state,
    float lb,
    mx::StreamOrDevice s = {});

// x [B, T, ...] with axis 1 zero-padded to whole 32-token chunks, as
// kda_chunk and kda_chunk_gated pad their inputs; x itself when T is a
// whole number of chunks. Right past INT32_MAX elements, where mx::pad is
// not (docs/upstream-defects.md).
mx::array kda_pad_chunks(const mx::array& x, mx::StreamOrDevice s = {});

// Chunked KDA prefill primitive (see kda_chunk, kda_chunk_gated).
// Inference-only. t_real is the unpadded length; lb applies when gated.
class KQuantKdaChunk : public mx::Primitive {
 public:
  KQuantKdaChunk(mx::Stream stream, int t_real, bool gated, float lb)
      : mx::Primitive(stream), t_real_(t_real), gated_(gated), lb_(lb) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantKdaChunk";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int t_real_;
  bool gated_;
  float lb_;
};

// Chunked GDN (scalar per-head gated delta rule) prefill:
//   S_t = g_t S_{t-1} + beta_t (v_t - g_t S_{t-1} k_t) k_t^T,  o_t = S_t q_t
// over q, k [B, T, Hk, 128] and v [B, T, Hv, 128] (Hv a multiple of Hk),
// log_g [B, T, Hv] (log decay), beta [B, T, Hv] and state [B, Hv, 128, 128]
// fp32. tiled == true pairs value head hv with key head hv % Hk (GGUF layout);
// tiled == false uses hv / (Hv / Hk). Tensor-op GPUs run a three-stage
// chunk-parallel pipeline (128-thread prep and output per 32-token chunk,
// eight 32-thread state threadgroups per batch-head) without host padding;
// CPU runs the sequential fp32 recurrence.
std::vector<mx::array> gdn_chunk(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array log_g,
    mx::array beta,
    mx::array state,
    bool tiled = true,
    std::optional<mx::array> z = std::nullopt,
    std::optional<mx::array> norm_weight = std::nullopt,
    float norm_eps = 1e-6f,
    mx::StreamOrDevice s = {});

// gdn_chunk with log_g = -exp(a_log[hv]) * softplus(a + dt_bias[hv]) and
// beta = sigmoid(b) formed inside the kernel from joined ba [B, T, 2 * Hv]
// (b columns then a columns, in the q dtype). With z and norm_weight, Stage 3
// also fuses rms_norm(y, norm_weight) * sigmoid(z) into the output store.
std::vector<mx::array> gdn_chunk_gates(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array ba,
    mx::array a_log,
    mx::array dt_bias,
    mx::array state,
    bool tiled = true,
    std::optional<mx::array> z = std::nullopt,
    std::optional<mx::array> norm_weight = std::nullopt,
    float norm_eps = 1e-6f,
    mx::StreamOrDevice s = {});

// Chunkwise WY 3-Householder Gated DeltaProduct (GDP) prefill for
// DK = 128, DV = 64, R = 3 (fuses causal conv1d + SiLU, L2 norm, gates,
// recurrence, output gate, and per-head RMSNorm). Returns
// (y [B, T, H, 64], conv_out [B, 3, c_all], state_out [B, H, 64, 128]).
std::vector<mx::array> gdp_chunk_nax(
    mx::array xq,
    mx::array xk,
    mx::array xv,
    mx::array conv_in,
    mx::array conv_w,
    mx::array alpha,
    mx::array dt_bias,
    mx::array ssm_a,
    mx::array b_logit,
    mx::array gate,
    mx::array state_in,
    mx::array ssm_norm,
    float decay_min = -4.0f,
    float q_scale = 0.08838834764831843f,
    float l2_eps = 1e-6f,
    float norm_eps = 1e-6f,
    mx::StreamOrDevice s = {});

class KQuantGdpChunk : public mx::Primitive {
 public:
  KQuantGdpChunk(
      mx::Stream stream,
      float decay_min,
      float q_scale,
      float l2_eps,
      float norm_eps)
      : mx::Primitive(stream),
        decay_min_(decay_min),
        q_scale_(q_scale),
        l2_eps_(l2_eps),
        norm_eps_(norm_eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGdpChunk";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float decay_min_;
  float q_scale_;
  float l2_eps_;
  float norm_eps_;
};

// Chunked GDN prefill primitive (see gdn_chunk, gdn_chunk_gates).
class KQuantGdnChunk : public mx::Primitive {
 public:
  KQuantGdnChunk(
      mx::Stream stream,
      bool gated,
      bool tiled,
      bool out_gated = false,
      float norm_eps = 1e-6f)
      : mx::Primitive(stream),
        gated_(gated),
        tiled_(tiled),
        out_gated_(out_gated),
        norm_eps_(norm_eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGdnChunk";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  bool gated_;
  bool tiled_;
  bool out_gated_;
  float norm_eps_;
};

// Slotted single-token GDN decode (see kq_gdn_decode_slotted.h).
// Reads conv_in[slots[b]] and writes updated conv window into conv_out_buf
// [slots[b]] (distinct ping-pong buffer, mutated in-place). Reads
// state_pool[slots[b]] and writes updated state into state_out_buf[slots[b]]
// (distinct ping-pong buffer when given, or state_pool in-place when omitted).
// Returns {y, state_out, conv_out}.
std::vector<mx::array> gdn_decode_slotted(
    mx::array conv_in,
    mx::array conv_out_buf,
    mx::array qkv,
    mx::array conv_weight,
    mx::array a,
    mx::array b,
    mx::array a_log,
    mx::array dt_bias,
    mx::array state_pool,
    mx::array z,
    mx::array norm_weight,
    mx::array slots,
    mx::array ba_in,
    mx::array x_in,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    int K_size,
    int sg,
    int ng,
    bool tiled = true,
    bool gate_sigmoid = false,
    bool qkvz_packed = false,
    int ba_fold = 0,
    float norm_eps = 1e-6f,
    std::optional<mx::array> state_out_buf = std::nullopt,
    mx::StreamOrDevice s = {});

class KQuantGdnDecodeSlotted : public mx::Primitive {
 public:
  KQuantGdnDecodeSlotted(
      mx::Stream stream,
      int Hk,
      int Hv,
      int Dk,
      int Dv,
      int K_size,
      int sg,
      int ng,
      bool tiled,
      bool gate_sigmoid,
      bool qkvz_packed,
      int ba_fold,
      float norm_eps)
      : mx::Primitive(stream),
        Hk_(Hk),
        Hv_(Hv),
        Dk_(Dk),
        Dv_(Dv),
        K_size_(K_size),
        sg_(sg),
        ng_(ng),
        tiled_(tiled),
        gate_sigmoid_(gate_sigmoid),
        qkvz_packed_(qkvz_packed),
        ba_fold_(ba_fold),
        norm_eps_(norm_eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantGdnDecodeSlotted";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  int Hk_;
  int Hv_;
  int Dk_;
  int Dv_;
  int K_size_;
  int sg_;
  int ng_;
  bool tiled_;
  bool gate_sigmoid_;
  bool qkvz_packed_;
  int ba_fold_;
  float norm_eps_;
};

// Expert store of a fused MoE block (kq_moe_store.h): a copy of routed
// expert stacks in a layout the tile kernels read faster than GGUF blocks.
// Metal with the tensor-op units only. q5_0, iq4_nl, iq3_xxs and iq4_xs
// store each block field in a plane of its own; iq2_s, q2_0, q2_k, q3_k,
// q4_k, q5_k, q6_k, q8_0, q4_0, q4_1, q5_1, iq3_s, iq2_xxs, iq2_xs, iq1_s,
// iq1_m, stq1_0, pq2_0, ptq1_0 and mxfp4 store whole blocks in one plane.
// The shared expert is in the routed codec, q5_k, q6_k or q8_0. The GGUF blocks
// stay an input of every op: an expert with no slot is read in place, and so is
// the shared expert. When every expert has a slot the stack an op takes may be
// a stub of one expert: it is never read.
//
// True when the store ops have kernels for the codec pair on this device.
bool moe_store_supported(
    const std::string& kquant_type,
    const std::string& shexp_kquant_type = "");

// The planes of the listed experts of w [E, N, row bytes] (K inputs a row,
// N a multiple of 64): experts[i] takes slot i. experts is uint32 [count].
// Returns the codec's planes (uint8, 1-D): 2 or 3 for the four field
// formats, 1 for the others, in all the bytes of the experts' GGUF blocks.
std::vector<mx::array> moe_store_pack(
    mx::array w,
    const std::string& kquant_type,
    int K,
    mx::array experts,
    mx::StreamOrDevice s = {});

// The gated expert product on a store: out[t, s] = silu(gate . x[t]) *
// (up . x[t]) for the routed slots and one shared slot, [T, R + 1, N] in
// the x dtype (float16 or bfloat16). x [T, K], indices [T, R], slots [E]
// uint32 (an expert's slot, or 0x80000000 for none), gate_planes and
// up_planes from moe_store_pack. A weight is rounded to half before its
// products, so the bits differ from moe_glu_gather_shexp_kq's and depend on
// the call's width.
mx::array moe_store_glu(
    mx::array x,
    mx::array gate_w,
    mx::array up_w,
    mx::array shexp_gate_w,
    mx::array shexp_up_w,
    const std::string& kquant_type,
    mx::array indices,
    mx::array slots,
    std::vector<mx::array> gate_planes,
    std::vector<mx::array> up_planes,
    const std::string& shexp_kquant_type = "",
    mx::StreamOrDevice s = {});

// The score-mixed down on a store, as gather_qmv_mix_kq's tiled form: the
// same bits as that kernel at the same width. x [T, S, K], scores [T, S].
mx::array moe_store_down(
    mx::array x,
    mx::array w,
    mx::array shexp_w,
    const std::string& kquant_type,
    mx::array indices,
    mx::array scores,
    mx::array slots,
    std::vector<mx::array> planes,
    const std::string& shexp_kquant_type = "",
    mx::StreamOrDevice s = {});

// The keys (kernel name plus its constants' suffix) of the compute
// pipelines built through the kq kernel cache in this process, in build
// order. For tests and diagnostics.
std::vector<std::string> kernel_keys();

// Builds the compute pipelines the store ops of one block reach
// (moe_store_glu, moe_store_down, moe_store_seg at both tile heights, with
// and without a row map) for each x dtype, so the first call of each does
// not wait on a pipeline build. Evaluates nothing and may run on a thread
// beside other work. Returns the pipelines fetched; a kernel the library
// does not carry is skipped.
int moe_store_warm(
    const std::string& glu_type,
    const std::string& glu_shexp_type,
    const std::string& down_type,
    const std::string& down_shexp_type,
    const std::vector<mx::Dtype>& dtypes,
    int K_glu,
    int K_down);

// True when moe_store_seg has a kernel for the codec at K inputs a row on
// this device: a store codec with a wide loader (q5_0, iq4_nl, iq3_xxs,
// iq4_xs on field planes; iq2_s, q2_0, iq3_s, iq2_xxs, iq2_xs, iq1_s, iq1_m,
// stq1_0, pq2_0, ptq1_0 on the generic format), K a multiple of 64.
bool moe_store_seg_supported(const std::string& kquant_type, int K);

// The wide-row product on a store: gather_qmm_seg with the weights read
// from store planes, y[i] = W[slot of row i] . x[row i] for rows sorted by
// slot, [rows, N] in the x dtype (float16 or bfloat16). x [rows, K], or
// with x_rows ([rows] integers) the unsorted rows, row i being
// x[x_rows[i]]. planes from moe_store_pack; N the outputs of a weight row
// (a multiple of 64). map and counts are expert_tile_map's of the sorted
// slot ids, tile_rows 64 or 128 as the map was built. Same bits as
// gather_qmm_seg's NAX kernel on the experts' GGUF blocks.
mx::array moe_store_seg(
    mx::array x,
    std::vector<mx::array> planes,
    const std::string& kquant_type,
    int N,
    mx::array map,
    mx::array counts,
    int tile_rows = 64,
    std::optional<mx::array> x_rows = std::nullopt,
    mx::StreamOrDevice s = {});

// The gate and up wide-row products of one expert pass in one kernel:
// moe_store_seg on the gate planes and on the up planes, each with the bits
// of its own call ([gate, up]), or with fused silu(gate) * up as MLX's
// SwiGLU rounds it ([h]). Codecs: iq3_xxs, iq4_xs, iq2_s.
std::vector<mx::array> moe_store_seg_pair(
    mx::array x,
    std::vector<mx::array> gate_planes,
    std::vector<mx::array> up_planes,
    const std::string& kquant_type,
    int N,
    mx::array map,
    mx::array counts,
    int tile_rows = 64,
    std::optional<mx::array> x_rows = std::nullopt,
    bool fused = false,
    mx::StreamOrDevice s = {});

// Primitives of the store ops. Inference-only, Metal only. op: 0 pack,
// 1 GLU, 2 down, 3 the wide-row product (N outputs, tile_rows a tile),
// 4 the gate and up products in one pass, 5 their fused SwiGLU.
class KQuantMoeStore : public mx::Primitive {
 public:
  explicit KQuantMoeStore(
      mx::Stream stream,
      int op,
      std::string kquant_type,
      std::string shexp_type,
      int K,
      int N = 0,
      int tile_rows = 0)
      : mx::Primitive(stream),
        op_(op),
        kquant_type_(std::move(kquant_type)),
        shexp_type_(std::move(shexp_type)),
        K_(K),
        N_(N),
        tile_rows_(tile_rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return op_ == 0
        ? "KQuantMoeStorePack"
        : (op_ == 1 ? "KQuantMoeStoreGLU"
                    : (op_ == 2 ? "KQuantMoeStoreDown" : "KQuantMoeStoreSeg"));
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int op_;
  std::string kquant_type_;
  std::string shexp_type_;
  int K_;
  int N_;
  int tile_rows_;
};

// Fused unsort and score mix for sorted-prefill MoE:
//   out[t, :] = sum_s scores[t, s] * y[inv_order[t * k + s], :]
// y [rows, N] (float16/bfloat16, the expert outputs in routing-sorted row
// order, rows = T * k), inv_order [T * k] (uint32/int32, the sorted row of
// each (token, slot) pair), scores [T, k] (any float, used in fp32).
// Returns [T, N] in the y dtype; f32 accumulation, one round at the write;
// any GPU and the CPU.
mx::array gather_mix(
    mx::array y,
    mx::array inv_order,
    mx::array scores,
    mx::StreamOrDevice s = {});

// Fused unsort and mix primitive (see gather_mix). Inference-only.
class KQuantGatherMix : public mx::Primitive {
 public:
  explicit KQuantGatherMix(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantGatherMix";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

// Fused output gate for gated-delta layers: rms_norm(x, w, eps) *
// sigmoid(gate) over the last axis (64, 128 or 256 wide), x and gate
// [..., D] in float16/bfloat16, w [D] in the same dtype. One dispatch, f32
// math, one round at the write; any GPU and the CPU.
mx::array rmsnorm_gate(
    mx::array x,
    mx::array w,
    mx::array gate,
    float eps,
    mx::StreamOrDevice s = {});

// Fused output gate primitive (see rmsnorm_gate). Inference-only.
class KQuantRMSNormGate : public mx::Primitive {
 public:
  KQuantRMSNormGate(mx::Stream stream, float eps)
      : mx::Primitive(stream), eps_(eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantRMSNormGate";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return eps_ == static_cast<const KQuantRMSNormGate&>(other).eps_;
  }

 private:
  float eps_;
};

// Fused per-head RMSNorm and optional interleaved RoPE of attention q and k:
//   y = rms_norm(x, w, eps), then optionally each interleaved pair
//   (y[2i], y[2i + 1]) rotates by cos/sin tables [L, D / 2] or directly from
//   int32 offsets (scalar or [B]) and rope base/scale.
// q [B, L, Hq, D] and k [B, L, Hk, D] (float16/bfloat16, any strides: slices
// of a fused qkv output are read in place), q_w and k_w [D] (any float dtype).
// Returns (q_out [B, Hq, L, D], k_out [B, Hk, L, D]) row-contiguous in the
// input dtype. f32 math, one round at the write. On the GPU head dims 64,
// 96, 128 and 256 run one fused dispatch; other even head dims and CPU
// streams run the same math as stock ops.
std::pair<mx::array, mx::array> qk_norm_rope(
    mx::array q,
    mx::array k,
    mx::array q_w,
    mx::array k_w,
    const std::optional<mx::array>& cos = std::nullopt,
    const std::optional<mx::array>& sin = std::nullopt,
    float eps = 1e-6f,
    const std::optional<mx::array>& offsets = std::nullopt,
    float base = 0.0f,
    float scale = 1.0f,
    bool apply_rope = true,
    bool traditional = true,
    int rotary_dims = 0,
    mx::StreamOrDevice s = {});

// Fused qk norm and RoPE primitive (see qk_norm_rope). Inference-only.
class KQuantQkNormRope : public mx::Primitive {
 public:
  KQuantQkNormRope(
      mx::Stream stream,
      float eps,
      int rope_mode = 0,
      float base = 0.0f,
      float scale = 1.0f,
      int rotary_dims = 0)
      : mx::Primitive(stream),
        eps_(eps),
        rope_mode_(rope_mode),
        base_(base),
        scale_(scale),
        rotary_dims_(rotary_dims) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantQkNormRope";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float eps_;
  int rope_mode_;
  float base_;
  float scale_;
  int rotary_dims_;
};

// GLU product of two quantized matmuls that share x:
//   y = act(x @ Wg^T) * (x @ Wu^T)
// x [..., K] (float16/bfloat16; float32 runs in bfloat16), w_gate and w_up
// 2-D uint8 wire bytes of one codec and one shape [N, K bytes], which may
// be row slices of one wider weight. activation is "silu" or "gelu_tanh".
// Returns [..., N] in the dtype quantized_matmul gives for x. On a NAX GPU,
// for codecs with a GLU kernel (q8_0 on bfloat16 only), K a multiple of the
// codec's K tile (64 for q8_0, 128 for the others) and at least 1024 rows,
// one dispatch walks K for the gate weight and stores the activation of
// that sum in y, then walks K for the up weight and multiplies the stored
// activation into that sum at the final store. The sums, the activation and
// the product run in f32, with one rounding of the activation to the dtype
// of y and one of the product. A float16 store keeps a finite value in the
// finite half range, and a NaN or an infinity passes. Every other case
// builds the product from quantized_matmul and stock ops.
mx::array quantized_matmul_glu(
    mx::array x,
    mx::array w_gate,
    mx::array w_up,
    const std::string& kquant_type,
    const std::string& activation = "silu",
    mx::StreamOrDevice s = {});

// Quantized matmul with an epilogue fused into the store (see
// quantized_matmul_glu). vjp and jvp are those of the unfused ops, wrt x
// only: the quantized weights are frozen, as in KQuantMatmul.
class KQuantMatmulFused : public mx::Primitive {
 public:
  KQuantMatmulFused(mx::Stream stream, std::string kquant_type, int act)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        act_(act) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMatmulFused";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;

 private:
  std::string kquant_type_;
  int act_; // 0 = silu, 1 = gelu (tanh form)
};

// Quantized matmuls of several weights that share x: y_i = x @ W_i^T.
// x [..., K] (float16/bfloat16; float32 runs in bfloat16), weights 2-D
// uint8 wire bytes of one codec, [N_i, K bytes] each, in separate buffers.
// Returns one [..., N_i] array per weight, in the dtype quantized_matmul
// gives for x. On a NAX GPU, at 2 to 8 rows of x where quantized_matmul
// would run its verify_nax route on the widest weight, one dispatch per
// four weights computes the products: each weight is read in place, each
// output is written in its own buffer, and one split-K count covers the
// joint grid. Every other case runs quantized_matmul per weight.
// out_scales, when given, holds one entry per weight: nothing, or that
// weight's quantized_matmul out_scale.
std::vector<mx::array> quantized_matmul_multi(
    mx::array x,
    std::vector<mx::array> weights,
    const std::string& kquant_type,
    const std::optional<std::vector<std::optional<mx::array>>>& out_scales =
        std::nullopt,
    mx::StreamOrDevice s = {});

// Primitive of quantized_matmul_multi: inputs {x, scales, w_0, ...}, then
// {s_0, ...} with output scales, one output per weight. vjp and jvp are
// those of the per-weight matmuls, wrt x only.
class KQuantMatmulMulti : public mx::Primitive {
 public:
  KQuantMatmulMulti(
      mx::Stream stream,
      std::string kquant_type,
      int group_size,
      int bits,
      int out_scale_mode = 0)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        group_size_(group_size),
        bits_(bits),
        out_scale_mode_(out_scale_mode) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMatmulMulti";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;

 private:
  std::string kquant_type_;
  int group_size_;
  int bits_;
  int out_scale_mode_; // one mode for every weight's scale
  int n_weights(size_t n_inputs) const {
    return static_cast<int>(n_inputs - 2) / (out_scale_mode_ != 0 ? 2 : 1);
  }
};

// Quantized matmul with a low-rank term:
//   y = x @ W^T + (strength * (x @ A)) @ B
// x [..., K] (float16/bfloat16; float32 runs in bfloat16), w 2-D uint8 wire
// bytes [N, K bytes], lora_a [K, R] and lora_b [R, N] in any float dtype
// (they run in the dtype of y). strength scales the R columns of x @ A: a
// 0-D array, [1] or [R]. bands holds rows of (col_start, col_end, z_start,
// rank): the columns [col_start, col_end) of y take the ranks [z_start,
// z_start + rank) and that block of lora_b, and a column outside every band
// takes no low-rank term. Bands are in column order and disjoint. Without
// bands (nullopt) every column takes every rank. With a table of no row no
// column takes one, and y is the product alone. Several adapters are one
// call: their A columns and B rows are joined, with one strength per
// column. K, N and R are below 2^25 and x holds fewer than 2^31 rows.
// Returns [..., N] in the dtype quantized_matmul gives for x. On a NAX GPU,
// for q4_k, q5_k, q6_k and q8_0 weights on bfloat16 with K up to 4096 and N
// of at least K, at least 4096 rows and at most 128 ranks per column (from
// 1024 rows and at every rank where N is at least 8192), every band
// starting on a multiple of 64 columns and ending on a multiple of 32
// columns or at N, at most 16 bands and a rank of at most 256 per band
// (without bands, a rank of at most 256), stock ops compute
// z = strength * (x @ A) and one dispatch walks the rank for z and B and
// then K for the weight in the same f32 sums, with y as its only output
// buffer and one rounding at the store. Every other case builds the sum
// from quantized_matmul and stock ops.
mx::array quantized_matmul_lora(
    mx::array x,
    mx::array w,
    const std::string& kquant_type,
    mx::array lora_a,
    mx::array lora_b,
    const std::optional<mx::array>& strength = std::nullopt,
    const std::optional<std::vector<int>>& bands = std::nullopt,
    mx::StreamOrDevice s = {});

// Quantized matmul with a low-rank term in the reduction (see
// quantized_matmul_lora). Inputs are x, w, z and B. vjp, jvp and vmap are
// those of the unfused ops. The vjp is wrt x, z and B: the quantized weight
// is frozen, as in KQuantMatmul. jvp and vmap run for z and B and refuse x
// and the weight by the name of KQuantMatmul, which has neither.
class KQuantMatmulLora : public mx::Primitive {
 public:
  KQuantMatmulLora(
      mx::Stream stream,
      std::string kquant_type,
      std::vector<int> bands)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        bands_(std::move(bands)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMatmulLora";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

 private:
  std::string kquant_type_;
  // Rows of (col_start, col_end, z_start, rank); empty for one band over
  // every column and every rank.
  std::vector<int> bands_;
};

// 3x3 convolution, stride 1, padding 1, channels last:
//   y = conv(x, w) + bias
// x [B, H, W, C] in a float dtype, w [O, 3, 3, C] and bias [O] in any float
// dtype (they run in the dtype of x). Returns [B, H, W, O] in the dtype of
// x. On a NAX GPU, for bfloat16 with C a multiple of 16, from 1024 output
// pixels, one dispatch computes y as an implicit GEMM with f32 sums and
// one rounding. Every other case builds MLX's convolution on the flipped
// kernel (its implicit GEMM, no Winograd transform) and a stock add.
mx::array conv2d_3x3(
    mx::array x,
    mx::array w,
    const std::optional<mx::array>& bias = std::nullopt,
    mx::StreamOrDevice s = {});

// 3x3 convolution as an implicit GEMM (see conv2d_3x3). Inputs are x, w
// and, with a bias, the bias. vjp, jvp and vmap are those of the composed
// convolution.
class KQuantConv3x3 : public mx::Primitive {
 public:
  explicit KQuantConv3x3(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantConv3x3";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;
};

// Quantized matmul with a residual epilogue:
//   y = residual + gate * (x @ W^T)
// x [..., K] (float16/bfloat16; float32 runs in bfloat16), w 2-D uint8 wire
// bytes [N, K bytes], residual of the output shape [..., N], gate optional:
// [N], or x's batch dims, then 1, then N (one gate row per batch, as an
// adaptive norm gives). With no gate y = residual + x @ W^T. The residual
// and the gate run in the output dtype. K and N are below 2^25 and x holds
// fewer than 2^31 rows. Returns [..., N] in the dtype quantized_matmul
// gives for x. On a NAX GPU, for q4_k, q5_k, q6_k and q8_0 weights on
// bfloat16, from 1024 rows, one dispatch walks K into f32 sums and stores
// residual + gate * sum, rounded once. Every other case builds the sum from
// quantized_matmul and stock ops, which round the product and the gated
// product to the output dtype before the add.
mx::array quantized_matmul_residual(
    mx::array x,
    mx::array w,
    const std::string& kquant_type,
    mx::array residual,
    const std::optional<mx::array>& gate = std::nullopt,
    mx::StreamOrDevice s = {});

// Quantized matmul with a residual epilogue (see quantized_matmul_residual).
// Inputs are x, w, the residual and, when gated, the gate. vjp, jvp and
// vmap are those of the unfused ops. The vjp is wrt x, the residual and the
// gate: the quantized weight is frozen, as in KQuantMatmul.
class KQuantMatmulResid : public mx::Primitive {
 public:
  KQuantMatmulResid(mx::Stream stream, std::string kquant_type)
      : mx::Primitive(stream), kquant_type_(std::move(kquant_type)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMatmulResid";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

 private:
  std::string kquant_type_;
};

// Quantized matmul with an RMSNorm epilogue:
//   y = rms_norm(x @ W^T, norm_weight, eps)
// x [..., K] (float16/bfloat16; float32 runs in bfloat16), w 2-D uint8 wire
// bytes [N, K bytes], scales as quantized_matmul takes them, norm_weight
// [N]. For a q8_0 weight, 1 to 8 rows of a float16 or bfloat16 x,
// norm_weight in x's dtype, K a multiple of 256 and N even and at most
// 4096, on a GPU where quantized_matmul takes the split-K mat-vec (one
// row) or the row-class kernel with no K split (4 rows; KQ_QMV_NORM_M, a
// comma list of row counts 2 to 8, names others), one dispatch computes
// the product and the norm with the bits of quantized_matmul then
// mx.fast.rms_norm. KQ_QMV_NORM=0 turns the kernels off. Every other case
// runs those two ops.
mx::array quantized_matmul_rms_norm(
    mx::array x,
    mx::array w,
    mx::array scales,
    const std::string& kquant_type,
    mx::array norm_weight,
    float eps,
    mx::StreamOrDevice s = {});

// Quantized matmul with an RMSNorm epilogue (see quantized_matmul_rms_norm).
// Inputs are x, w, scales and the norm weight. vjp, jvp and vmap are those
// of the unfused ops; the quantized weight is frozen, as in KQuantMatmul.
class KQuantQmvNorm : public mx::Primitive {
 public:
  KQuantQmvNorm(mx::Stream stream, float eps)
      : mx::Primitive(stream), eps_(eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantQmvNorm";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

 private:
  float eps_;
};

// Two q8_0 projections of one x, the first with an RMSNorm epilogue:
//   [rms_norm(x @ W^T, norm_weight, eps), x @ W2^T]
// as an MLA attention's query and key-value low-rank projections have them.
// Where each weight alone takes the split-K mat-vec (kq_q8_0_qmv_splitk at
// one row of x, kq_q8_0_qmv_splitk_rows at 2 to 8), one dispatch computes
// both with the bits of quantized_matmul_rms_norm and quantized_matmul.
// KQ_QMV_NORM_PAIR=0 turns the kernel off; 1 takes it whatever route each
// weight takes alone. KQ_QMV_NORM_PAIR_M, a comma list of row counts 1 to
// 8, names the rows of x it takes (unset: 1). Every other case builds
// those two ops. Shapes and dtypes as in quantized_matmul_rms_norm; w2 is
// [N2, K bytes].
std::vector<mx::array> quantized_matmul_rms_norm_pair(
    mx::array x,
    mx::array w,
    mx::array scales,
    const std::string& kquant_type,
    mx::array norm_weight,
    float eps,
    mx::array w2,
    mx::array scales2,
    mx::StreamOrDevice s = {});

// The primitive of quantized_matmul_rms_norm_pair. Inputs are x, w,
// scales, the norm weight, w2 and scales2; outputs the normed product and
// the second product. vjp, jvp and vmap are those of the unfused ops.
class KQuantQmvNormPair : public mx::Primitive {
 public:
  KQuantQmvNormPair(mx::Stream stream, float eps, bool forced)
      : mx::Primitive(stream), eps_(eps), forced_(forced) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantQmvNormPair";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

 private:
  float eps_;
  bool forced_;
};

// Fused causal short convolution for gated-delta prefill (KDA, GDN):
//   y[t] = silu(sum_j w[:, j] * in[t - K + 1 + j]),  in = [state; x]
// over x [B, T, C] (float16/bfloat16), state [B, K - 1, C] (the carried
// rows, same dtype) and the depthwise taps w [C, K] or [C, K, 1] (the
// nn.Conv1d layout). With scale != 0 each head_dim-channel head of y is
// l2-normalized with the scale folded in (scale * rms_norm(y, eps));
// head_dim must be 64, 128 or 256. Returns (y [B, T, C], state_out
// [B, K - 1, C]: the last K - 1 rows of [state; x]). All math in f32 with
// one round at the write, on every GPU and on the CPU.
std::vector<mx::array> kda_conv(
    mx::array x,
    mx::array state,
    mx::array w,
    int head_dim,
    float scale,
    float eps,
    mx::StreamOrDevice s = {});

// Fused short-conv primitive (see kda_conv). Inference-only.
class KQuantKdaConv : public mx::Primitive {
 public:
  KQuantKdaConv(mx::Stream stream, int head_dim, float scale, float eps)
      : mx::Primitive(stream), head_dim_(head_dim), scale_(scale), eps_(eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantKdaConv";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int head_dim_;
  float scale_;
  float eps_;
};

// Index-gathered matrix-tile attention (see sdpa_fa_indexed). Inference-only.
class KQuantSDPAFAIndexed : public mx::Primitive {
 public:
  explicit KQuantSDPAFAIndexed(mx::Stream stream, float scale, int splits)
      : mx::Primitive(stream), scale_(scale), splits_(splits) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAFAIndexed";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int splits_;
};

// Paged attention with a page list per query (see sdpa_paged_rows).
// Inference-only.
class KQuantSDPAPagedRows : public mx::Primitive {
 public:
  explicit KQuantSDPAPagedRows(
      mx::Stream stream,
      float scale,
      int splits,
      int page_rows,
      int base_len,
      bool has_tails,
      bool tail_page,
      int window,
      int param_slot = -1)
      : mx::Primitive(stream),
        scale_(scale),
        splits_(splits),
        page_rows_(page_rows),
        base_len_(base_len),
        has_tails_(has_tails),
        tail_page_(tail_page),
        window_(window),
        param_slot_(param_slot) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAPagedRows";
  }
  // The input holding the parameter block read on the host, or -1.
  int param_input(int n_inputs) const {
    return param_slot_ >= 0 ? n_inputs - 1 : -1;
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int splits_;
  int page_rows_;
  int base_len_;
  bool has_tails_;
  bool tail_page_;
  int window_; // queries sharing one walk of their pages' union; 0: none
  // base_len comes from this slot of the last input (a parameter block).
  int param_slot_;
};

// Block-sparse FA prefill over QSA-selected 4-row pages (see
// sdpa_prefill_block_sparse). Inference-only.
class KQuantSDPABSPrefill : public mx::Primitive {
 public:
  explicit KQuantSDPABSPrefill(mx::Stream stream, float scale, int offset)
      : mx::Primitive(stream), scale_(scale), offset_(offset) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPABSPrefill";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int offset_;
};

// Sliding-window prefill attention (see sdpa_prefill_window).
// Inference-only.
class KQuantSDPAWindow : public mx::Primitive {
 public:
  explicit KQuantSDPAWindow(
      mx::Stream stream,
      float scale,
      int window,
      bool has_sinks,
      bool has_starts)
      : mx::Primitive(stream),
        scale_(scale),
        window_(window),
        has_sinks_(has_sinks),
        has_starts_(has_starts) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAWindow";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int window_;
  bool has_sinks_;
  bool has_starts_;
};

// Int8 codes and scales of the operands of sdpa_qk8 (see sdpa_qk8_inputs).
// Inference-only.
class KQuantSDPAQK8Inputs : public mx::Primitive {
 public:
  explicit KQuantSDPAQK8Inputs(mx::Stream stream, float scale)
      : mx::Primitive(stream), scale_(scale) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAQK8Inputs";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return scale_ == static_cast<const KQuantSDPAQK8Inputs&>(other).scale_;
  }

 private:
  float scale_;
};

// Attention with int8 Q K^T (see sdpa_qk8). Inference-only.
class KQuantSDPAQK8 : public mx::Primitive {
 public:
  explicit KQuantSDPAQK8(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAQK8";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

// Int8 codes and scales of rows (see int8_quantize_rows). Inference-only.
class KQuantInt8QuantizeRows : public mx::Primitive {
 public:
  explicit KQuantInt8QuantizeRows(
      mx::Stream stream,
      std::optional<int> group_size)
      : mx::Primitive(stream), group_size_(group_size) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantInt8QuantizeRows";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return group_size_ ==
        static_cast<const KQuantInt8QuantizeRows&>(other).group_size_;
  }

 private:
  std::optional<int> group_size_;
};

// int8 x int8 matmul (see int8_matmul). Inference-only.
class KQuantInt8Matmul : public mx::Primitive {
 public:
  explicit KQuantInt8Matmul(
      mx::Stream stream,
      std::optional<int> group_size,
      mx::Dtype out_dtype)
      : mx::Primitive(stream), group_size_(group_size), out_dtype_(out_dtype) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantInt8Matmul";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantInt8Matmul&>(other);
    return group_size_ == o.group_size_ && out_dtype_ == o.out_dtype_;
  }

 private:
  std::optional<int> group_size_;
  mx::Dtype out_dtype_;
};

// Planar INT8 dequantize primitive (see planar_int8_dequantize).
class KQuantPlanarInt8Dequant : public mx::Primitive {
 public:
  explicit KQuantPlanarInt8Dequant(mx::Stream stream, mx::Dtype out_dtype)
      : mx::Primitive(stream), out_dtype_(out_dtype) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantPlanarInt8Dequant";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return out_dtype_ ==
        static_cast<const KQuantPlanarInt8Dequant&>(other).out_dtype_;
  }

 private:
  mx::Dtype out_dtype_;
};

// Planar INT8 dense matmul primitive (see planar_int8_matmul).
class KQuantPlanarInt8Matmul : public mx::Primitive {
 public:
  explicit KQuantPlanarInt8Matmul(
      mx::Stream stream,
      int mode,
      float relu2_limit = -1.0f)
      : mx::Primitive(stream), mode_(mode), relu2_limit_(relu2_limit) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantPlanarInt8Matmul";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantPlanarInt8Matmul&>(other);
    return mode_ == o.mode_ && relu2_limit_ == o.relu2_limit_;
  }

 private:
  int mode_;
  float relu2_limit_;
};

// Planar INT8 MoE GLU gather primitive (see planar_int8_moe_glu_gather).
class KQuantPlanarInt8MoeGlu : public mx::Primitive {
 public:
  explicit KQuantPlanarInt8MoeGlu(
      mx::Stream stream,
      int activation,
      bool has_shexp)
      : mx::Primitive(stream), activation_(activation), has_shexp_(has_shexp) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantPlanarInt8MoeGlu";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantPlanarInt8MoeGlu&>(other);
    return activation_ == o.activation_ && has_shexp_ == o.has_shexp_;
  }

 private:
  int activation_;
  bool has_shexp_;
};

// Planar INT8 MoE down + score mix primitive (see planar_int8_gather_qmv_mix).
class KQuantPlanarInt8GatherMix : public mx::Primitive {
 public:
  explicit KQuantPlanarInt8GatherMix(
      mx::Stream stream,
      bool has_shexp,
      bool has_shexp_pre)
      : mx::Primitive(stream),
        has_shexp_(has_shexp),
        has_shexp_pre_(has_shexp_pre) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantPlanarInt8GatherMix";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantPlanarInt8GatherMix&>(other);
    return has_shexp_ == o.has_shexp_ && has_shexp_pre_ == o.has_shexp_pre_;
  }

 private:
  bool has_shexp_;
  bool has_shexp_pre_;
};

// Planar INT8 segmented MoE prefill primitive (see planar_int8_gather_seg).
class KQuantPlanarInt8GatherSeg : public mx::Primitive {
 public:
  explicit KQuantPlanarInt8GatherSeg(
      mx::Stream stream,
      int tile_rows,
      int mode,
      bool has_x8,
      mx::Dtype out_dtype)
      : mx::Primitive(stream),
        tile_rows_(tile_rows),
        mode_(mode),
        has_x8_(has_x8),
        out_dtype_(out_dtype) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantPlanarInt8GatherSeg";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantPlanarInt8GatherSeg&>(other);
    return tile_rows_ == o.tile_rows_ && mode_ == o.mode_ &&
        has_x8_ == o.has_x8_ && out_dtype_ == o.out_dtype_;
  }

 private:
  int tile_rows_;
  int mode_;
  bool has_x8_;
  mx::Dtype out_dtype_;
};

// Planar INT8 dense fused GLU matmul primitive (see planar_int8_glu_matmul).
class KQuantPlanarInt8GluMatmul : public mx::Primitive {
 public:
  explicit KQuantPlanarInt8GluMatmul(
      mx::Stream stream,
      int activation,
      int mode,
      bool has_x8,
      mx::Dtype out_dtype)
      : mx::Primitive(stream),
        activation_(activation),
        mode_(mode),
        has_x8_(has_x8),
        out_dtype_(out_dtype) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantPlanarInt8GluMatmul";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantPlanarInt8GluMatmul&>(other);
    return activation_ == o.activation_ && mode_ == o.mode_ &&
        has_x8_ == o.has_x8_ && out_dtype_ == o.out_dtype_;
  }

 private:
  int activation_;
  int mode_;
  bool has_x8_;
  mx::Dtype out_dtype_;
};

// Planar INT8 segmented MoE prefill fused GLU primitive (see
// planar_int8_gather_seg_glu).
class KQuantPlanarInt8GatherSegGlu : public mx::Primitive {
 public:
  explicit KQuantPlanarInt8GatherSegGlu(
      mx::Stream stream,
      int tile_rows,
      int activation,
      int mode,
      bool has_x8,
      bool has_x_rows,
      mx::Dtype out_dtype)
      : mx::Primitive(stream),
        tile_rows_(tile_rows),
        activation_(activation),
        mode_(mode),
        has_x8_(has_x8),
        has_x_rows_(has_x_rows),
        out_dtype_(out_dtype) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantPlanarInt8GatherSegGlu";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantPlanarInt8GatherSegGlu&>(other);
    return tile_rows_ == o.tile_rows_ && activation_ == o.activation_ &&
        mode_ == o.mode_ && has_x8_ == o.has_x8_ &&
        has_x_rows_ == o.has_x_rows_ && out_dtype_ == o.out_dtype_;
  }

 private:
  int tile_rows_;
  int activation_;
  int mode_;
  bool has_x8_;
  bool has_x_rows_;
  mx::Dtype out_dtype_;
};

// Single-pass MoE routing pack primitive (see moe_pack_tiles).
// Multi-output: {map, counts, x_rows, inv_order}.
class KQuantMoePackTiles : public mx::Primitive {
 public:
  explicit KQuantMoePackTiles(mx::Stream stream, int n_experts, int tile_rows)
      : mx::Primitive(stream), n_experts_(n_experts), tile_rows_(tile_rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMoePackTiles";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantMoePackTiles&>(other);
    return n_experts_ == o.n_experts_ && tile_rows_ == o.tile_rows_;
  }

 private:
  int n_experts_;
  int tile_rows_;
};

// Fused shared-prefix cascade attention (see sdpa_decode_gqa_cascade).
// Inference-only.
class KQuantSDPACascade : public mx::Primitive {
 public:
  explicit KQuantSDPACascade(
      mx::Stream stream,
      float scale,
      int splits_shared,
      int splits_priv,
      int tile_c,
      bool has_starts,
      bool return_lse,
      bool has_kv_q8 = false)
      : mx::Primitive(stream),
        scale_(scale),
        splits_shared_(splits_shared),
        splits_priv_(splits_priv),
        tile_c_(tile_c),
        has_starts_(has_starts),
        return_lse_(return_lse),
        has_kv_q8_(has_kv_q8) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPACascade";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int splits_shared_;
  int splits_priv_;
  int tile_c_;
  bool has_starts_;
  bool return_lse_;
  bool has_kv_q8_;
};

// Fused MoE GLU gather (see moe_glu_gather). Inference-only.
class KQuantMoEGLU : public mx::Primitive {
 public:
  explicit KQuantMoEGLU(mx::Stream stream, float alpha, float limit)
      : mx::Primitive(stream), alpha_(alpha), limit_(limit) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMoEGLU";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float alpha_;
  float limit_;
};

// Gathered matvec with fused expert bias (see gather_qmv_bias).
// Inference-only.
class KQuantGatherQMVBias : public mx::Primitive {
 public:
  explicit KQuantGatherQMVBias(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGatherQMVBias";
  }
  bool is_equivalent(const mx::Primitive& other) const override;
};

// Gathered matvec with fused expert bias and routing mix (see
// gather_qmv_mix_bias). Inference-only.
class KQuantGatherQMVMixBias : public mx::Primitive {
 public:
  explicit KQuantGatherQMVMixBias(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGatherQMVMixBias";
  }
  bool is_equivalent(const mx::Primitive& other) const override;
};

// DeepSeek-V4-Flash sparse attention (see dsa_sparse_attention).
// Inference-only, Metal-only.
class KQDsaSparseAttention : public mx::Primitive {
 public:
  explicit KQDsaSparseAttention(
      mx::Stream stream,
      float scale,
      int q_offset,
      int compress_ratio,
      int local_window)
      : mx::Primitive(stream),
        scale_(scale),
        q_offset_(q_offset),
        compress_ratio_(compress_ratio),
        local_window_(local_window) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaSparseAttention";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int q_offset_;
  int compress_ratio_;
  int local_window_;
};

// DeepSeek-V4-Flash indexer relevance scores (see dsa_indexer_scores).
// Inference-only, Metal-only.
class KQDsaIndexerScores : public mx::Primitive {
 public:
  explicit KQDsaIndexerScores(
      mx::Stream stream,
      bool causal,
      bool weights_lh,
      int unused_causal_prefix_topk,
      bool skip_causal_future_store,
      int causal_q_offset,
      int causal_ratio = 1)
      : mx::Primitive(stream),
        causal_(causal),
        weights_lh_(weights_lh),
        unused_causal_prefix_topk_(unused_causal_prefix_topk),
        skip_causal_future_store_(skip_causal_future_store),
        causal_q_offset_(causal_q_offset),
        causal_ratio_(causal_ratio) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerScores";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  bool causal_;
  bool weights_lh_;
  int unused_causal_prefix_topk_;
  bool skip_causal_future_store_;
  int causal_q_offset_;
  int causal_ratio_;
};

// DeepSeek-V4-Flash indexer top-k select (see dsa_topk_indices).
// Inference-only, Metal-only.
class KQDsaTopKIndices : public mx::Primitive {
 public:
  explicit KQDsaTopKIndices(
      mx::Stream stream,
      int topk,
      bool bucketed,
      bool causal_valid_prefix)
      : mx::Primitive(stream),
        topk_(topk),
        bucketed_(bucketed),
        causal_valid_prefix_(causal_valid_prefix) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaTopKIndices";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int topk_;
  bool bucketed_;
  bool causal_valid_prefix_;
};

// Streaming slab-wise indexer top-k (see dsa_indexer_topk).
// Inference-only, Metal-only.
class KQDsaIndexerTopK : public mx::Primitive {
 public:
  explicit KQDsaIndexerTopK(
      mx::Stream stream,
      int m_live,
      int topk,
      bool causal,
      bool weights_lh,
      int causal_q_offset,
      int causal_ratio,
      int slab_cols)
      : mx::Primitive(stream),
        m_live_(m_live),
        topk_(topk),
        causal_(causal),
        weights_lh_(weights_lh),
        causal_q_offset_(causal_q_offset),
        causal_ratio_(causal_ratio),
        slab_cols_(slab_cols) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerTopK";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int m_live_;
  int topk_;
  bool causal_;
  bool weights_lh_;
  int causal_q_offset_;
  int causal_ratio_;
  int slab_cols_;
};

// Batched sparse indexer score + top-k over B independent segmented block
// caches (see qsa_batch_sparse_select). Inference-only, Metal-only.
class KQQsaBatchSparseSelect : public mx::Primitive {
 public:
  KQQsaBatchSparseSelect(
      mx::Stream stream,
      std::vector<int> q_offsets,
      int ratio,
      int topk)
      : mx::Primitive(stream),
        q_offsets_(std::move(q_offsets)),
        ratio_(ratio),
        topk_(topk) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQQsaBatchSparseSelect";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int> q_offsets_;
  int ratio_;
  int topk_;
};

// DeepSeek-V4-Flash decode-width indexer scores (see
// dsa_indexer_score_decode). Inference-only, Metal-only.
class KQDsaIndexerScoreDecode : public mx::Primitive {
 public:
  explicit KQDsaIndexerScoreDecode(
      mx::Stream stream,
      int q_offset,
      int ratio,
      bool cand = false,
      bool tail = false,
      int param_slot = -1)
      : mx::Primitive(stream),
        q_offset_(q_offset),
        ratio_(ratio),
        cand_(cand),
        tail_(tail),
        param_slot_(param_slot) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerScoreDecode";
  }
  // The input holding the parameter block read on the host, or -1.
  int param_input(int n_inputs) const {
    return param_slot_ >= 0 ? n_inputs - 1 : -1;
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int q_offset_;
  int ratio_;
  bool cand_;
  bool tail_;
  // q_offset comes from this slot of the last input (a parameter block).
  int param_slot_;
};

// DeepSeek-V4-Flash fused indexer QAT round-trip (see dsa_indexer_qat).
// Inference-only, Metal-only.
class KQDsaIndexerQat : public mx::Primitive {
 public:
  explicit KQDsaIndexerQat(mx::Stream stream, bool hadamard)
      : mx::Primitive(stream), hadamard_(hadamard) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerQat";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  bool hadamard_;
};

// Emit variant of KQDsaIndexerQat producing int8 codes + per-32-block
// scales (see dsa_indexer_qat_quant). Inference-only, Metal-only.
class KQDsaIndexerQatQuant : public mx::Primitive {
 public:
  explicit KQDsaIndexerQatQuant(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerQatQuant";
  }
  bool is_equivalent(const mx::Primitive& other) const override;
};

// Hadamard-free pack of already-rotated on-grid rows into codes+scales
// (see dsa_indexer_qat_pack). Inference-only, Metal-only.
class KQDsaIndexerQatPack : public mx::Primitive {
 public:
  explicit KQDsaIndexerQatPack(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerQatPack";
  }
  bool is_equivalent(const mx::Primitive& other) const override;
};

// Lightning-indexer scores on pre-quantized int8/E2M1 operands via
// tensor-op MMA (see dsa_indexer_scores_q). Inference-only, Metal-only.
class KQDsaIndexerScoresQ : public mx::Primitive {
 public:
  explicit KQDsaIndexerScoresQ(
      mx::Stream stream,
      bool causal,
      bool weights_lh,
      int unused_causal_prefix_topk,
      bool skip_causal_future_store,
      int causal_q_offset)
      : mx::Primitive(stream),
        causal_(causal),
        weights_lh_(weights_lh),
        unused_causal_prefix_topk_(unused_causal_prefix_topk),
        skip_causal_future_store_(skip_causal_future_store),
        causal_q_offset_(causal_q_offset) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerScoresQ";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  bool causal_;
  bool weights_lh_;
  int unused_causal_prefix_topk_;
  bool skip_causal_future_store_;
  int causal_q_offset_;
};

// FP4 rows at rest for the sparse attention pool (see latent_fp4_pack).
// Inference-only, Metal-only.
class KQLatentFp4Pack : public mx::Primitive {
 public:
  explicit KQLatentFp4Pack(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQLatentFp4Pack";
  }
  bool is_equivalent(const mx::Primitive& other) const override;
};

class KQLatentFp4Unpack : public mx::Primitive {
 public:
  explicit KQLatentFp4Unpack(mx::Stream stream, mx::Dtype dtype)
      : mx::Primitive(stream), dtype_(dtype) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQLatentFp4Unpack";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  mx::Dtype dtype_;
};

// DeepSeek-V4-Flash fused main-attention KV QAT round-trip (see
// dsa_kv_qat). Inference-only, Metal-only.
class KQDsaKvQat : public mx::Primitive {
 public:
  explicit KQDsaKvQat(mx::Stream stream, int n_rot, bool f16_round, int block)
      : mx::Primitive(stream),
        n_rot_(n_rot),
        f16_round_(f16_round),
        block_(block) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaKvQat";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int n_rot_;
  bool f16_round_;
  int block_;
};

// KVarN group quantizer (see kvarn_quantize). Inference-only, Metal-only.
class KQKvarnQuantize : public mx::Primitive {
 public:
  explicit KQKvarnQuantize(
      mx::Stream stream,
      int bits,
      bool vside,
      int iterations)
      : mx::Primitive(stream),
        bits_(bits),
        vside_(vside),
        iterations_(iterations) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQKvarnQuantize";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int bits_;
  bool vside_;
  int iterations_;
};

// KVarN record dequantizer (see kvarn_dequant). Inference-only, Metal-only.
class KQKvarnDequant : public mx::Primitive {
 public:
  explicit KQKvarnDequant(mx::Stream stream, int bits, bool vside)
      : mx::Primitive(stream), bits_(bits), vside_(vside) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQKvarnDequant";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int bits_;
  bool vside_;
};

// K-quant fused MoE GLU gather (see moe_glu_gather_kq). Inference-only.
class KQuantMoEGLUKQ : public mx::Primitive {
 public:
  explicit KQuantMoEGLUKQ(
      mx::Stream stream,
      std::string kquant_type,
      std::string act,
      float limit = 0.0f,
      float alpha = 0.0f,
      int out_scale_bits = 0,
      std::string up_type = "",
      bool absent = false)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        act_(std::move(act)),
        limit_(limit),
        alpha_(alpha),
        out_scale_bits_(out_scale_bits),
        up_type_(up_type.empty() ? kquant_type_ : std::move(up_type)),
        absent_(absent) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMoEGLUKQ";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  std::string act_;
  float limit_;
  float alpha_;
  int out_scale_bits_; // kq_out_scale.h; the scales are the last inputs
  std::string up_type_; // the up stack's codec (kquant_type_ when one)
  bool absent_; // ids may name no expert (KQ_MOE_ABSENT_ID)
};

// K-quant gathered matvec (see gather_qmv_kq). Inference-only.
class KQuantGatherQMVKQ : public mx::Primitive {
 public:
  explicit KQuantGatherQMVKQ(
      mx::Stream stream,
      std::string kquant_type,
      int lora_flags = 0,
      int out_scale_bits = 0)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        lora_flags_(lora_flags),
        out_scale_bits_(out_scale_bits) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGatherQMVKQ";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  int lora_flags_;
  int out_scale_bits_;
};

// K-quant fused MoE GLU gather with shared-expert slot (see
// moe_glu_gather_shexp_kq). Inference-only.
class KQuantMoEGLUShexpKQ : public mx::Primitive {
 public:
  explicit KQuantMoEGLUShexpKQ(
      mx::Stream stream,
      std::string kquant_type,
      std::string act,
      std::string shexp_type,
      float limit = 0.0f,
      std::string shexp_up_type = "",
      int out_scale_bits = 0,
      float alpha = 0.0f,
      std::string up_type = "")
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        act_(std::move(act)),
        shexp_type_(std::move(shexp_type)),
        shexp_up_type_(
            shexp_up_type.empty() ? shexp_type_ : std::move(shexp_up_type)),
        limit_(limit),
        alpha_(alpha),
        out_scale_bits_(out_scale_bits),
        up_type_(up_type.empty() ? kquant_type_ : std::move(up_type)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMoEGLUShexpKQ";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  std::string act_;
  std::string shexp_type_; // the shared expert's gate codec
  std::string shexp_up_type_;
  float limit_;
  float alpha_;
  int out_scale_bits_;
  std::string up_type_; // the routed up stack's codec
};

// K-quant gathered matvec with routing mix folded in (see gather_qmv_mix_kq).
// Inference-only.
class KQuantGatherQMVMixKQ : public mx::Primitive {
 public:
  explicit KQuantGatherQMVMixKQ(
      mx::Stream stream,
      std::string kquant_type,
      std::string shexp_type,
      int out_scale_bits = 0)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        shexp_type_(std::move(shexp_type)),
        out_scale_bits_(out_scale_bits) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGatherQMVMixKQ";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  std::string shexp_type_;
  int out_scale_bits_;
};

// No-shared-expert routing mix (see gather_qmv_mix_ns_kq). Inference-only.
class KQuantGatherQMVMixNSKQ : public mx::Primitive {
 public:
  explicit KQuantGatherQMVMixNSKQ(
      mx::Stream stream,
      std::string kquant_type,
      int lora_flags = 0,
      int out_scale_bits = 0,
      bool absent = false)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        lora_flags_(lora_flags),
        out_scale_bits_(out_scale_bits),
        absent_(absent) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGatherQMVMixNSKQ";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  int lora_flags_;
  int out_scale_bits_;
  bool absent_; // ids may name no expert (KQ_MOE_ABSENT_ID)
};

// Router scoring + top-k + score epilogue (see moe_router_topk). Two
// outputs (indices, scores). With matmul the first two inputs are x and
// the router weight and the logits are a temporary of the eval (see
// moe_router_matmul_topk). Inference-only.
class KQuantMoERouterTopK : public mx::Primitive {
 public:
  explicit KQuantMoERouterTopK(
      mx::Stream stream,
      int top_k,
      bool norm,
      bool shared,
      bool has_pes,
      bool has_bias,
      int scoring,
      float scale,
      bool matmul = false)
      : mx::Primitive(stream),
        top_k_(top_k),
        norm_(norm),
        shared_(shared),
        has_pes_(has_pes),
        has_bias_(has_bias),
        scoring_(scoring),
        scale_(scale),
        matmul_(matmul) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantMoERouterTopK";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int top_k_;
  bool norm_;
  bool shared_;
  bool has_pes_;
  bool has_bias_;
  int scoring_;
  float scale_;
  bool matmul_;
};

// Signed block Walsh-Hadamard rotation of activation rows: the run-time
// half of a Hadamard-folded weight. out = H_block((s * perm(x))) per
// contiguous ``block``-wide chunk of the last axis, H normalized by
// 1/sqrt(block) (self-inverse), s an optional float32 [K] sign vector,
// perm an optional (rep, nk, hd) tiled-to-grouped head permute of the
// row. All math in f32, one rounding to x.dtype at the store. block in
// {256, 512, 1024, 2048, 4096}; K a multiple of block.
mx::array hadamard_rotate(
    mx::array x,
    const std::optional<mx::array>& signs,
    int block,
    const std::optional<std::tuple<int, int, int>>& perm = std::nullopt,
    mx::StreamOrDevice s = {});

class KQuantHadamard : public mx::Primitive {
 public:
  explicit KQuantHadamard(
      mx::Stream stream,
      int block,
      bool has_signs,
      int perm_rep,
      int perm_nk,
      int perm_hd)
      : mx::Primitive(stream),
        block_(block),
        has_signs_(has_signs),
        perm_rep_(perm_rep),
        perm_nk_(perm_nk),
        perm_hd_(perm_hd) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantHadamard";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int block_;
  bool has_signs_;
  int perm_rep_;
  int perm_nk_;
  int perm_hd_;
};

// Gated activation feeding a Hadamard-folded projection, fused with its
// rotation: H_block(signs * (act(gate) * x)), act "silu" (swiglu) or
// "sigmoid" (an attention output gate). Math in f32, one rounding to
// x.dtype. gate matches x in shape and dtype.
mx::array glu_hadamard(
    mx::array x,
    mx::array gate,
    const std::optional<mx::array>& signs,
    int block,
    const std::string& activation = "silu",
    mx::StreamOrDevice s = {});

class KQuantGluHadamard : public mx::Primitive {
 public:
  explicit KQuantGluHadamard(
      mx::Stream stream,
      int block,
      bool has_signs,
      bool sigmoid)
      : mx::Primitive(stream),
        block_(block),
        has_signs_(has_signs),
        sigmoid_(sigmoid) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGluHadamard";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int block_;
  bool has_signs_;
  bool sigmoid_;
};

// Fused (residual + rms_norm(h, w)) * scale (see add_rmsnorm).
// Inference-only.
class KQuantAddRMSNorm : public mx::Primitive {
 public:
  explicit KQuantAddRMSNorm(mx::Stream stream, float eps, bool has_scale)
      : mx::Primitive(stream), eps_(eps), has_scale_(has_scale) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantAddRMSNorm";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float eps_;
  bool has_scale_;
};

// Three rms_norms of one tensor sharing the reduction (see rmsnorm_multi3).
// Inference-only.
class KQuantRMSNormMulti3 : public mx::Primitive {
 public:
  explicit KQuantRMSNormMulti3(mx::Stream stream, float eps)
      : mx::Primitive(stream), eps_(eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantRMSNormMulti3";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float eps_;
};

// rms_norm(a, wa) + rms_norm(b, wb) in one dispatch (see rmsnorm2_add).
// Inference-only.
class KQuantRMSNorm2Add : public mx::Primitive {
 public:
  explicit KQuantRMSNorm2Add(mx::Stream stream, float eps)
      : mx::Primitive(stream), eps_(eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantRMSNorm2Add";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float eps_;
};

// Post-norm residual plus the next norm (see add_rmsnorm_norm).
// Inference-only, GPU-only: the op builds the unfused composition elsewhere.
class KQuantAddRMSNormNorm : public mx::Primitive {
 public:
  explicit KQuantAddRMSNormNorm(
      mx::Stream stream,
      float eps,
      float next_eps,
      bool has_scale,
      bool has_post = true)
      : mx::Primitive(stream),
        eps_(eps),
        next_eps_(next_eps),
        has_scale_(has_scale),
        has_post_(has_post) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantAddRMSNormNorm";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float eps_;
  float next_eps_;
  bool has_scale_;
  bool has_post_;
};

// Fused hyper-connection glue primitives (see hc_front_reduce and friends).
// Inference-only, GPU-only.
class KQuantHcFrontReduce : public mx::Primitive {
 public:
  explicit KQuantHcFrontReduce(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcFrontReduce";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

class KQuantHcFrontExpandReduce : public mx::Primitive {
 public:
  explicit KQuantHcFrontExpandReduce(mx::Stream stream)
      : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcFrontExpandReduce";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

class KQuantHcSinkhornCollapse : public mx::Primitive {
 public:
  explicit KQuantHcSinkhornCollapse(
      mx::Stream stream,
      int iters,
      float hc_eps,
      float norm_eps)
      : mx::Primitive(stream),
        iters_(iters),
        hc_eps_(hc_eps),
        norm_eps_(norm_eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcSinkhornCollapse";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int iters_;
  float hc_eps_;
  float norm_eps_;
};

class KQuantHcFrontExpandCollapse : public mx::Primitive {
 public:
  explicit KQuantHcFrontExpandCollapse(
      mx::Stream stream,
      int iters,
      float hc_eps,
      float norm_eps)
      : mx::Primitive(stream),
        iters_(iters),
        hc_eps_(hc_eps),
        norm_eps_(norm_eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcFrontExpandCollapse";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int iters_;
  float hc_eps_;
  float norm_eps_;
};

class KQuantHcSinkhornCollapseLag : public mx::Primitive {
 public:
  explicit KQuantHcSinkhornCollapseLag(
      mx::Stream stream,
      int iters,
      float hc_eps,
      float norm_eps)
      : mx::Primitive(stream),
        iters_(iters),
        hc_eps_(hc_eps),
        norm_eps_(norm_eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcSinkhornCollapseLag";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int iters_;
  float hc_eps_;
  float norm_eps_;
};

class KQuantHcFrontExpandCollapseLag : public mx::Primitive {
 public:
  explicit KQuantHcFrontExpandCollapseLag(
      mx::Stream stream,
      int iters,
      float hc_eps,
      float norm_eps)
      : mx::Primitive(stream),
        iters_(iters),
        hc_eps_(hc_eps),
        norm_eps_(norm_eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcFrontExpandCollapseLag";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int iters_;
  float hc_eps_;
  float norm_eps_;
};

class KQuantHcExpand : public mx::Primitive {
 public:
  explicit KQuantHcExpand(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcExpand";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

// Fused low-rank hyper-connection primitives (see hc_lowrank_front).
// Inference-only, GPU-only.
class KQuantHcLowrankNorm : public mx::Primitive {
 public:
  explicit KQuantHcLowrankNorm(mx::Stream stream, float eps)
      : mx::Primitive(stream), eps_(eps) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcLowrankNorm";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float eps_;
};

class KQuantHcLowrankFront : public mx::Primitive {
 public:
  explicit KQuantHcLowrankFront(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcLowrankFront";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

class KQuantHcLowrankEpilogue : public mx::Primitive {
 public:
  explicit KQuantHcLowrankEpilogue(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcLowrankEpilogue";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

// The mixer as one primitive (see hc_lowrank_mix): two or three
// dispatches, with xn and lo as temporaries of the eval.
class KQuantHcLowrankMix : public mx::Primitive {
 public:
  KQuantHcLowrankMix(
      mx::Stream stream,
      float eps,
      std::string down_type,
      std::string inject_type,
      std::string up_type,
      bool mixed_half = false,
      int combine_mode = 0)
      : mx::Primitive(stream),
        eps_(eps),
        down_type_(std::move(down_type)),
        inject_type_(std::move(inject_type)),
        up_type_(std::move(up_type)),
        mixed_half_(mixed_half),
        combine_mode_(combine_mode) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantHcLowrankMix";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float eps_;
  std::string down_type_;
  std::string inject_type_;
  std::string up_type_;
  bool mixed_half_; // float32 streams, mixed row in the gamma dtype
  int combine_mode_; // 0: off, 1: prev_out in gamma dtype, 2: prev_out float32
};

// Skinny matmul y = x @ w.T at token widths 1..16 (see skinny_matmul).
// Inference-only.
class KQuantSkinnyMV : public mx::Primitive {
 public:
  explicit KQuantSkinnyMV(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSkinnyMV";
  }
  bool is_equivalent(const mx::Primitive& other) const override;
};

// KV cache append (see kv_append). The output shares the cache buffer, so
// two appends are never equivalent. Inference-only.
class KQuantKVAppend : public mx::Primitive {
 public:
  KQuantKVAppend(mx::Stream stream, int64_t offset, int param_slot = -1)
      : mx::Primitive(stream), offset_(offset), param_slot_(param_slot) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVAppend";
  }
  // The input holding the parameter block read on the host, or -1.
  int param_input(int n_inputs) const {
    return param_slot_ >= 0 ? n_inputs - 1 : -1;
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  int64_t offset_;
  // The offset comes from this slot of input 2 (a parameter block).
  int param_slot_;
};

// Batched KV cache append across B independent per-row buffers.
class KQuantKVAppendBatch : public mx::Primitive {
 public:
  KQuantKVAppendBatch(mx::Stream stream, std::vector<int64_t> offsets)
      : mx::Primitive(stream), offsets_(std::move(offsets)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVAppendBatch";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::vector<int64_t> offsets_;
};

// Stream descriptor for a paged KV pool layer. Each stream occupies a
// head-major region [heads, extent_pages * pool_page_rows / tokens_per_row,
// width] of dtype inside every slab.
struct KVStream {
  int heads;
  int width;
  int tokens_per_row;
  mx::Dtype dtype;
};

// Layer-level reference to a paged KV pool: up to 16 slab extents, flattened
// [extent][stream] byte offsets, an int32 page table [T, C], and a 1-D int32
// parameter block holding table rows and lengths.
struct KVPoolRef {
  std::vector<mx::array> slabs;
  std::vector<int64_t> extent_pages;
  std::vector<int64_t> region_offsets;
  mx::array table;
  int pool_page_rows;
  std::vector<KVStream> streams;
  mx::array params;
  int row_slot;
  int len_slot;
};

// Head-strided in-place KV append: buf has strides
// [H * head_stride, head_stride, width, 1] at any byte offset. Shares buf via
// 1-arg copy_shared_buffer and writes x into rows [offset, offset + n). Every
// array sharing the underlying buffer sees the write; the caller must ensure no
// other holder reads or writes the rows being appended.
mx::array kv_append_strided(
    mx::array buf,
    mx::array x,
    int64_t offset,
    mx::StreamOrDevice s = {},
    const std::optional<mx::array>& params = std::nullopt,
    int offset_slot = 0);

// Zero-copy strided view of [row0, row0 + rows) in one stream of one slab.
mx::array kv_pool_view(
    mx::array slab,
    int64_t extent_pages,
    int pool_page_rows,
    const KVStream& stream,
    int64_t region_offset,
    int64_t row0,
    int64_t rows,
    mx::StreamOrDevice s = {});

// Multi-stream gather over a layer's slabs for token rows [start, start +
// count). Unmapped or out-of-bounds page entries read as 0xFF bytes (NaN in
// float streams, all bits set in integer streams).
std::vector<mx::array> kv_pool_gather(
    const KVPoolRef& pool,
    int64_t start,
    int64_t count,
    mx::StreamOrDevice s = {});

// Multi-stream indexed gather of arbitrary logical stream rows named by 1-D [N]
// or 2-D [B, N] int32/uint32 indices across a layer's slabs. Negative int32
// indices write zeros. Rows past params[len_slot + b] // tokens_per_row or on
// unmapped pages write 0xFF bytes.
std::vector<mx::array> kv_pool_gather_rows(
    const KVPoolRef& pool,
    mx::array indices,
    mx::StreamOrDevice s = {});

// Multi-stream scatter into a layer's slabs at token offset start. Writes in
// place and returns every slab sharing its buffer; the caller must ensure no
// other holder reads or writes the destination rows. Validates target pages on
// the host when table and params are evaluated.
std::vector<mx::array> kv_pool_scatter(
    const KVPoolRef& pool,
    std::vector<mx::array> xs,
    int64_t start,
    mx::StreamOrDevice s = {});

// Batched multi-stream append into a layer's slabs at each batch row's live
// length (params[len_slot + b] into table row params[row_slot + b]). Rows with
// a negative table row index or negative start length are no-op rows. Each x in
// xs has shape [B, heads, n, width]. Writes in place and returns every slab
// sharing its buffer; the caller must ensure no other holder reads or writes
// the destination rows. Validates target pages and batch-row disjointness on
// the host when table and params are evaluated.
std::vector<mx::array> kv_pool_append(
    const KVPoolRef& pool,
    std::vector<mx::array> xs,
    mx::StreamOrDevice s = {});

// Multi-extent parallel row copy across all streams. moves is int32 [n, 3] of
// (src_page, dst_page, rows). All dst_page entries in one call must be
// distinct and disjoint from all src_page entries; callers with overlapping
// moves must split them into non-overlapping waves. Writes in place and returns
// every slab sharing its buffer; the caller must ensure no other holder reads
// or writes the destination rows. Validates page bounds and overlap on the host
// when moves is evaluated.
std::vector<mx::array> kv_pool_copy_rows(
    std::vector<mx::array> slabs,
    std::vector<int64_t> extent_pages,
    std::vector<int64_t> region_offsets,
    std::vector<KVStream> streams,
    mx::array moves,
    int pool_page_rows,
    mx::StreamOrDevice s = {});

// Multi-extent 0xFF audit fill across all streams. ranges is int32 [n, 3] of
// (page, first_row, rows). Writes in place and returns every slab sharing its
// buffer; the caller must ensure no other holder reads or writes the filled
// rows. Validates page, row bounds, and tokens_per_row alignment (first_row
// and rows divisible by each stream's tokens_per_row) on the host when ranges
// is evaluated; lazy unaligned ranges round inward to fully covered records so
// live tokens outside the range are never overwritten.
std::vector<mx::array> kv_pool_fill(
    std::vector<mx::array> slabs,
    std::vector<int64_t> extent_pages,
    std::vector<int64_t> region_offsets,
    std::vector<KVStream> streams,
    mx::array ranges,
    int pool_page_rows,
    mx::StreamOrDevice s = {});

// Descriptor for one page-level POSIX pwrite/pread against a paged KV pool.
struct KVPageIOItem {
  int fd{-1};
  int64_t page_id{0};
  int valid_rows{0};
  int64_t file_offset{0};
  uint32_t expected_crc{0};
};

// Aggregate result of kv_pool_pwrite_pages or kv_pool_pread_pages.
// failed_errno entries are positive POSIX errno values, -1 for CRC mismatch,
// or -2 for short read or corrupt frame.
struct KVPageIOResult {
  int64_t bytes_transferred{0};
  std::vector<uint32_t> crc32c;
  std::vector<int> failed_idx;
  std::vector<int> failed_errno;
};

// Tensor metadata entry serialized into a sidecar descriptor table.
struct KVSidecarTensorDesc {
  uint32_t tensor_tag{0};
  int32_t layer_idx{0};
  uint16_t dtype_code{0};
  int ndim{0};
  std::vector<int64_t> shape;
};

// Compute Castagnoli CRC32C (polynomial 0x82F63B78) over data[0..len),
// optionally chained from a previous digest init (0 for a fresh checksum).
uint32_t crc32c(const uint8_t* data, size_t len, uint32_t init = 0);

// Pack and pwrite page records from evaluated base slabs through 16 KiB-aligned
// 4 MiB strip buffers with PG09 footers and Castagnoli CRC32C checksums.
KVPageIOResult kv_pool_pwrite_pages(
    const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<int64_t>>& layer_region_offsets,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    const std::vector<KVPageIOItem>& items,
    const std::vector<std::array<uint8_t, 16>>& page_hashes,
    const std::array<uint8_t, 16>& layout_sig_hash,
    int64_t align_bytes = 16384,
    int num_threads = 1);

// Pread and verify PG09 page records directly into evaluated base slabs
// through 16 KiB-aligned 4 MiB strip buffers.
KVPageIOResult kv_pool_pread_pages(
    const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<int64_t>>& layer_region_offsets,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    const std::vector<KVPageIOItem>& items,
    const std::vector<std::array<uint8_t, 16>>& expected_page_hashes,
    const std::array<uint8_t, 16>& layout_sig_hash,
    bool verify_crc = true,
    int num_threads = 4,
    int64_t align_bytes = 16384);

// Stream an SD09 sidecar file (header, metadata, 64-byte-aligned tensor
// payloads, 96-byte descriptor table, and ST09 trailer) in one aligned pass.
// Returns (disk_bytes, payload_crc32c).
std::pair<int64_t, uint32_t> kv_sidecar_pwrite(
    int fd,
    const std::vector<uint8_t>& header_meta_bytes,
    const std::vector<mx::array>& arrays,
    const std::vector<KVSidecarTensorDesc>& tensor_descs,
    const std::array<uint8_t, 16>& cache_hash,
    int64_t align_bytes = 16384);

// Allocate an exclusive MLX array and pread its bytes from fd through a
// 16 KiB-aligned bounce buffer with optional CRC32C verification.
mx::array array_pread_new(
    const std::vector<int64_t>& shape,
    mx::Dtype dtype,
    int fd,
    int64_t file_offset,
    uint32_t expected_crc = 0,
    bool verify_crc = true);

// Decode/verify GQA attention over a dense (K, V) or 6-stream affine 8-bit
// group-64 (kw, ks, kb, vw, vs, vb) paged KV pool. Optional k_stream_idx and
// v_stream_idx select the K and V streams in dense pools (including 1-stream
// K == V MLA pools with 0, 0 and N-stream pools).
// Supports B >= 1, head_dim in {64, 128, 256, 512}, qL in [1, 4], optional
// sinks, starts, ends (overriding params[len_slot + b]), and per-tile page
// selection lists (pages). Table loads are bounds-checked against
// p < ceil(row_end / pool_page_rows). Extent-class specialization selects
// 1, 4, or 16 slab bindings via function constant 17.
//
// max_kv_len is a hard upper bound on every row's length (not a hint):
// - Pass max_kv_len > 0 whenever ends/params lengths are unevaluated; passing
//   0 with unevaluated lengths raises ValueError.
// - Evaluated row lengths outside [0, min(max_kv_len, capacity)] raise
//   ValueError at build time.
// - Runtime or direct-replayed row lengths outside [0, min(max_kv_len,
//   capacity)], as well as unmapped or out-of-bounds pages in the active
//   range, return NaN in both output and lse for that row.
// - Rebuild any direct-replayed graph before a row grows past the max_kv_len
//   the graph was built with.
mx::array sdpa_decode_gqa_pool(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    const std::optional<mx::array>& pages = std::nullopt,
    int max_kv_len = 0,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    mx::StreamOrDevice s = {});

// sdpa_decode_gqa_pool returning {out, lse}.
std::vector<mx::array> sdpa_decode_gqa_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    const std::optional<mx::array>& pages = std::nullopt,
    int max_kv_len = 0,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    mx::StreamOrDevice s = {});

// Batched speculative-verify attention over a dense (K, V) paged KV pool.
// Optional k_stream_idx and v_stream_idx select the K and V streams (supporting
// 1-stream K == V MLA and N-stream pools). Mirrors sdpa_fa_verify (B >= 1,
// q_len up to 64 / 32 at D = 512, single-dispatch q_chunks, optional per-row
// starts/ends and sliding window) with extent-class specialization (1, 4, 16)
// and bounds-checked table reads.
//
// max_kv_len is a hard upper bound on every row's length (same ValueError,
// runtime NaN, and direct-replay rebuild contract as sdpa_decode_gqa_pool).
mx::array sdpa_fa_verify_pool(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    int q_len,
    int splits = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int window = 0,
    int max_kv_len = 0,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    mx::StreamOrDevice s = {});

// sdpa_fa_verify_pool returning {out, lse}.
std::vector<mx::array> sdpa_fa_verify_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    int q_len,
    int splits = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int window = 0,
    int max_kv_len = 0,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    mx::StreamOrDevice s = {});

// Decode/verify GQA attention over a 4-stream KVarN sealed-record paged KV
// pool ([codes_k, axes_k, codes_v, axes_v], tokens_per_row = 128,
// pool_page_rows % 128 == 0) plus per-row float16 stage_k/stage_v
// [B, n_kv_heads, sink_cap + 128, D]. Supports B >= 1, D in {128, 256, 512},
// qL in [1, 4], k_bits/v_bits in {2, 3, 4, 5, 6, 8}, sinks, starts, ends,
// tail_rows, full_visibility, and max_kv_len (hard bound up to
// sink_cap + table_cols * pool_page_rows + 127; same ValueError / runtime
// NaN / direct-replay rebuild contract as sdpa_decode_gqa_pool).
mx::array sdpa_decode_gqa_kvarn_pool(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int tail_rows = 0,
    bool full_visibility = false,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

// sdpa_decode_gqa_kvarn_pool returning {out, lse}.
std::vector<mx::array> sdpa_decode_gqa_kvarn_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks = std::nullopt,
    int splits = 0,
    int tile_c = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int tail_rows = 0,
    bool full_visibility = false,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

// Batched speculative-verify attention over a 4-stream KVarN sealed-record
// paged KV pool plus per-row float16 stage_k/stage_v. Supports B >= 1,
// D in {128, 256, 512}, q_len up to 64 (32 at D = 512), k_bits/v_bits in
// {2, 3, 4, 5, 6, 8}, starts, ends, window, tail_rows, full_visibility, and
// max_kv_len (same hard-bound contract as sdpa_decode_gqa_kvarn_pool).
mx::array sdpa_fa_verify_kvarn_pool(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int q_len,
    int k_bits,
    int v_bits,
    int splits = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int window = 0,
    int tail_rows = 0,
    bool full_visibility = false,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

// sdpa_fa_verify_kvarn_pool returning {out, lse}.
std::vector<mx::array> sdpa_fa_verify_kvarn_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int q_len,
    int k_bits,
    int v_bits,
    int splits = 0,
    const std::optional<mx::array>& starts = std::nullopt,
    const std::optional<mx::array>& ends = std::nullopt,
    int window = 0,
    int tail_rows = 0,
    bool full_visibility = false,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

class KQuantKVAppendStrided : public mx::Primitive {
 public:
  KQuantKVAppendStrided(mx::Stream stream, int64_t offset, int param_slot = -1)
      : mx::Primitive(stream), offset_(offset), param_slot_(param_slot) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVAppendStrided";
  }
  int param_input(int n_inputs) const {
    return param_slot_ >= 0 ? n_inputs - 1 : -1;
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  int64_t offset_;
  int param_slot_;
};

class KQuantKVPoolView : public mx::Primitive {
 public:
  KQuantKVPoolView(
      mx::Stream stream,
      int64_t extent_pages,
      int pool_page_rows,
      KVStream kv_stream,
      int64_t region_offset,
      int64_t row0,
      int64_t rows)
      : mx::Primitive(stream),
        extent_pages_(extent_pages),
        pool_page_rows_(pool_page_rows),
        kv_stream_(kv_stream),
        region_offset_(region_offset),
        row0_(row0),
        rows_(rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVPoolView";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  void eval_view(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) const;

  int64_t extent_pages_;
  int pool_page_rows_;
  KVStream kv_stream_;
  int64_t region_offset_;
  int64_t row0_;
  int64_t rows_;
};

class KQuantKVPoolGather : public mx::Primitive {
 public:
  KQuantKVPoolGather(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      std::vector<KVStream> streams,
      int pool_page_rows,
      int row_slot,
      int64_t start,
      int64_t count)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        streams_(std::move(streams)),
        pool_page_rows_(pool_page_rows),
        row_slot_(row_slot),
        start_(start),
        count_(count) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVPoolGather";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  std::vector<KVStream> streams_;
  int pool_page_rows_;
  int row_slot_;
  int64_t start_;
  int64_t count_;
};

class KQuantKVPoolGatherRows : public mx::Primitive {
 public:
  KQuantKVPoolGatherRows(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      std::vector<KVStream> streams,
      int pool_page_rows,
      int row_slot,
      int len_slot)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        streams_(std::move(streams)),
        pool_page_rows_(pool_page_rows),
        row_slot_(row_slot),
        len_slot_(len_slot) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantKVPoolGatherRows";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  std::vector<KVStream> streams_;
  int pool_page_rows_;
  int row_slot_;
  int len_slot_;
};

class KQuantKVPoolScatter : public mx::Primitive {
 public:
  KQuantKVPoolScatter(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      std::vector<KVStream> streams,
      int pool_page_rows,
      int row_slot,
      int64_t start,
      int64_t count)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        streams_(std::move(streams)),
        pool_page_rows_(pool_page_rows),
        row_slot_(row_slot),
        start_(start),
        count_(count) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVPoolScatter";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  std::vector<KVStream> streams_;
  int pool_page_rows_;
  int row_slot_;
  int64_t start_;
  int64_t count_;
};

class KQuantKVPoolAppend : public mx::Primitive {
 public:
  KQuantKVPoolAppend(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      std::vector<KVStream> streams,
      int pool_page_rows,
      int row_slot,
      int len_slot,
      int batch_size,
      int64_t count)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        streams_(std::move(streams)),
        pool_page_rows_(pool_page_rows),
        row_slot_(row_slot),
        len_slot_(len_slot),
        batch_size_(batch_size),
        count_(count) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVPoolAppend";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  std::vector<KVStream> streams_;
  int pool_page_rows_;
  int row_slot_;
  int len_slot_;
  int batch_size_;
  int64_t count_;
};

class KQuantKVPoolCopyRows : public mx::Primitive {
 public:
  KQuantKVPoolCopyRows(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      std::vector<KVStream> streams,
      int pool_page_rows)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        streams_(std::move(streams)),
        pool_page_rows_(pool_page_rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVPoolCopyRows";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  std::vector<KVStream> streams_;
  int pool_page_rows_;
};

class KQuantKVPoolFill : public mx::Primitive {
 public:
  KQuantKVPoolFill(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      std::vector<KVStream> streams,
      int pool_page_rows)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        streams_(std::move(streams)),
        pool_page_rows_(pool_page_rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantKVPoolFill";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  std::vector<KVStream> streams_;
  int pool_page_rows_;
};

class KQuantSDPAGQAPool : public mx::Primitive {
 public:
  KQuantSDPAGQAPool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int n_kv_heads,
      int row_slot,
      int len_slot,
      int max_kv_len,
      float scale,
      int splits,
      int tile_c,
      bool has_sinks,
      bool has_starts,
      bool has_ends,
      bool has_pages,
      bool return_lse,
      bool has_kv_q8 = false,
      bool has_kvarn = false,
      int kvarn_k_bits = 0,
      int kvarn_v_bits = 0,
      int kvarn_tail_rows = 0,
      bool kvarn_full_vis = false)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        n_kv_heads_(n_kv_heads),
        row_slot_(row_slot),
        len_slot_(len_slot),
        max_kv_len_(max_kv_len),
        scale_(scale),
        splits_(splits),
        tile_c_(tile_c),
        has_sinks_(has_sinks),
        has_starts_(has_starts),
        has_ends_(has_ends),
        has_pages_(has_pages),
        return_lse_(return_lse),
        has_kv_q8_(has_kv_q8),
        has_kvarn_(has_kvarn),
        kvarn_k_bits_(kvarn_k_bits),
        kvarn_v_bits_(kvarn_v_bits),
        kvarn_tail_rows_(kvarn_tail_rows),
        kvarn_full_vis_(kvarn_full_vis) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAGQAPool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int n_kv_heads_;
  int row_slot_;
  int len_slot_;
  int max_kv_len_;
  float scale_;
  int splits_;
  int tile_c_;
  bool has_sinks_;
  bool has_starts_;
  bool has_ends_;
  bool has_pages_;
  bool return_lse_;
  bool has_kv_q8_;
  bool has_kvarn_;
  int kvarn_k_bits_;
  int kvarn_v_bits_;
  int kvarn_tail_rows_;
  bool kvarn_full_vis_;
};

class KQuantSDPAFAVerifyPool : public mx::Primitive {
 public:
  KQuantSDPAFAVerifyPool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int n_kv_heads,
      int row_slot,
      int len_slot,
      int max_kv_len,
      float scale,
      int q_len,
      int splits,
      bool has_starts,
      bool has_ends,
      int window,
      bool return_lse,
      bool has_kvarn = false,
      int kvarn_k_bits = 0,
      int kvarn_v_bits = 0,
      int kvarn_tail_rows = 0,
      bool kvarn_full_vis = false)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        n_kv_heads_(n_kv_heads),
        row_slot_(row_slot),
        len_slot_(len_slot),
        max_kv_len_(max_kv_len),
        scale_(scale),
        q_len_(q_len),
        splits_(splits),
        has_starts_(has_starts),
        has_ends_(has_ends),
        window_(window),
        return_lse_(return_lse),
        has_kvarn_(has_kvarn),
        kvarn_k_bits_(kvarn_k_bits),
        kvarn_v_bits_(kvarn_v_bits),
        kvarn_tail_rows_(kvarn_tail_rows),
        kvarn_full_vis_(kvarn_full_vis) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantSDPAFAVerifyPool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int n_kv_heads_;
  int row_slot_;
  int len_slot_;
  int max_kv_len_;
  float scale_;
  int q_len_;
  int splits_;
  bool has_starts_;
  bool has_ends_;
  int window_;
  bool return_lse_;
  bool has_kvarn_;
  int kvarn_k_bits_;
  int kvarn_v_bits_;
  int kvarn_tail_rows_;
  bool kvarn_full_vis_;
};

mx::array sdpa_paged_rows_pool(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    mx::array pages,
    const std::optional<mx::array>& ends = std::nullopt,
    int splits = 0,
    int page_rows = 0,
    bool tail_page = false,
    int window = -1,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

mx::array sdpa_fa_indexed_pool(
    mx::array q,
    const KVPoolRef& pool,
    mx::array idx,
    float scale,
    int splits = 0,
    const std::optional<mx::array>& ends = std::nullopt,
    int kv_stream_idx = 0,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

class KQuantSDPAPagedRowsPool : public mx::Primitive {
 public:
  KQuantSDPAPagedRowsPool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int n_kv_heads,
      int row_slot,
      int len_slot,
      int max_kv_len,
      float scale,
      int splits,
      int page_rows,
      bool tail_page,
      int window,
      bool has_ends)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        n_kv_heads_(n_kv_heads),
        row_slot_(row_slot),
        len_slot_(len_slot),
        max_kv_len_(max_kv_len),
        scale_(scale),
        splits_(splits),
        page_rows_(page_rows),
        tail_page_(tail_page),
        window_(window),
        has_ends_(has_ends) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;
  const char* name() const override {
    return "KQuantSDPAPagedRowsPool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int n_kv_heads_;
  int row_slot_;
  int len_slot_;
  int max_kv_len_;
  float scale_;
  int splits_;
  int page_rows_;
  bool tail_page_;
  int window_;
  bool has_ends_;
};

class KQuantSDPAFAIndexedPool : public mx::Primitive {
 public:
  KQuantSDPAFAIndexedPool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int row_slot,
      int len_slot,
      int max_kv_len,
      float scale,
      int splits,
      bool has_ends)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        row_slot_(row_slot),
        len_slot_(len_slot),
        max_kv_len_(max_kv_len),
        scale_(scale),
        splits_(splits),
        has_ends_(has_ends) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;
  const char* name() const override {
    return "KQuantSDPAFAIndexedPool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int row_slot_;
  int len_slot_;
  int max_kv_len_;
  float scale_;
  int splits_;
  bool has_ends_;
};

mx::array qsa_batch_dense_attend_pool(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    bool causal = false,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

mx::array qsa_batch_sparse_attend_pool(
    mx::array q,
    const KVPoolRef& pool,
    mx::array pages,
    float scale,
    int page_rows = 4,
    bool tail_page = true,
    bool causal = false,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    int max_kv_len = 0,
    mx::StreamOrDevice s = {});

class KQuantQSABatchDenseAttendPool : public mx::Primitive {
 public:
  KQuantQSABatchDenseAttendPool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int n_kv_heads,
      int row_slot,
      int len_slot,
      int max_kv_len,
      mx::Dtype kv_dtype,
      float scale,
      bool causal)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        n_kv_heads_(n_kv_heads),
        row_slot_(row_slot),
        len_slot_(len_slot),
        max_kv_len_(max_kv_len),
        kv_dtype_(kv_dtype),
        scale_(scale),
        causal_(causal) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;
  const char* name() const override {
    return "KQuantQSABatchDenseAttendPool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int n_kv_heads_;
  int row_slot_;
  int len_slot_;
  int max_kv_len_;
  mx::Dtype kv_dtype_;
  float scale_;
  bool causal_;
};

class KQuantQSABatchSparseAttendPool : public mx::Primitive {
 public:
  KQuantQSABatchSparseAttendPool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int n_kv_heads,
      int row_slot,
      int len_slot,
      int max_kv_len,
      mx::Dtype kv_dtype,
      float scale,
      int page_rows,
      bool tail_page,
      bool causal)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        n_kv_heads_(n_kv_heads),
        row_slot_(row_slot),
        len_slot_(len_slot),
        max_kv_len_(max_kv_len),
        kv_dtype_(kv_dtype),
        scale_(scale),
        page_rows_(page_rows),
        tail_page_(tail_page),
        causal_(causal) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;
  const char* name() const override {
    return "KQuantQSABatchSparseAttendPool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int n_kv_heads_;
  int row_slot_;
  int len_slot_;
  int max_kv_len_;
  mx::Dtype kv_dtype_;
  float scale_;
  int page_rows_;
  bool tail_page_;
  bool causal_;
};

class KQDsaIndexerScoreDecodePool : public mx::Primitive {
 public:
  KQDsaIndexerScoreDecodePool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int tokens_per_row,
      int row_slot,
      int len_slot,
      int q_offset_slot,
      int q_offset,
      int ratio,
      int max_kv_len,
      bool has_cand)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        tokens_per_row_(tokens_per_row),
        row_slot_(row_slot),
        len_slot_(len_slot),
        q_offset_slot_(q_offset_slot),
        q_offset_(q_offset),
        ratio_(ratio),
        max_kv_len_(max_kv_len),
        has_cand_(has_cand) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQDsaIndexerScoreDecodePool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int tokens_per_row_;
  int row_slot_;
  int len_slot_;
  int q_offset_slot_;
  int q_offset_;
  int ratio_;
  int max_kv_len_;
  bool has_cand_;
};

mx::array dsa_indexer_score_decode_pool(
    mx::array queries,
    const KVPoolRef& pool,
    mx::array weights,
    int q_offset,
    int ratio,
    int stream_idx = 0,
    const std::optional<mx::array>& cand = std::nullopt,
    int max_kv_len = 0,
    int q_offset_slot = -1,
    mx::StreamOrDevice s = {});

class KQQsaBatchSparseSelectPool : public mx::Primitive {
 public:
  KQQsaBatchSparseSelectPool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int tokens_per_row,
      int row_slot,
      int len_slot,
      int q_offset_slot,
      std::vector<int> q_offsets,
      int ratio,
      int topk,
      int max_kv_len,
      std::vector<int> per_row_max_tok,
      std::vector<int> per_row_blocks)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        tokens_per_row_(tokens_per_row),
        row_slot_(row_slot),
        len_slot_(len_slot),
        q_offset_slot_(q_offset_slot),
        q_offsets_(std::move(q_offsets)),
        ratio_(ratio),
        topk_(topk),
        max_kv_len_(max_kv_len),
        per_row_max_tok_(std::move(per_row_max_tok)),
        per_row_blocks_(std::move(per_row_blocks)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQQsaBatchSparseSelectPool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;
  bool is_tight_per_row() const {
    return !per_row_blocks_.empty();
  }

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int tokens_per_row_;
  int row_slot_;
  int len_slot_;
  int q_offset_slot_;
  std::vector<int> q_offsets_;
  int ratio_;
  int topk_;
  int max_kv_len_;
  std::vector<int> per_row_max_tok_;
  std::vector<int> per_row_blocks_;
};

// Fused batched indexer scoring and radix top-k over a paged KV pool key
// stream, returning int32 [B, L, topk]. Pass q_offsets={} when q_offset_slot
// >= 0. max_kv_len is a hard token upper bound, required > 0 when params is
// unevaluated or for direct graph replay. Tight max_kv_len == 0 per-row mode is
// excluded from direct replay. Evaluated row lengths outside [0,
// min(max_kv_len, capacity)] raise ValueError. At runtime or under replay, any
// (b, j) row encountering a NaN score (length out of bounds, invalid table row,
// negative q_offset_slot, or unmapped active page) fills that entire (b, j)
// output row with -1 (0xFFFFFFFFu), which qsa_batch_sparse_attend_pool skips.
mx::array qsa_batch_sparse_select_pool(
    mx::array queries,
    const KVPoolRef& pool,
    mx::array weights,
    std::vector<int> q_offsets,
    int ratio,
    int topk,
    int stream_idx = 0,
    int max_kv_len = 0,
    int q_offset_slot = -1,
    mx::StreamOrDevice s = {});

mx::array sdpa_sparse_decode_pool(
    mx::array q,
    mx::array window,
    const KVPoolRef& pool,
    mx::array idx,
    float scale,
    const std::optional<mx::array>& sinks = std::nullopt,
    const std::optional<mx::array>& win_mask = std::nullopt,
    const std::optional<mx::array>& sel_mask = std::nullopt,
    int splits = 0,
    int score_tail = 0,
    const std::optional<mx::array>& rope_freqs = std::nullopt,
    const std::optional<mx::array>& rope_offsets = std::nullopt,
    bool rope_o_inv = false,
    int o_groups = 0,
    bool o_group_first = false,
    int pool_stream_idx = 0,
    int scales_stream_idx = -1,
    int max_pool_rows = 0,
    mx::StreamOrDevice s = {});

mx::array sdpa_sparse_prefill_pool(
    mx::array q,
    mx::array window,
    const KVPoolRef& pool,
    mx::array idx,
    float scale,
    int band,
    const std::optional<mx::array>& sinks = std::nullopt,
    const std::optional<mx::array>& sel_mask = std::nullopt,
    int score_tail = 0,
    const std::optional<mx::array>& left_padding = std::nullopt,
    int pool_stream_idx = 0,
    int scales_stream_idx = -1,
    int max_pool_rows = 0,
    mx::StreamOrDevice s = {});

class KQSdpaSparseDecodePool : public mx::Primitive {
 public:
  KQSdpaSparseDecodePool(
      mx::Stream stream,
      std::vector<int64_t> extent_pages,
      std::vector<int64_t> region_offsets,
      int pool_page_rows,
      int tokens_per_row,
      int row_slot,
      int len_slot,
      int max_pool_rows,
      float scale,
      int splits,
      bool has_sinks,
      bool has_win_mask,
      bool has_sel_mask,
      bool packed,
      int score_tail,
      int band,
      bool has_left_pad,
      bool has_q_rope,
      bool has_o_inv_rope,
      int o_groups,
      bool o_group_first)
      : mx::Primitive(stream),
        extent_pages_(std::move(extent_pages)),
        region_offsets_(std::move(region_offsets)),
        pool_page_rows_(pool_page_rows),
        tokens_per_row_(tokens_per_row),
        row_slot_(row_slot),
        len_slot_(len_slot),
        max_pool_rows_(max_pool_rows),
        scale_(scale),
        splits_(splits),
        has_sinks_(has_sinks),
        has_win_mask_(has_win_mask),
        has_sel_mask_(has_sel_mask),
        packed_(packed),
        score_tail_(score_tail),
        band_(band),
        has_left_pad_(has_left_pad),
        has_q_rope_(has_q_rope),
        has_o_inv_rope_(has_o_inv_rope),
        o_groups_(o_groups),
        o_group_first_(o_group_first) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;
  const char* name() const override {
    return "KQSdpaSparseDecodePool";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::vector<int64_t> extent_pages_;
  std::vector<int64_t> region_offsets_;
  int pool_page_rows_;
  int tokens_per_row_;
  int row_slot_;
  int len_slot_;
  int max_pool_rows_;
  float scale_;
  int splits_;
  bool has_sinks_;
  bool has_win_mask_;
  bool has_sel_mask_;
  bool packed_;
  int score_tail_;
  int band_;
  bool has_left_pad_;
  bool has_q_rope_;
  bool has_o_inv_rope_;
  int o_groups_;
  bool o_group_first_;
};

// In-place slot scatter write: copies row m of x [M, ...] into row slots[m]
// of row-contiguous pool buf [Cap, ...] and returns a shared-buffer view.
mx::array slot_write(
    mx::array buf,
    mx::array x,
    mx::array slots,
    mx::StreamOrDevice s = {});

class KQuantSlotWrite : public mx::Primitive {
 public:
  explicit KQuantSlotWrite(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantSlotWrite";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }
};

// Batched dense segmented attention over B independent QSA caches.
class KQuantQSABatchDenseAttend : public mx::Primitive {
 public:
  KQuantQSABatchDenseAttend(
      mx::Stream stream,
      std::vector<int> bls,
      std::vector<int> lens,
      float scale,
      bool causal)
      : mx::Primitive(stream),
        bls_(std::move(bls)),
        lens_(std::move(lens)),
        scale_(scale),
        causal_(causal) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantQSABatchDenseAttend";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantQSABatchDenseAttend&>(other);
    return scale_ == o.scale_ && causal_ == o.causal_ && bls_ == o.bls_ &&
        lens_ == o.lens_;
  }

 private:
  std::vector<int> bls_;
  std::vector<int> lens_;
  float scale_;
  bool causal_;
};

// Batched sparse segmented attention over B independent QSA caches.
class KQuantQSABatchSparseAttend : public mx::Primitive {
 public:
  KQuantQSABatchSparseAttend(
      mx::Stream stream,
      std::vector<int> bls,
      std::vector<int> lens,
      float scale,
      int page_rows,
      bool tail_page,
      bool causal)
      : mx::Primitive(stream),
        bls_(std::move(bls)),
        lens_(std::move(lens)),
        scale_(scale),
        page_rows_(page_rows),
        tail_page_(tail_page),
        causal_(causal) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }

  const char* name() const override {
    return "KQuantQSABatchSparseAttend";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const KQuantQSABatchSparseAttend&>(other);
    return scale_ == o.scale_ && page_rows_ == o.page_rows_ &&
        tail_page_ == o.tail_page_ && causal_ == o.causal_ && bls_ == o.bls_ &&
        lens_ == o.lens_;
  }

 private:
  std::vector<int> bls_;
  std::vector<int> lens_;
  float scale_;
  int page_rows_;
  bool tail_page_;
  bool causal_;
};

// Table rows read from a file (see file_rows). CPU streams only. Holds the
// file open for as long as a graph holds the node.
class KQuantFileRows : public mx::Primitive {
 public:
  struct Fd {
    int fd = -1;
    int64_t size = 0;
    int64_t align = 0;
    // The table's row cache (KQ_FILE_ROWS_CACHE), or null.
    std::shared_ptr<void> cache;
    ~Fd();
  };

  KQuantFileRows(
      mx::Stream stream,
      std::shared_ptr<Fd> fd,
      int64_t offset,
      int64_t row_bytes,
      int64_t rows)
      : mx::Primitive(stream),
        fd_(std::move(fd)),
        offset_(offset),
        row_bytes_(row_bytes),
        rows_(rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  const char* name() const override {
    return "KQuantFileRows";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

 private:
  std::shared_ptr<Fd> fd_;
  int64_t offset_;
  int64_t row_bytes_;
  int64_t rows_;
};

// Routed-expert slot remap + residency shed (see route_shed).
// Inference-only.
class KQuantRouteShed : public mx::Primitive {
 public:
  explicit KQuantRouteShed(mx::Stream stream) : mx::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantRouteShed";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return true;
  }
};

// Gather (MoE) quantized matmul. vjp implements only the gradient wrt x (a
// per-expert gather with the transpose flipped, scatter-added back to the
// source x rows) so LoRA can train on a frozen kquant base; jvp/vmap and the
// gradient wrt the weights/scales/indices inherit the base-class throwing
// defaults. The gather_qmm_rhs fast path (the only function-constant kernel) is
// deferred - it requires right_sorted_ == true, i.e. rhs_indices defaulted +
// sorted_indices, which callers never do (they always pass rhs_indices
// explicitly). The dispatch falls through to gather_qmm / gather_qmv, which is
// correctness-preserving for all inputs.
class KQuantGatherQMM : public mx::Primitive {
 public:
  explicit KQuantGatherQMM(
      mx::Stream stream,
      std::string kquant_type,
      int group_size,
      int bits,
      bool transpose,
      bool left_sorted,
      bool right_sorted,
      int out_scale_mode = 0)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        group_size_(group_size),
        bits_(bits),
        transpose_(transpose),
        left_sorted_(left_sorted),
        right_sorted_(right_sorted),
        out_scale_mode_(out_scale_mode) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGatherQMM";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

  // Gradient wrt x only (arg 0): gather the cotangent against the experts with
  // the transpose flipped, then scatter-add the rows back via lhs_indices. The
  // quantized weights/scales (arg 1/2) and the indices (arg 3/4) throw.
  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;

 private:
  std::string kquant_type_;
  int group_size_;
  int bits_;
  bool transpose_;
  bool left_sorted_;
  bool right_sorted_;
  // The output scale (kq_out_scale.h), the last input when not 0.
  int out_scale_mode_;
};

// Tile-map builder (see expert_tile_map). Multi-output: {map, counts}.
// Inference-only, Metal-only.
class KQuantExpertTileMap : public mx::Primitive {
 public:
  explicit KQuantExpertTileMap(mx::Stream stream, int n_experts, int tile_rows)
      : mx::Primitive(stream), n_experts_(n_experts), tile_rows_(tile_rows) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantExpertTileMap";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int n_experts_;
  int tile_rows_;
};

// Segment-walking gather GEMM (see gather_qmm_seg). Inference-only, Metal-only:
// eval_cpu and the default vjp/jvp throw.
class KQuantGatherQMMSeg : public mx::Primitive {
 public:
  explicit KQuantGatherQMMSeg(
      mx::Stream stream,
      std::string kquant_type,
      int group_size,
      int bits,
      int tile_rows,
      int out_scale_mode = 0,
      float relu2_limit = -1.0f)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        group_size_(group_size),
        bits_(bits),
        tile_rows_(tile_rows),
        out_scale_mode_(out_scale_mode),
        relu2_limit_(relu2_limit) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantGatherQMMSeg";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  int group_size_;
  int bits_;
  int tile_rows_;
  // The output scale (kq_out_scale.h), the last input when not 0.
  int out_scale_mode_;
  // Fused clamped_relu2 limit; < 0 disables, 0 is plain relu^2.
  float relu2_limit_;
};

// Encode a float weight tensor into K-quant wire bytes. Multi-output primitive:
// outputs[0] = wq (uint8), outputs[1] = scales placeholder (uint8, shape [1]).
// Whether an imatrix is used is derived from inputs.size() (1 = w only, 2 = w +
// imatrix). Inference-only: jvp/vjp/vmap throw. Runs on CPU or Metal.
class KQuantQuantize : public mx::Primitive {
 public:
  explicit KQuantQuantize(
      mx::Stream stream,
      std::string kquant_type,
      int group_size,
      int bits)
      : mx::Primitive(stream),
        kquant_type_(std::move(kquant_type)),
        group_size_(group_size),
        bits_(bits) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantQuantize";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  std::string kquant_type_;
  int group_size_;
  int bits_;
};

// ---------------- shared-event stream primitives ----------------
// Building blocks for the feeder decode loop (docs/feeder/DESIGN.md): a
// process-wide MTLSharedEvent registry with a host-side API, and two ops that
// encode a signal/wait against a registered event directly on the Metal
// command stream, so a single command buffer can hand control to a CPU feeder
// mid-stream and resume when it answers. Registry handles are opaque
// non-zero integers; every call throws on an unknown handle, and all of it
// throws on CPU-only builds (there is no event to encode).

// Create/destroy a shared event. Events start at signaled value 0.
uint64_t shared_event_create();
void shared_event_destroy(uint64_t handle);

// Host side: set the event's value (the GPU-visible signal, including the
// UINT64_MAX poison that releases any encoded wait), read it, or block until
// it reaches `value` (timeout_ms < 0 waits forever; returns false on
// timeout).
void shared_event_set(uint64_t handle, uint64_t value);
uint64_t shared_event_read(uint64_t handle);
bool shared_event_wait(uint64_t handle, uint64_t value, int64_t timeout_ms);

// Writable zero-copy host buffer: page-aligned host memory wrapped no-copy
// in a Metal shared-storage buffer, as a uint8 array of `shape` plus the raw
// base address (for the Python binding's writable memoryview over the same
// bytes; valid exactly as long as the array lives). The CPU-write -> GPU-read
// ordering contract is the caller's, via the event ops below.
std::pair<mx::array, uintptr_t> arena_alloc(
    const mx::Shape& shape,
    mlx::core::Dtype dtype = mlx::core::uint8);

// GPU residency: stage arrays' buffers into the Metal device residency
// set (insert per array, then one commit), so command buffers stop
// re-wiring those pages on every use (the cost that dominates streamed
// decode once weights are host-pinned). Membership lasts for the buffer's
// lifetime. Both return false on non-Metal builds; insert also returns
// false for an array with no materialized data.
// Safe to call from any thread: one lock serializes the three calls.
bool residency_insert(const mx::array& a);
bool residency_commit();
// Remove before freeing a set member (a freed buffer must not stay in the
// set); takes effect at the next commit.
bool residency_erase(const mx::array& a);

// Stream side: identity ops on `x` that encode an MTLSharedEvent signal/wait
// at their position in the graph's evaluation order. The returned array
// aliases x and MUST be threaded into downstream compute (or evaluated
// explicitly) - an unused output is dead code and encodes nothing. eval_cpu
// is a plain identity so CPU placements remain legal no-ops.
mx::array event_signal(
    const mx::array& x,
    uint64_t handle,
    uint64_t value,
    mx::StreamOrDevice s = {});
mx::array event_wait(
    const mx::array& x,
    uint64_t handle,
    uint64_t value,
    mx::StreamOrDevice s = {});

class KQuantEventSignal : public mx::Primitive {
 public:
  explicit KQuantEventSignal(mx::Stream stream, uint64_t handle, uint64_t value)
      : mx::Primitive(stream), handle_(handle), value_(value) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantEventSignal";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  uint64_t handle_;
  uint64_t value_;
};

class KQuantEventWait : public mx::Primitive {
 public:
  explicit KQuantEventWait(mx::Stream stream, uint64_t handle, uint64_t value)
      : mx::Primitive(stream), handle_(handle), value_(value) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantEventWait";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  uint64_t handle_;
  uint64_t value_;
};

// A lazy subgraph recorded once and run as one primitive (see
// kquant_fused_graph.cpp). fuse_graph records the graph between `inputs`
// and `outputs`; fused_call builds its outputs for new inputs of the same
// shapes and dtypes as one multi-output array. `serial` runs the tape in a
// serial compute encoder. `direct` lets a tape on a GPU stream replay the
// Metal calls of its primitives from its second eval on; it needs the
// lever cache on (kq_env_cache) and primitives of the listed types, and
// runs the primitives otherwise. `level` 2 (the default) orders the tape
// in barrier groups, 1 by depth from the inputs, 0 in the walk's order (one
// branch to its end, then the next): the same primitives on the same
// operands, with independent ones next to each other at 1 and 2. `bound`
// marks a record a bound session replays: its direct list also takes the
// types listed for bound records in kquant_fused_graph.cpp (Sign, Abs,
// Sqrt, Maximum, Sum, Convolution).
//
// Parameter block. `params` names one input, an int32 vector filled on the
// host, whose slots hold the values that change between replays of one
// record (an offset, a length, a count). Kernels reach them two ways: a kq
// entry point that takes the block and a slot reads the value on the host
// when it encodes (kq_param_value, kq_param_site in kquant_internal.h), and
// a custom Metal kernel takes the block as an ordinary buffer. A slot may
// take any value in the range `param_ranges` gives it; a slot with no range
// keeps the value it had at fuse_graph. fused_call and fused_patch refuse a
// block outside that (std::invalid_argument, false): the caller then
// records again or runs its plain path. A primitive that reads its block on
// the host may read it only from the `params` input or from an array the
// tape holds (evaluated at fuse_graph): fuse_graph refuses one that reads
// it from any other of its inputs (std::invalid_argument), since a kernel
// of the same eval may not have written that input when the primitive is
// encoded.
struct FusedParamRange {
  int slot;
  int32_t lo;
  int32_t hi;
};
struct FusedTape;
std::shared_ptr<const FusedTape> fuse_graph(
    const std::vector<mx::array>& inputs,
    const std::vector<mx::array>& outputs,
    bool serial = false,
    bool direct = false,
    int level = 2,
    int params = -1,
    const std::vector<FusedParamRange>& param_ranges = {},
    bool bound = false);
std::vector<mx::array> fused_call(
    const std::shared_ptr<const FusedTape>& tape,
    const std::vector<mx::array>& inputs);
std::vector<std::string> fused_nodes(
    const std::shared_ptr<const FusedTape>& tape);
int fused_constants(const std::shared_ptr<const FusedTape>& tape);
// What a `direct` tape has learned. state: "" (not direct), "new",
// "recorded" (one eval seen under KQ_FUSED_DIRECT_CHECK), "replay",
// "refused" (runs the primitives; reason and primitives say why), "waiting"
// (lever cache off).
struct FusedDirectInfo {
  std::string state;
  std::string reason;
  std::vector<std::string> primitives;
  uint64_t replays{0};
  uint64_t plain_runs{0};
  // Replays that opened with a barrier (mlx's rule found their first
  // barrier group reading or writing what the encoder wrote or read since
  // its last barrier).
  uint64_t opened{0};
  int calls_recorded{0};
  int calls{0};
  int dispatches{0};
  int barriers{0};
  int barriers_recorded{0};
  int scratch_buffers{0};
  size_t scratch_bytes{0};
  size_t kept_bytes{0};
  size_t program_bytes{0};
  size_t pool_bytes{0};
};
FusedDirectInfo fused_direct_info(const std::shared_ptr<const FusedTape>& tape);
// Test hook (bindings: _direct_pool_programs): (entries, live) of the
// calling thread's pool for GPU stream `stream_index`: the programs it holds
// buffers for, and of those the ones not yet dropped. A dropped program
// leaves the pool as it goes, so the two are equal.
std::pair<int, int> direct_pool_programs(int stream_index);
// Test hook (bindings: _direct_program_pools): (entries, live) of the list
// of pools the record's program is assigned in, which it leaves when it
// goes; (0, 0) with no program.
std::pair<int, int> direct_program_pools(
    const std::shared_ptr<const FusedTape>& tape);
// Test hook (bindings: _direct_assign_fault): of the buffers the calling
// thread's direct_assign calls make from now, the n-th (from 0) throws, as
// mlx's malloc does at its resource limit; -1 for none. Once.
void direct_assign_fault(int n);
// The Metal calls a direct tape replays, one line a call as its primitives
// made them, buffers by role, then one line a buffer and one an output.
// Empty until the tape has a program. Two tapes of one key give the same
// lines; the tests compare them.
std::vector<std::string> fused_direct_calls(
    const std::shared_ptr<const FusedTape>& tape);
// Debug: every encoder call made on the default GPU stream between the two
// calls, one line a call (kernels by name, buffers numbered by first use).
// No recording may run in between: trace warm records only.
void encoder_trace_begin();
std::vector<std::string> encoder_trace_end();
std::vector<bool> fused_used_inputs(
    const std::shared_ptr<const FusedTape>& tape);

// Bound replay: a record replayed from C++ with no Python object, no mlx
// graph and no mlx eval, for a caller that owns its command buffers (a
// completion-handler chain).
//
// fused_bind (once a layout and a stage in flight; holds the GIL if Python
// is about) resolves the record's buffers for `inputs` and allocates its
// outputs. `outputs` come back as evaluated arrays over those buffers: the
// next record binds them and Python reads them with no eval. Their content
// is that of the last command buffer the binding was encoded into, once it
// has completed; nothing in mlx waits for that buffer, so a host reader
// waits on the caller's own completion. An output that is a view of an
// input (an in-place write) shares the input's buffer. The record must
// have its program (fused_direct_info state "replay"), learned under the
// mlx config the binding thread reads, and the inputs the recorded layout;
// otherwise fused_bind throws. A binding keeps the program it bound: after
// an mlx config change, bind again. Each binding owns a pool of
// the buffers between the record's kernels, scratch_bytes in all
// (fused_binding_info), so stages in flight on separate command buffers
// share none; the pool is freed with the binding. The pool also holds the
// arrival counters of kernels that count their threadgroups
// (quantized_matmul_rms_norm and quantized_matmul_rms_norm_pair), zeroed
// when bound and returned to zero by the kernels on every call. A command
// buffer that fails partway can leave a partial count, which every later
// call of the binding would carry as wrong bits with no error. Only
// fused_commit_detached sees the status of the buffer it commits: it marks
// the bindings it encoded into a failed buffer, and fused_encode then
// throws for them. A caller that commits its own command buffers reads
// their status itself, and after one a binding was encoded into fails it
// releases the binding and binds again; nothing marks the binding for it.
//
// fused_patch writes one slot of the binding's parameter block (the buffer
// of the block passed to fused_bind) and returns false, writing nothing,
// when the value is outside the range the record covers. fused_params is
// the block itself for a caller that writes several slots; fused_encode
// then checks every slot.
//
// fused_encode sends the record's Metal calls to `compute_encoder` (an
// MTLComputeCommandEncoder of a command buffer of fused_command_queue's
// queue, concurrent dispatch type as mlx's). It takes no lock, allocates
// nothing unless it throws and touches no mlx state: any thread may call
// it. It returns
// false and sends nothing when a slot is outside its range, and throws,
// sending nothing, for a binding marked failed. Rules for the caller: one
// binding is encoded by one thread at a time; the block is not
// written between fused_encode and the completion of that command buffer
// (kernels may read it on the GPU), so each stage in flight has its own
// binding and block; the binding outlives every command buffer it was
// encoded into; no mlx eval writes the bound buffers while a stage is in
// flight. fused_encode puts a barrier ahead of the replay and none after
// it: a dispatch the caller encodes next into the same encoder that reads
// an output, or a buffer the record wrote in place, needs a barrier of the
// caller's own ahead of it.
struct FusedBinding;
std::shared_ptr<FusedBinding> fused_bind(
    const std::shared_ptr<const FusedTape>& tape,
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs);
bool fused_patch(FusedBinding& binding, int slot, int32_t value) noexcept;
int32_t* fused_params(FusedBinding& binding) noexcept;
bool fused_encode(FusedBinding& binding, void* compute_encoder);
void* fused_command_queue(mx::Stream s);
struct FusedBindingInfo {
  size_t output_bytes{0}; // buffers allocated for the outputs
  size_t param_bytes{0};
  size_t blob_bytes{0}; // the binding's copy of the kernel arguments
  size_t scratch_bytes{0}; // bytes between kernels the record uses
  // the binding's own buffers between kernels and its arrival counters
  size_t pool_bytes{0};
};
FusedBindingInfo fused_binding_info(const FusedBinding& binding);
// Test helper: encodes the bindings in order into one command buffer of
// its own on a new thread, commits and waits. The caller has no mlx work
// in flight on the stream (mx::synchronize first). When the buffer fails
// it marks every binding it encoded into it failed and throws mlx's words
// for the failure; it throws, encoding nothing, when a binding is marked
// failed.
std::vector<bool> fused_commit_detached(
    const std::vector<std::shared_ptr<FusedBinding>>& bindings,
    mx::Stream s);

// Bound session: direct records replayed one after another onto command
// buffers the session owns, with no mlx graph and no mlx eval, for a caller
// that runs a chain of records every round (a speculative verify) and
// wants the host cost of a round to be the Metal calls alone. Unlike a
// binding (fused_bind) a call takes new inputs and makes new outputs each
// time, so a chain may read whatever the round before left, from any
// layout of a record that has its program.
//
// bound_call encodes one replay of `tape` for `inputs` onto the session's
// open command buffer (it opens one when none is) and returns 0, or a code
// and nothing encoded when the record cannot be replayed now: 1 not a
// direct record of the session's GPU stream and thread, 2 a shape or dtype
// differs, 3 an input has no buffer yet (a lazy array: the caller commits,
// evaluates it, calls again), 4 no program yet, 5 an input is laid out
// differently, 6 the parameter block is not readable on the host, 7 a
// parameter outside its range, 8 too many buffers, 9 no command buffer,
// 10 mlx has an encoder open on the stream (a call from inside an eval).
// Outputs are new arrays over new buffers (or views of an input the record
// writes in place). mlx takes them for evaluated. Order on the GPU is by
// fences, as between mlx's own encoders: a session encoder waits for the
// encoder that last wrote one of its inputs and enters its outputs in the
// stream encoder's map, so a later mlx eval that reads them waits for the
// session's encoder. A host read with no mlx eval in front of it does not
// wait for the session's buffer (libmlx does not export Event's
// constructor, so the arrays cannot carry an event of their own): such a
// reader calls bound_wait first.
//
// bound_commit ends and commits the open buffer; false when none is open.
// A command buffer of the session that ends in error (an out of memory or
// page-in error, a GPU timeout) is handled as mlx 0.32 handles its own: the
// completion handler keeps the first error in mlx's words ("[METAL] Command
// buffer execution failed: ...") and never throws; bound_wait raises it on
// the caller's thread (std::runtime_error), and so does every later
// bound_call, bound_copy, bound_commit and bound_wait of the session.
// bound_commit first commits a buffer it holds open, as mlx commits what it
// encoded before an error: the fences of its closed encoders are in the map.
// Metal has no host call that updates an MTLFence, and mlx does nothing for
// its own in a failed buffer; the session's entries leave the map when
// their buffer completes, failed or not.
// Rules for the caller: one thread a session; bound_commit before any mlx
// eval (mx::eval, mx::async_eval, a host read) while a buffer is open,
// since the outputs of an open encoder are not in the map yet; inputs
// written by an mlx eval were submitted with mx::async_eval before the
// call (mlx commits at the end of every eval).
//
// Shared with the replay inside an eval: the program (direct_emit,
// direct_patch, direct_assign over the session's own pool) and a barrier
// ahead of each replay. The session's encoders are its own; nothing of
// mlx's open encoder is touched.
struct BoundSession;
struct BoundSessionInfo {
  uint64_t calls{0};
  uint64_t commits{0};
  uint64_t refused{0};
  int last_refusal{0};
  int last_lazy_input{-1}; // input index of the last refusal with code 3
  int open_calls{0};
  int open_dispatches{0};
  uint64_t encoders{0}; // encoders opened
  uint64_t copies{0}; // arrays copied by bound_copy
  uint64_t fence_waits{0}; // waits for an earlier encoder's fence
  size_t pool_bytes{0}; // the session's buffers between kernels
  size_t in_flight{0}; // committed command buffers not yet reaped
};
// A session takes the stream of the first record it is called with.
std::shared_ptr<BoundSession> bound_session();
int bound_call(
    BoundSession& session,
    const std::shared_ptr<const FusedTape>& tape,
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs);
struct BoundChainResult {
  int completed{0};
  int rc{0};
  std::vector<mx::array> carry;
  std::vector<std::vector<mx::array>> extras;
};
// Encode a consecutive chain of direct records in one C++ call, carrying
// the first `out_carry_counts[i]` outputs of step i into step i + 1 and
// committing before steps where `commit_before[i]` is true. All chain
// lengths and carry counts are validated before any step is encoded or
// committed. On partial completion (`rc != 0` at step `completed`),
// `commit_before[completed]` has already run if true; otherwise work from
// steps 0..completed-1 remains open on the session until bound_commit.
BoundChainResult bound_call_chain(
    BoundSession& session,
    const std::vector<std::shared_ptr<const FusedTape>>& tapes,
    const std::vector<mx::array>& init_carry,
    const std::vector<std::vector<mx::array>>& step_extras,
    const std::vector<int>& out_carry_counts,
    const std::vector<bool>& commit_before);
// Copies of `inputs` (row contiguous arrays that are evaluated or in
// flight) into new buffers, as one blit encoder on the session's open
// command buffer: the copy a caller owes before a record writes an array
// in place that another holder still reads, made without an mlx graph.
// Returns 0 or a code of bound_call (2 not row contiguous, 3 lazy).
int bound_copy(
    BoundSession& session,
    mx::Stream stream,
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs);
bool bound_commit(BoundSession& session);
// Returns once every buffer the session committed has completed; raises the
// session's failure. Called on the session's thread, like every session call.
void bound_wait(BoundSession& session);
BoundSessionInfo bound_session_info(const BoundSession& session);
// Commits a buffer the session holds open (never raises), ahead of
// dropping it.
void bound_close(BoundSession& session);
// Test hook (bindings: _bound_fail): with `next`, the next buffer the
// session commits completes as failed with Metal's description `what`;
// without, the session is as after such a buffer completed.
void bound_fail(BoundSession& session, const std::string& what, bool next);

// Turns the cache of KQ_* environment reads on or off for the process and
// drops what it holds; returns the previous setting. Off by default: a
// server that sets its levers before it starts turns it on.
bool kq_env_cache(bool on);

// Runtime read/write of MLX's command-buffer split caps (ops, MB per
// buffer). get reads the calling thread's effective caps; set writes the
// global caps and returns the previous global pair; set_thread holds caps
// for the calling thread only and returns its previous effective pair;
// clear_thread drops them. GPU-only; see kquant_cb_caps.cpp.
std::pair<int, int> get_cb_caps();
std::pair<int, int> set_cb_caps(int max_ops, int max_mb);
std::pair<int, int> set_thread_cb_caps(int max_ops, int max_mb);
void clear_thread_cb_caps();

// A commit boundary carried by the graph: an identity on x whose GPU eval
// makes mlx end and commit the command buffer encoded so far (a no-op when
// the buffer is empty). cb_commit_marks counts the boundaries it made. See
// kquant_cb_mark.cpp.
mx::array cb_commit_mark(const mx::array& x, mx::StreamOrDevice s = {});
uint64_t cb_commit_marks();

// A probe of command buffer boundaries: an identity on x whose GPU eval logs
// the commits the evaluating thread has made. cb_probe_log returns and
// clears the calling thread's log: entry i is the number of commits the
// thread made between the first probe and probe i, one count summed over
// the streams its probes ran on, each stream counted from its own first
// probe. While the log is open, the encoder of such a stream holds a
// stand-in for its command queue that counts the buffers made on it.
mx::array cb_probe(const mx::array& x, mx::StreamOrDevice s = {});
std::vector<int> cb_probe_log();

// Sparse decode attention over a window [B, 1, W, D] read whole plus pool
// [B, P, D] rows listed per query in idx [B, L, N] (int32/uint32; a negative
// or out-of-range entry is skipped). K == V. Optional per-head sinks [H]
// join the softmax denominator; optional bool masks win_mask [L, W] /
// [B, L, W] and sel_mask [L, N] / [B, L, N] drop keys (False = dropped).
// splits 0 picks the key-split count. Returns [B, H, L, D] in q's dtype.
// Metal-only.
// With pool_scales, pool is the uint8 [B, P, D / 2] code array of
// latent_fp4_pack and pool_scales its uint8 [B, P, D / 16] scales; the
// rows dequantize as they stage.
mx::array sdpa_sparse_decode(
    mx::array q,
    mx::array window,
    mx::array pool,
    mx::array idx,
    float scale,
    const std::optional<mx::array>& sinks = std::nullopt,
    const std::optional<mx::array>& win_mask = std::nullopt,
    const std::optional<mx::array>& sel_mask = std::nullopt,
    int splits = 0,
    const std::optional<mx::array>& pool_scales = std::nullopt,
    int score_tail = 0,
    const std::optional<mx::array>& rope_freqs = std::nullopt,
    const std::optional<mx::array>& rope_offsets = std::nullopt,
    bool rope_o_inv = false,
    int o_groups = 0,
    bool o_group_first = false,
    mx::StreamOrDevice s = {});

class KQSdpaSparseDecode : public mx::Primitive {
 public:
  explicit KQSdpaSparseDecode(
      mx::Stream stream,
      float scale,
      int splits,
      bool has_sinks,
      bool has_win_mask,
      bool has_sel_mask,
      bool packed,
      int score_tail,
      int band = 0,
      bool has_left_pad = false,
      bool has_q_rope = false,
      bool has_o_inv_rope = false,
      int o_groups = 0,
      bool o_group_first = false)
      : mx::Primitive(stream),
        scale_(scale),
        splits_(splits),
        has_sinks_(has_sinks),
        has_win_mask_(has_win_mask),
        has_sel_mask_(has_sel_mask),
        packed_(packed),
        score_tail_(score_tail),
        band_(band),
        has_left_pad_(has_left_pad),
        has_q_rope_(has_q_rope),
        has_o_inv_rope_(has_o_inv_rope),
        o_groups_(o_groups),
        o_group_first_(o_group_first) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQSdpaSparseDecode";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int splits_;
  bool has_sinks_;
  bool has_win_mask_;
  bool has_sel_mask_;
  bool packed_;
  int score_tail_;
  // Above 0 the node is sdpa_sparse_prefill on the NAX split kernel: the
  // window input holds S rows and query l reads its band of them.
  int band_;
  bool has_left_pad_;
  bool has_q_rope_;
  bool has_o_inv_rope_;
  int o_groups_;
  bool o_group_first_;
};

// Prefill form of sdpa_sparse_decode: query l of window [B, 1, S, D]
// (S >= L, the last L rows are the queries' own positions) reads the rows
// [pos - band + 1, pos] with pos = S - L + l, then the pool [B, P, D] rows
// listed in idx [B, L, N]. K == V. Optional sinks [H], sel_mask [L, N] /
// [B, L, N], and left_padding [B] int32 (window rows < left_padding[b] are
// masked out per batch row). One dispatch, no key split. Returns [B, H, L, D].
// Metal-only.
mx::array sdpa_sparse_prefill(
    mx::array q,
    mx::array window,
    mx::array pool,
    mx::array idx,
    float scale,
    int band,
    const std::optional<mx::array>& sinks = std::nullopt,
    const std::optional<mx::array>& sel_mask = std::nullopt,
    const std::optional<mx::array>& pool_scales = std::nullopt,
    int score_tail = 0,
    const std::optional<mx::array>& left_padding = std::nullopt,
    mx::StreamOrDevice s = {});

class KQSdpaSparsePrefill : public mx::Primitive {
 public:
  explicit KQSdpaSparsePrefill(
      mx::Stream stream,
      float scale,
      int band,
      bool has_sinks,
      bool has_sel_mask,
      bool packed,
      int score_tail,
      bool has_left_pad = false)
      : mx::Primitive(stream),
        scale_(scale),
        band_(band),
        has_sinks_(has_sinks),
        has_sel_mask_(has_sel_mask),
        packed_(packed),
        score_tail_(score_tail),
        has_left_pad_(has_left_pad) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQSdpaSparsePrefill";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float scale_;
  int band_;
  bool has_sinks_;
  bool has_sel_mask_;
  bool packed_;
  int score_tail_;
  bool has_left_pad_;
};

// MiniMax-H3 video sparse attention (VSA), the block-sparse part. q, k, v
// [S_pad, heads, 128] bfloat16 are the tiled sequence, S_pad =
// len(variable_block_sizes) * tile_size. Tile t holds
// variable_block_sizes[t] live rows, then pad slots, and the first
// num_prefix_tiles tiles are the dense prefix. Video query tile j of head h
// attends the live rows of the first block_num[h, j] key tiles listed in
// block_idx[h, j], skipping an index outside [0, tiles). Returns
// [S_pad, heads, 128] with the live video query rows filled and every other
// row zero. Tile size 64. GPU only, on NAX hardware (nax_available()).
// query_rows (16, 32 or 64) defaults by the number of video tiles. With
// coarse (float32 [heads, tiles, 128]) and gate (q's shape and dtype), each
// written row adds bf16(coarse[h, tile] * gate[row]) to its bfloat16 output,
// and a video tile with no key tile holds that term alone.
mx::array vsa_block_sparse(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array block_idx,
    mx::array block_num,
    mx::array variable_block_sizes,
    int num_prefix_tiles,
    float scale,
    int tile_size = 64,
    std::optional<int> query_rows = std::nullopt,
    std::optional<mx::array> coarse = std::nullopt,
    std::optional<mx::array> gate = std::nullopt,
    mx::StreamOrDevice s = {});

// The identity on x, refusing any shapeless compiled replay. vsa_attention
// passes q through it first: its graph holds the index arrays of one
// geometry, which a shapeless replay would reuse at other shapes.
mx::array vsa_fixed_shapes(const mx::array& x, mx::StreamOrDevice s = {});

// The float32 sum of each 64-row tile of bfloat16 x [tiles * 64, heads, D],
// [tiles, heads, D], with the bits of MLX's
// x.astype(float32).reshape(tiles, 64, heads, D).sum(1), and on the GPU no
// float32 copy of x (vsa_attention's pools).
mx::array vsa_tile_sums(const mx::array& x, mx::StreamOrDevice s = {});

// x as itself, or at eval a row-major copy of x when x is a strided view of
// at most INT32_MAX elements that spans more than INT32_MAX elements of its
// buffer, which MLX's GPU gather would read with 32-bit offsets
// (vsa_attention's tile gathers; docs/upstream-defects.md).
mx::array vsa_gather_source(const mx::array& x, mx::StreamOrDevice s = {});

// VSA block-sparse attention primitive (see vsa_block_sparse).
// Inference-only.
class KQuantVSABlockSparse : public mx::Primitive {
 public:
  KQuantVSABlockSparse(
      mx::Stream stream,
      int n_prefix,
      int tile,
      int query_rows,
      float scale,
      bool gated,
      std::vector<mx::Shape> input_shapes)
      : mx::Primitive(stream),
        n_prefix_(n_prefix),
        tile_(tile),
        query_rows_(query_rows),
        scale_(scale),
        gated_(gated),
        input_shapes_(std::move(input_shapes)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override;

  const char* name() const override {
    return "KQuantVSABlockSparse";
  }
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  int n_prefix_;
  int tile_;
  int query_rows_;
  float scale_;
  // coarse and gate follow the six attention inputs.
  bool gated_;
  // The shapes the call was built and checked for.
  std::vector<mx::Shape> input_shapes_;
};

} // namespace mlx_kquant
