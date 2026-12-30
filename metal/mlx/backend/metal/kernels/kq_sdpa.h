// Vector scaled-dot-product-attention kernels for large head dims (e.g. 512)
// that stock MLX's vector allowlist {64,96,128,256} excludes, forcing a
// materialized fallback. Derived from MLX's sdpa_vector_2pass (MIT); the mask,
// sink and query-transposed paths are dropped (callers route only causal / full
// attention with a row-contiguous query). K and V are read in place via their
// head/seq strides so a strided KV-cache prefix needs no copy.
//
// Two passes: pass 1 splits the keys into `blocks` chunks, each chunk computing
// a partial online-softmax output + running max + running sum; pass 2 reduces
// the per-chunk partials into the final output. `do_causal` and `blocks` are
// Metal function constants so the key-stride loop specializes at pipeline
// build.

constant bool do_causal [[function_constant(0)]];
constant int blocks [[function_constant(1)]];
constant int gqa_splits [[function_constant(2)]];
constant bool gqa_has_sinks [[function_constant(3)]];
constant bool gqa_has_starts [[function_constant(4)]];
// Quantized KV operands (mlx affine wire, bits 8 / group 64): keys/values
// bind as packed uint32 words plus per-group scale/bias arrays, and the
// cooperative tile stage dequants into sK/sV -- everything downstream of
// the stage is unchanged. Compiled out when false.
constant bool gqa_kv_q8 [[function_constant(5)]];
constant bool gqa_write_lse [[function_constant(6)]];
// Cascade merge: a second partials set (the shared-prefix region, written by
// the fa row-tile pass in its folded [1, Hkv, B*gqa, splits2, D] layout)
// folds into the same online-softmax reduction as the primary set. Compiled
// out when false.
constant bool gqa_cascade [[function_constant(7)]];
// Page-gather decode: the key walk follows a per-(batch, kv-head) list of
// selected C-row pages (sparse top-k attention) instead of the contiguous
// [0, N) axis. Compiled out when false.
#include "mlx/backend/metal/kernels/kq_kvarn_params.h"
#include "mlx/backend/metal/kernels/kq_sdpa_pool_meta.h"

constant bool gqa_paged [[function_constant(8)]];
// KVarN-backed KV (kq_kvarn.h records + fp16 rotated stage): keys/values
// bind as record words with per-record strides, axes and stage bind alongside
// the folded meta block, and tile staging dequantizes in place. The bit widths
// are function constants so the extraction loops specialize per (k, v) pair;
// pipeline hashes must carry a "_kv<k><v>" token. Callers that never set
// these constants get the compiled-out default (defined-check below), so
// only the kvarn dispatch site binds the extra buffers. Heads wider than
// 128 store D/128 independent slice records per group: slice-minor within
// the group's codes (word offset s * 512 * bits) with one (scale, zp,
// other) axes triplet per slice (384 halves each), so slice offsets fold
// at pipeline build.
constant bool gqa_kv_kvarn_fc [[function_constant(9)]];
constant int kvarn_k_bits_fc [[function_constant(10)]];
constant int kvarn_v_bits_fc [[function_constant(11)]];
constant bool gqa_kv_kvarn =
    is_function_constant_defined(gqa_kv_kvarn_fc) ? gqa_kv_kvarn_fc : false;
constant int kvarn_k_bits =
    is_function_constant_defined(kvarn_k_bits_fc) ? kvarn_k_bits_fc : 6;
constant int kvarn_v_bits =
    is_function_constant_defined(kvarn_v_bits_fc) ? kvarn_v_bits_fc : 6;

// K/V batch strides (buffer 30 of kq_sdpa_vector_2pass_1), in the units of the
// head and seq strides. Rows address as b * batch + h * head, so a batch stride
// other than n_kv_heads * head (a transposed [B, S, H, D] view) reads the right
// rows. Mirrored in kquant_sdpa.cpp.
struct KQKvBatch {
  ulong k;
  ulong v;
};

// Per-row key ends: row b's keys run [row_start, ends[b]) with the scalar N as
// the capacity bound, so batched rows may differ in length without
// right-justification. With kvarn the region map derives per row from its end
// (rows seal at different times) and meta.tail_rows leaves the row's last keys
// to the caller's tail leg. Compiled out when undefined.
constant bool gqa_has_ends_fc [[function_constant(12)]];
constant bool gqa_has_ends =
    is_function_constant_defined(gqa_has_ends_fc) ? gqa_has_ends_fc : false;

// Key bounds of kq_sdpa_fa_verify_2pass_1 (buffers 4 and 5), set only by
// the fa_verify host path; other users of that kernel leave them undefined,
// which compiles them out.
constant bool verify_has_starts_fc [[function_constant(13)]];
constant bool verify_has_starts =
    is_function_constant_defined(verify_has_starts_fc) ? verify_has_starts_fc
                                                       : false;
constant bool verify_has_ends_fc [[function_constant(14)]];
constant bool verify_has_ends = is_function_constant_defined(verify_has_ends_fc)
    ? verify_has_ends_fc
    : false;
constant bool verify_has_window_fc [[function_constant(15)]];
constant bool verify_has_window =
    is_function_constant_defined(verify_has_window_fc) ? verify_has_window_fc
                                                       : false;
constant int verify_q_chunks_fc [[function_constant(16)]];
constant int verify_q_chunks =
    is_function_constant_defined(verify_q_chunks_fc) ? verify_q_chunks_fc : 1;

// KVarN tile staging shared by the decode and FA verify kernels. C divides
// 128 and every region bound is group-aligned or N itself, so a C-key tile
// reads exactly one region: stage rows (sink or live, fp16 [token][dim]) or
// one sealed record (kq_kvarn.h: K rows are dims x token columns, V rows
// are tokens x dim columns; LSB-first row bitstreams). Tiles land row-major
// [C][LDS] (LDS = D packed for the vector kernel, D + pad for the MMA
// kernels); rows at or past n_valid zero-fill so stale threadgroup data can
// never reach the accumulators. Heads wider than 128 address slice records
// (SL folds to single-record addressing at D == 128; the max keeps D < 128
// instantiations compiling, the host never dispatches kvarn on them).
//
// Both record loaders stage a unit's record words in registers and extract
// with fully unrolled loops: the bit widths are function constants, so
// every word index and shift folds at pipeline build (no dynamic register
// indexing, no 64-bit arithmetic). Axis values broadcast through
// simd_shuffle from one per-lane preload instead of per-element device
// loads. Record rows are always in-bounds memory, so validity applies at
// the store, keeping the simdgroup convergent for the shuffles. The unit
// loops advance by whole simdgroups (nt and the unit counts are multiples
// of 32), so every lane of a simdgroup runs the same trip count.
template <typename T, int C, int D, int LDS>
METAL_FUNC void kq_kvarn_stage_rows(
    threadgroup T* dst,
    const device half* rows, // the tile's first stage row, [token][D]
    int n_valid,
    int flat,
    int nt,
    int r_min = 0) {
  using T4 = metal::vec<T, 4>;
  constexpr int D4 = D / 4;
  for (int i = flat; i < C * D4; i += nt) {
    const int row = i / D4;
    const int col = i % D4;
    threadgroup T4* d4 = (threadgroup T4*)(dst + row * LDS);
    if (row >= r_min && row < n_valid) {
      const device half4* r = (const device half4*)(rows + (size_t)row * D);
      d4[col] = T4(float4(r[col]));
    } else {
      d4[col] = T4(T(0));
    }
  }
}

// V units: (32-dim segment, token row); with C == 32 a simdgroup covers one
// segment with row == lane, so the segment's other_axis slice lives in one
// register per lane (a simdgroup's units share one seg, flat being
// 32-aligned per simdgroup, so every lane preloads from the same slice
// triplet). A segment's start bit is word-aligned for every width and
// spans exactly kvarn_v_bits words.
template <typename T, int C, int D, int LDS>
METAL_FUNC void kq_kvarn_stage_v(
    threadgroup T* dst,
    const device uint32_t* vrec, // the tile's record words
    const device half* vax, // the record's axes (per-slice triplets)
    int c0, // the tile's first token column within the record
    int n_valid,
    int flat,
    int lane,
    int nt,
    int r_min = 0) {
  using T4 = metal::vec<T, 4>;
  constexpr int SL = D < KQ_KVARN_GROUP ? 1 : D / KQ_KVARN_GROUP;
  const uint vmask = (1u << kvarn_v_bits) - 1u;
  for (int u = flat; u < C * (D / 32); u += nt) {
    const int seg = u / C;
    const int row = u % C;
    const int sl = SL == 1 ? 0 : seg >> 2;
    const int sseg = SL == 1 ? seg : (seg & 3);
    threadgroup T4* d4 = (threadgroup T4*)(dst + row * LDS + seg * 32);
    const int vr = c0 + row;
    const device half* vaxs = vax + sl * KQ_KVARN_AXES_PER_SLICE;
    const device uint32_t* w = vrec +
        (size_t)sl * KQ_KVARN_SLICE_WORDS_PER_BIT * kvarn_v_bits +
        (size_t)vr * KQ_KVARN_ROW_WORDS_PER_BIT * kvarn_v_bits +
        (size_t)sseg * kvarn_v_bits;
    uint wreg[8];
#pragma unroll
    for (short t = 0; t < 8; t++) {
      wreg[t] = t < kvarn_v_bits ? w[t] : 0u;
    }
    const float other_l = float(vaxs[2 * KQ_KVARN_GROUP + sseg * 32 + lane]);
    const float vsc = float(vaxs[vr]);
    const float vzp = float(vaxs[KQ_KVARN_GROUP + vr]);
    const bool valid = row >= r_min && row < n_valid;
#pragma unroll
    for (short j4 = 0; j4 < 8; j4++) {
      float4 f;
#pragma unroll
      for (short jj = 0; jj < 4; jj++) {
        const int j = j4 * 4 + jj;
        const int bit = j * kvarn_v_bits;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint qv = wreg[wi] >> sh;
        if (sh + kvarn_v_bits > 32) {
          qv |= wreg[wi + 1] << (32 - sh);
        }
        const float other = C == 32
            ? simd_shuffle(other_l, ushort(j))
            : float(vaxs[2 * KQ_KVARN_GROUP + sseg * 32 + j]);
        f[jj] = (float(qv & vmask) * vsc + vzp) * other;
      }
      d4[j4] = valid ? T4(f) : T4(T(0));
    }
  }
}

// K units: one record dim-row each, extracting the tile's C token columns
// and scattering transposed into dst. The tile's C-wide other_axis slice
// broadcasts from one per-lane preload (lanes past C are never shuffled
// from; the clamp keeps their preload in bounds at C == 16). At C == 32
// (and even widths at C == 16) the segment start is word-aligned, so the
// extraction unrolls with compile-time shifts; the unaligned C == 16
// odd-width case falls back to device-indexed extraction.
template <typename T, int C, int D, int LDS>
METAL_FUNC void kq_kvarn_stage_k(
    threadgroup T* dst,
    const device uint32_t* krec,
    const device half* kax,
    int c0,
    int n_valid,
    int flat,
    int lane,
    int nt,
    int r_min = 0) {
  constexpr int SL = D < KQ_KVARN_GROUP ? 1 : D / KQ_KVARN_GROUP;
  const uint kmask = (1u << kvarn_k_bits) - 1u;
  const int kb0 = c0 * kvarn_k_bits;
  float otherk_sl[SL];
#pragma unroll
  for (short s2 = 0; s2 < SL; s2++) {
    otherk_sl[s2] = float(
        kax[s2 * KQ_KVARN_AXES_PER_SLICE + 2 * KQ_KVARN_GROUP +
            min(c0 + lane, KQ_KVARN_GROUP - 1)]);
  }
  for (int u = flat; u < D; u += nt) {
    const int sl = SL == 1 ? 0 : u >> KQ_KVARN_GROUP_SHIFT;
    const int ur = SL == 1 ? u : (u & (KQ_KVARN_GROUP - 1));
    const device uint32_t* w = krec +
        (size_t)sl * KQ_KVARN_SLICE_WORDS_PER_BIT * kvarn_k_bits +
        (size_t)ur * KQ_KVARN_ROW_WORDS_PER_BIT * kvarn_k_bits + (kb0 >> 5);
    const float ksc = float(kax[sl * KQ_KVARN_AXES_PER_SLICE + ur]);
    const float kzp =
        float(kax[sl * KQ_KVARN_AXES_PER_SLICE + KQ_KVARN_GROUP + ur]);
    // The slice index is simdgroup-uniform (32 consecutive dim rows never
    // straddle a slice), so shuffling from the selected preload is exact;
    // the unrolled ladder avoids dynamic register indexing.
    float otherk_l = otherk_sl[0];
#pragma unroll
    for (short s2 = 1; s2 < SL; s2++) {
      if (sl == s2) {
        otherk_l = otherk_sl[s2];
      }
    }
    if ((kb0 & 31) == 0) {
      uint wreg[8];
#pragma unroll
      for (short t = 0; t < 8; t++) {
        wreg[t] = t * 32 < C * kvarn_k_bits ? w[t] : 0u;
      }
#pragma unroll
      for (short j = 0; j < C; j++) {
        const int bit = j * kvarn_k_bits;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint qk = wreg[wi] >> sh;
        if (sh + kvarn_k_bits > 32) {
          qk |= wreg[wi + 1] << (32 - sh);
        }
        const float other = simd_shuffle(otherk_l, ushort(j));
        dst[j * LDS + u] = (j >= r_min && j < n_valid)
            ? T((float(qk & kmask) * ksc + kzp) * other)
            : T(0);
      }
    } else {
      int bit = kb0 & 31;
      for (int j = 0; j < C; j++) {
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint qk = w[wi] >> sh;
        if (sh + kvarn_k_bits > 32) {
          qk |= w[wi + 1] << (32 - sh);
        }
        bit += kvarn_k_bits;
        const float other = simd_shuffle(otherk_l, ushort(j));
        dst[j * LDS + u] = (j >= r_min && j < n_valid)
            ? T((float(qk & kmask) * ksc + kzp) * other)
            : T(0);
      }
    }
  }
}

// PT = pass-1 partial store type. float16 inputs use float: the
// un-normalized accumulator state can exceed the fp16 ceiling. bfloat16
// keeps 16-bit stores (range-safe) and the pre-fix bandwidth.
template <typename T, typename PT, int D, int V = D>
[[kernel]] void kq_sdpa_vector_2pass_1(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device PT* out [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant size_t& k_head_stride [[buffer(7)]],
    const constant size_t& k_seq_stride [[buffer(8)]],
    const constant size_t& v_head_stride [[buffer(9)]],
    const constant size_t& v_seq_stride [[buffer(10)]],
    const constant float& scale [[buffer(11)]],
    const constant KQKvBatch& kvb [[buffer(30)]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  typedef float U;

  thread U q[qk_per_thread];
  thread U o[v_per_thread] = {0};

  // One threadgroup per (kv-head, batch, kv-block); the GQA group + query seq
  // are the threadgroup y,z dims so they share each block's K/V read.
  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y;
  const int block_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int q_seq_len = tptg.z;
  const int q_seq_idx = tidtg.z;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * gqa_factor;
  const int q_batch_head_idx = batch_idx * num_q_heads + q_head_idx;
  const int o_offset = q_batch_head_idx * q_seq_len + q_seq_idx;

  queries += o_offset * D + simd_lid * qk_per_thread;
  keys += batch_idx * kvb.k + kv_head_idx * k_head_stride +
      block_idx * k_seq_stride + simd_lid * qk_per_thread;
  values += batch_idx * kvb.v + kv_head_idx * v_head_stride +
      block_idx * v_seq_stride + simd_lid * v_per_thread;
  out += o_offset * blocks * V + block_idx * V + simd_lid * v_per_thread;
  sums += o_offset * blocks + block_idx;
  maxs += o_offset * blocks + block_idx;

  for (int i = 0; i < qk_per_thread; i++) {
    q[i] = static_cast<U>(scale) * queries[i];
  }

  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;

  for (int i = block_idx; i < N; i += blocks) {
    bool use_key = true;
    if (do_causal) {
      use_key = i <= (N - q_seq_len + int(q_seq_idx));
    }
    if (use_key) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += q[j] * static_cast<U>(keys[j]);
      }
      score = simd_sum(score);
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * static_cast<U>(values[j]);
      }
    }
    keys += blocks * int(k_seq_stride);
    values += blocks * int(v_seq_stride);
  }

  if (simd_lid == 0) {
    sums[0] = sum_exp_score;
    maxs[0] = max_score;
  }
  for (int i = 0; i < v_per_thread; i++) {
    out[i] = static_cast<PT>(o[i]);
  }
}

template <typename T, typename PT, int D>
[[kernel]] void kq_sdpa_vector_2pass_2(
    const device PT* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;
  typedef float U;

  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];

  const int head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int q_offset = head_idx * tpg.y + q_seq_idx;
  partials += q_offset * blocks * D + simd_gid * D + simd_lid * elem_per_thread;
  sums += q_offset * blocks;
  maxs += q_offset * blocks;
  out += q_offset * D + simd_gid * elem_per_thread;

  U sum_exp_score = 0;
  U max_score = Limits<U>::finite_min;

  for (int b = 0; b < blocks / BN; ++b) {
    max_score = max(max_score, maxs[simd_lid + BN * b]);
  }
  max_score = simd_max(max_score);

  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sums[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs[simd_gid] - max_score);
    for (int i = 0; i < elem_per_thread; i++) {
      o[i] += factor * static_cast<U>(partials[i]);
    }
    maxs += BN;
    sums += BN;
    partials += BN * D;
  }

  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      out[i] = static_cast<T>(o[i]);
    }
  }
}

// Decode-time (qL == 1) GQA attention for head dims whose stock vector path
// leaves bandwidth on the table at long KV. Differs from kq_sdpa_vector_2pass
// in three ways: the key axis is split into `gqa_splits` CONTIGUOUS chunks
// (few, coarse partials; merge cost stays constant with depth); each chunk is
// streamed through threadgroup-staged K/V tiles shared by the whole GQA group
// (device reads KV once per kv-head instead of once per q-head); and scores
// run NE keys in flight per simdgroup with a log2(32/NE)-step lane reduction
// instead of a full simd_sum per key. Optional per-q-head attention sinks
// (an extra softmax logit with no value row) fold into the pass-2 denominator.
// Partials are float32.
//
// Pass-1 threadgroup: (32, gqa_factor, ceil(q_len / QPS)); one simdgroup per
// q-head x QPS-query group. Grid: (n_kv_heads, B, gqa_splits). q_len is 1 at
// decode and 2..4 at speculative-verify width: every simdgroup of the group
// shares each staged K/V tile, so device KV traffic stays one sweep per
// kv-head regardless of query count. QPS is the compile-time query count per
// simdgroup: each staged element is read from threadgroup memory once and
// dotted against QPS query slices, dividing the threadgroup-memory traffic
// (the qL>1 bottleneck) by QPS at a cost of QPS query/output register sets
// (QPS=2 at D=512 is ~140 floats/thread; QPS=4 spills). Verify queries are
// the sequence's trailing positions, causally clamped
// (key <= N - q_len + query index). Requires gqa_factor * ceil(q_len / QPS)
// <= 32 (1024-thread threadgroup) and gqa_splits <= 128 (pass-2 scratch).
// With gqa_has_ends the row's own end replaces N in the clamp and in the
// walk bound, and N is only the capacity every row fits in.

template <typename T, int D, int C = 32, int NE = 4, int QPS = 1>
[[kernel]] void kq_sdpa_gqa_2pass_1(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* starts [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const device int* pages [[buffer(6)]],
    const constant KQSdpaGqaMeta& meta [[buffer(7)]],
    const device int32_t* table [[buffer(8)]],
    const device int32_t* params [[buffer(9)]],
    const constant KQPoolSDPAMeta& pm [[buffer(10)]],
    const device uint8_t* aux0 [[buffer(11)]],
    const device uint8_t* aux1 [[buffer(12)]],
    const device uint8_t* aux2 [[buffer(13)]],
    const device uint8_t* aux3 [[buffer(14)]],
    const device uint8_t* s0 [[buffer(15)]],
    const device uint8_t* s1 [[buffer(16)]],
    const device uint8_t* s2 [[buffer(17)]],
    const device uint8_t* s3 [[buffer(18)]],
    const device uint8_t* s4 [[buffer(19)]],
    const device uint8_t* s5 [[buffer(20)]],
    const device uint8_t* s6 [[buffer(21)]],
    const device uint8_t* s7 [[buffer(22)]],
    const device uint8_t* s8 [[buffer(23)]],
    const device uint8_t* s9 [[buffer(24)]],
    const device uint8_t* s10 [[buffer(25)]],
    const device uint8_t* s11 [[buffer(26)]],
    const device uint8_t* s12 [[buffer(27)]],
    const device uint8_t* s13 [[buffer(28)]],
    const device uint8_t* s14 [[buffer(29)]],
    const device uint8_t* s15 [[buffer(30)]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr int D4 = D / 4;
  constexpr int NL = 32 / NE; // lanes per in-flight key
  constexpr int DP4 = D4 / NL; // float4s per lane per key row
  using T4 = metal::vec<T, 4>;

  threadgroup T4 sK[C * D4];
  threadgroup T4 sV[C * D4];

  const int N = meta.N;
  const int q_len = meta.q_len;
  const int n_pages = meta.n_pages;
  const float scale = meta.scale;
  const size_t k_head_stride = size_t(meta.k_head_stride);
  const size_t k_seq_stride = size_t(meta.k_seq_stride);
  const size_t v_head_stride = size_t(meta.v_head_stride);
  const size_t v_seq_stride = size_t(meta.v_seq_stride);
  const size_t ks_head_stride = size_t(meta.ks_head_stride);
  const size_t ks_seq_stride = size_t(meta.ks_seq_stride);
  const size_t vs_head_stride = size_t(meta.vs_head_stride);
  const size_t vs_seq_stride = size_t(meta.vs_seq_stride);

  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device T* k_scales = reinterpret_cast<const device T*>(aux0);
  const device T* k_biases = reinterpret_cast<const device T*>(aux1);
  const device T* v_scales = reinterpret_cast<const device T*>(aux2);
  const device T* v_biases = reinterpret_cast<const device T*>(aux3);
  const device half* kvarn_axes_k = reinterpret_cast<const device half*>(aux0);
  const device half* kvarn_axes_v = reinterpret_cast<const device half*>(aux1);
  const device half* kvarn_stage_k = reinterpret_cast<const device half*>(aux2);
  const device half* kvarn_stage_v = reinterpret_cast<const device half*>(aux3);

  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y;
  const int split_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int nq = q_len; // runtime query count (tptg.z * QPS >= nq)
  const int qz0 = tidtg.z * QPS; // first query of this simdgroup
  const int lane = tidtg.x;
  const int tx = lane % NL;
  const int ty = lane / NL;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * gqa_factor;
  const int q_batch_head_idx = batch_idx * num_q_heads + q_head_idx;

  // Contiguous, C-aligned chunk of the key axis for this threadgroup.
  const int64_t chunk = ((int64_t(N) + int64_t(gqa_splits) * int64_t(C) - 1) /
                         (int64_t(gqa_splits) * int64_t(C))) *
      int64_t(C);
  const int64_t k0 = int64_t(split_idx) * chunk;

  // Per-row key start (left-padded batched KV cache): row batch_idx attends
  // keys [row_start, N). Whole tiles below the start are skipped outright --
  // the pad region's bytes are never staged -- and a partially padded tile
  // masks per key below. A chunk entirely below the start writes an empty
  // partial (max finite_min, sum 0), which pass 2 merges at zero weight.
  int row_start = 0;
  int64_t kt0 = k0;
  if (gqa_has_starts) {
    row_start = max(0, starts[batch_idx]);
    kt0 = metal::max(k0, int64_t((row_start / C) * C));
  }

  // Per-row key end (ragged batched KV cache): row batch_idx's keys run
  // [row_start, row_end) with N the capacity bound, so rows need not share
  // a watermark. In pool_mode, ends[batch_idx] (when gqa_has_ends) or
  // params[pm.len_slot + batch_idx] sets row_end, and table reads are
  // bounded by p < ceil(row_end / P).
  int row_end = N;
  int body_end = N;
  int sink_rows = meta.sink_rows;
  int n_rec_keys = meta.n_rec_keys;
  const int32_t pool_trow = pool_mode ? params[pm.row_slot + batch_idx] : 0;
  bool row_len_oob = false;
  if (pool_mode) {
    const int32_t raw_end =
        gqa_has_ends ? ends[batch_idx] : params[pm.len_slot + batch_idx];
    const int64_t cap_tok = gqa_kv_kvarn
        ? (int64_t(meta.live_row0) +
           int64_t(pm.table_cols) * pm.pool_page_rows + (KQ_KVARN_GROUP - 1))
        : (int64_t(pm.table_cols) * pm.pool_page_rows);
    const int64_t max_tok = metal::min(int64_t(N), cap_tok);
    row_len_oob = pool_trow < 0 || pool_trow >= pm.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    row_end = row_len_oob ? 0 : int(raw_end);
    body_end = max(0, row_end - (gqa_kv_kvarn ? meta.tail_rows : 0));
    if (gqa_kv_kvarn) {
      sink_rows = min(row_end, meta.live_row0);
      n_rec_keys =
          max(0, (row_end - meta.live_row0) / KQ_KVARN_GROUP) * KQ_KVARN_GROUP;
    }
  } else if (gqa_has_ends) {
    row_end = clamp(ends[batch_idx], 0, N);
    body_end = max(row_start, row_end - (gqa_kv_kvarn ? meta.tail_rows : 0));
    if (gqa_kv_kvarn) {
      sink_rows = min(row_end, meta.live_row0);
      n_rec_keys =
          max(0, (row_end - meta.live_row0) / KQ_KVARN_GROUP) * KQ_KVARN_GROUP;
    }
  }
  const int64_t k1 = metal::min(k0 + chunk, int64_t(body_end));
  const int32_t pool_max_pages = pool_mode
      ? int32_t(
            (int64_t(gqa_kv_kvarn ? n_rec_keys : row_end) + pm.pool_page_rows -
             1) /
            pm.pool_page_rows)
      : 0;

  // With gqa_kv_q8 the k/v buffers hold packed uint32 wire and the strides
  // arrive in WORDS (D/4 per row); otherwise they hold T elements. The
  // scale, axes and stage operands are batch-contiguous (host-checked).
  const size_t k_bh = batch_idx * size_t(meta.k_batch_stride) +
      (size_t)kv_head_idx * k_head_stride;
  const size_t v_bh = batch_idx * size_t(meta.v_batch_stride) +
      (size_t)kv_head_idx * v_head_stride;
  const device T* kbase = keys + k_bh;
  const device T* vbase = values + v_bh;
  const size_t kv_hb = (size_t)(batch_idx * num_kv_heads + kv_head_idx);
  const device uint32_t* kwbase = (const device uint32_t*)keys + k_bh;
  const device uint32_t* vwbase = (const device uint32_t*)values + v_bh;
  const device T* ksb = k_scales + kv_hb * ks_head_stride;
  const device T* kbb = k_biases + kv_hb * ks_head_stride;
  const device T* vsb = v_scales + kv_hb * vs_head_stride;
  const device T* vbb = v_biases + kv_hb * vs_head_stride;

  // Pre-scaled query slices for this lane's key-row columns
  // ([B, Hq, q_len, D], row-contiguous). A simdgroup past the runtime query
  // count (odd q_len at QPS=2) zero-fills; its lanes compute but never write.
  const device T4* q4 =
      (const device T4*)(queries + ((size_t)q_batch_head_idx * nq + qz0) * D);
  float4 qf[QPS][DP4];
  int lim[QPS]; // highest key each query may attend (its causal position)
  const bool full_vis = gqa_kv_kvarn && meta.full_vis != 0;
  for (short p = 0; p < QPS; p++) {
    const bool active = qz0 + p < nq;
    for (short ii = 0; ii < DP4; ii++) {
      qf[p][ii] = active ? scale * float4(q4[(size_t)p * D4 + ii * NL + tx])
                         : float4(0);
    }
    lim[p] = active ? (full_vis ? row_end - 1 : row_end - nq + qz0 + p) : -1;
  }

  float max_score[QPS];
  float sum_exp_score[QPS];
  float4 lo[QPS][DP4];
  bool saw_bad_page[QPS];
  for (short p = 0; p < QPS; p++) {
    max_score[p] = Limits<float>::finite_min;
    sum_exp_score[p] = 0;
    saw_bad_page[p] = pool_mode && row_len_oob;
    for (short ii = 0; ii < DP4; ii++) {
      lo[p][ii] = 0;
    }
  }

  const int flat = (tidtg.z * gqa_factor + tidtg.y) * 32 + lane;
  const int n_threads = 32 * gqa_factor * tptg.z;

  // Tile walk: contiguous chunks of the key axis, or (paged) this
  // threadgroup's slice of the selected-page list. A page tile's tail
  // guard is row_end (N in contiguous mode).
  int64_t t0 = kt0 / C;
  int64_t t1 = (k1 + C - 1) / C;
  const device int* prow = pages;
  if (gqa_paged) {
    const int pchunk = (n_pages + gqa_splits - 1) / gqa_splits;
    t0 = int64_t(split_idx) * int64_t(pchunk);
    t1 = metal::min(t0 + pchunk, int64_t(n_pages));
    prow = pages + (size_t)(batch_idx * num_kv_heads + kv_head_idx) * n_pages;
  }
  const int kend = gqa_paged ? row_end : int(k1);

  int32_t cur_pool_page = -1;
  bool pool_page_ok = false;
  const device T* k_page_base = nullptr;
  const device T* v_page_base = nullptr;
  const device uint32_t* kw_page_base = nullptr;
  const device T* ks_page_base = nullptr;
  const device T* kb_page_base = nullptr;
  const device uint32_t* vw_page_base = nullptr;
  const device T* vs_page_base = nullptr;
  const device T* vb_page_base = nullptr;
  const device uint32_t* krec_page_base = nullptr;
  const device half* kax_page_base = nullptr;
  const device uint32_t* vrec_page_base = nullptr;
  const device half* vax_page_base = nullptr;
  const int kvarn_rec_end = sink_rows + n_rec_keys;

  for (int64_t t = t0; t < t1; t++) {
    const int64_t kt64 =
        gqa_paged ? int64_t(prow[t]) * int64_t(C) : t * int64_t(C);
    const bool tile_in_range = kt64 >= 0 && kt64 < int64_t(kend);
    const int kt = tile_in_range ? int(kt64) : kend;
    int row_in_page0 = 0;
    if (pool_mode && tile_in_range) {
      if (gqa_kv_kvarn) {
        if (kt >= sink_rows && kt < kvarn_rec_end) {
          const int32_t rec = (kt - sink_rows) >> KQ_KVARN_GROUP_SHIFT;
          if (rec != cur_pool_page) {
            cur_pool_page = rec;
            pool_page_ok = kq_pool_rec_ptrs_kvarn<D>(
                table,
                pm,
                pool_trow,
                rec,
                pool_max_pages,
                kv_head_idx,
                kvarn_k_bits,
                kvarn_v_bits,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15,
                krec_page_base,
                kax_page_base,
                vrec_page_base,
                vax_page_base);
          }
          if (!pool_page_ok) {
            const int tile_lo = gqa_has_starts ? max(kt, row_start) : kt;
            const int tile_end =
                int(metal::min(int64_t(kt) + C, int64_t(kend)) - 1);
            for (short qp = 0; qp < QPS; qp++) {
              if (tile_lo <= min(tile_end, lim[qp])) {
                saw_bad_page[qp] = true;
              }
            }
            continue;
          }
        }
      } else {
        const int32_t p = kt / pm.pool_page_rows;
        row_in_page0 = kt - p * pm.pool_page_rows;
        if (p != cur_pool_page) {
          cur_pool_page = p;
          if (gqa_kv_q8) {
            pool_page_ok = kq_pool_page_ptrs_q8<T, D>(
                table,
                pm,
                pool_trow,
                p,
                pool_max_pages,
                kv_head_idx,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15,
                kw_page_base,
                ks_page_base,
                kb_page_base,
                vw_page_base,
                vs_page_base,
                vb_page_base);
          } else {
            pool_page_ok = kq_pool_page_ptrs<T, D>(
                table,
                pm,
                pool_trow,
                p,
                pool_max_pages,
                kv_head_idx,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15,
                k_page_base,
                v_page_base);
          }
        }
        if (!pool_page_ok) {
          const int tile_lo = gqa_has_starts ? max(kt, row_start) : kt;
          const int tile_end =
              int(metal::min(int64_t(kt) + C, int64_t(kend)) - 1);
          for (short qp = 0; qp < QPS; qp++) {
            if (tile_lo <= min(tile_end, lim[qp])) {
              saw_bad_page[qp] = true;
            }
          }
          continue;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Cooperative tile load; zero-fill the tail so stale threadgroup data
    // can never reach the accumulators. The q8 path works in uint4 units
    // (16 codes): one vectorized wire load and ONE scale/bias pair per
    // unit -- 16 consecutive elements never straddle a 64-element group --
    // instead of per-word scalar traffic, which measured ~40% below the
    // fp16 kernel's bandwidth.
    if (pool_mode && gqa_kv_kvarn) {
      threadgroup T* sKh = (threadgroup T*)sK;
      threadgroup T* sVh = (threadgroup T*)sV;
      const int n_valid = kend - kt;
      const int r_min = gqa_has_starts ? max(0, row_start - kt) : 0;
      if (kt < sink_rows || kt >= kvarn_rec_end) {
        const int srow0 =
            kt < sink_rows ? kt : meta.live_row0 + (kt - kvarn_rec_end);
        kq_kvarn_stage_rows<T, C, D, D>(
            sKh,
            kvarn_stage_k + kv_hb * size_t(meta.stage_k_head) +
                (size_t)srow0 * D,
            n_valid,
            flat,
            n_threads,
            r_min);
        kq_kvarn_stage_rows<T, C, D, D>(
            sVh,
            kvarn_stage_v + kv_hb * size_t(meta.stage_v_head) +
                (size_t)srow0 * D,
            n_valid,
            flat,
            n_threads,
            r_min);
      } else {
        const int c0 = (kt - sink_rows) & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_v<T, C, D, D>(
            sVh,
            vrec_page_base,
            vax_page_base,
            c0,
            n_valid,
            flat,
            lane,
            n_threads,
            r_min);
        kq_kvarn_stage_k<T, C, D, D>(
            sKh,
            krec_page_base,
            kax_page_base,
            c0,
            n_valid,
            flat,
            lane,
            n_threads,
            r_min);
      }
    } else if (pool_mode && gqa_kv_q8) {
      constexpr int DU = D / 16; // uint4 units per row
      constexpr size_t W_WORDS = D < 4 ? 1 : size_t(D / 4);
      constexpr size_t SC_STRIDE = D < 64 ? 1 : size_t(D / 64);
      for (int u = flat; u < C * DU; u += n_threads) {
        const int row = u / DU;
        const int c16 = u % DU;
        const int kg = kt + row;
        const int i = row * D4 + c16 * 4;
        if (tile_in_range && kg < kend &&
            (!gqa_has_starts || kg >= row_start)) {
          const size_t pr = size_t(row_in_page0 + row);
          const uint4 kw =
              ((const device uint4*)(kw_page_base + pr * W_WORDS))[c16];
          const uint4 vw =
              ((const device uint4*)(vw_page_base + pr * W_WORDS))[c16];
          const size_t gs = (c16 * 16) / 64;
          const float ksc = float(ks_page_base[pr * SC_STRIDE + gs]);
          const float kbi = float(kb_page_base[pr * SC_STRIDE + gs]);
          const float vsc = float(vs_page_base[pr * SC_STRIDE + gs]);
          const float vbi = float(vb_page_base[pr * SC_STRIDE + gs]);
#pragma unroll
          for (short w = 0; w < 4; w++) {
            const uint32_t kx = w == 0 ? kw.x
                : w == 1               ? kw.y
                : w == 2               ? kw.z
                                       : kw.w;
            const uint32_t vx = w == 0 ? vw.x
                : w == 1               ? vw.y
                : w == 2               ? vw.z
                                       : vw.w;
            const float4 kq4 = float4(
                float(kx & 0xff),
                float((kx >> 8) & 0xff),
                float((kx >> 16) & 0xff),
                float(kx >> 24));
            const float4 vq4 = float4(
                float(vx & 0xff),
                float((vx >> 8) & 0xff),
                float((vx >> 16) & 0xff),
                float(vx >> 24));
            sK[i + w] = T4(kq4 * ksc + kbi);
            sV[i + w] = T4(vq4 * vsc + vbi);
          }
        } else {
#pragma unroll
          for (short w = 0; w < 4; w++) {
            sK[i + w] = T4(T(0));
            sV[i + w] = T4(T(0));
          }
        }
      }
    } else if (pool_mode) {
      for (int i = flat; i < C * D4; i += n_threads) {
        const int row = i / D4;
        const int col = i % D4;
        const int kg = kt + row;
        if (tile_in_range && kg < kend &&
            (!gqa_has_starts || kg >= row_start)) {
          const size_t roff = size_t(row_in_page0 + row) * D;
          sK[i] = ((const device T4*)(k_page_base + roff))[col];
          sV[i] = ((const device T4*)(v_page_base + roff))[col];
        } else {
          sK[i] = T4(T(0));
          sV[i] = T4(T(0));
        }
      }
    } else if (gqa_kv_kvarn) {
      threadgroup T* sKh = (threadgroup T*)sK;
      threadgroup T* sVh = (threadgroup T*)sV;
      const int rec_end = sink_rows + n_rec_keys;
      const int n_valid = kend - kt;
      const int r_min = gqa_has_starts ? max(0, row_start - kt) : 0;
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 = kt < sink_rows ? kt : meta.live_row0 + (kt - rec_end);
        kq_kvarn_stage_rows<T, C, D, D>(
            sKh,
            kvarn_stage_k + kv_hb * size_t(meta.stage_k_head) +
                (size_t)srow0 * D,
            n_valid,
            flat,
            n_threads,
            r_min);
        kq_kvarn_stage_rows<T, C, D, D>(
            sVh,
            kvarn_stage_v + kv_hb * size_t(meta.stage_v_head) +
                (size_t)srow0 * D,
            n_valid,
            flat,
            n_threads,
            r_min);
      } else {
        const int rk = kt - sink_rows;
        const int rec = rk >> KQ_KVARN_GROUP_SHIFT; // sealed group index
        const int c0 = rk & (KQ_KVARN_GROUP - 1); // first token column
        kq_kvarn_stage_v<T, C, D, D>(
            sVh,
            vwbase + (size_t)rec * v_seq_stride,
            kvarn_axes_v + kv_hb * vs_head_stride + (size_t)rec * vs_seq_stride,
            c0,
            n_valid,
            flat,
            lane,
            n_threads,
            r_min);
        kq_kvarn_stage_k<T, C, D, D>(
            sKh,
            kwbase + (size_t)rec * k_seq_stride,
            kvarn_axes_k + kv_hb * ks_head_stride + (size_t)rec * ks_seq_stride,
            c0,
            n_valid,
            flat,
            lane,
            n_threads,
            r_min);
      }
    } else if (gqa_kv_q8) {
      constexpr int DU = D / 16; // uint4 units per row
      for (int u = flat; u < C * DU; u += n_threads) {
        const int row = u / DU;
        const int c16 = u % DU;
        const int kg = kt + row;
        const int i = row * D4 + c16 * 4;
        if (kg < kend) {
          const uint4 kw =
              ((const device uint4*)(kwbase + (size_t)kg * k_seq_stride))[c16];
          const uint4 vw =
              ((const device uint4*)(vwbase + (size_t)kg * v_seq_stride))[c16];
          const size_t gs = (c16 * 16) / 64;
          const float ksc = float(ksb[(size_t)kg * ks_seq_stride + gs]);
          const float kbi = float(kbb[(size_t)kg * ks_seq_stride + gs]);
          const float vsc = float(vsb[(size_t)kg * vs_seq_stride + gs]);
          const float vbi = float(vbb[(size_t)kg * vs_seq_stride + gs]);
#pragma unroll
          for (short w = 0; w < 4; w++) {
            const uint32_t kx = w == 0 ? kw.x
                : w == 1               ? kw.y
                : w == 2               ? kw.z
                                       : kw.w;
            const uint32_t vx = w == 0 ? vw.x
                : w == 1               ? vw.y
                : w == 2               ? vw.z
                                       : vw.w;
            const float4 kq4 = float4(
                float(kx & 0xff),
                float((kx >> 8) & 0xff),
                float((kx >> 16) & 0xff),
                float(kx >> 24));
            const float4 vq4 = float4(
                float(vx & 0xff),
                float((vx >> 8) & 0xff),
                float((vx >> 16) & 0xff),
                float(vx >> 24));
            sK[i + w] = T4(kq4 * ksc + kbi);
            sV[i + w] = T4(vq4 * vsc + vbi);
          }
        } else {
#pragma unroll
          for (short w = 0; w < 4; w++) {
            sK[i + w] = T4(T(0));
            sV[i + w] = T4(T(0));
          }
        }
      }
    } else {
      for (int i = flat; i < C * D4; i += n_threads) {
        const int row = i / D4;
        const int col = i % D4;
        const int kg = kt + row;
        if (kg < kend) {
          sK[i] = ((const device T4*)(kbase + (size_t)kg * k_seq_stride))[col];
          sV[i] = ((const device T4*)(vbase + (size_t)kg * v_seq_stride))[col];
        } else {
          sK[i] = T4(T(0));
          sV[i] = T4(T(0));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scores: NE keys in flight, NL lanes per key, then reduce + broadcast.
    // Each staged element is read once and dotted against all QPS queries.
    float mqk[QPS][C / NE];
    float m_tile[QPS];
    for (short p = 0; p < QPS; p++) {
      m_tile[p] = Limits<float>::finite_min;
    }
    for (short cc = 0; cc < C / NE; cc++) {
      float s[QPS];
      for (short p = 0; p < QPS; p++) {
        s[p] = 0;
      }
      for (short ii = 0; ii < DP4; ii++) {
        const float4 kk = float4(sK[(cc * NE + ty) * D4 + ii * NL + tx]);
        for (short p = 0; p < QPS; p++) {
          s[p] += dot(kk, qf[p][ii]);
        }
      }
      const int kg = kt + cc * NE + ty;
      for (short p = 0; p < QPS; p++) {
        for (short off = NL / 2; off > 0; off >>= 1) {
          s[p] += simd_shuffle_down(s[p], off);
        }
        s[p] = simd_shuffle(s[p], NL * ty);
        const bool valid = kg >= 0 && kg < kend && kg <= lim[p] &&
            (!gqa_has_starts || kg >= row_start);
        mqk[p][cc] = valid ? s[p] : Limits<float>::finite_min;
        m_tile[p] = max(m_tile[p], mqk[p][cc]);
      }
    }

    // Online softmax per query; each lane sums its ty-group's keys, so the
    // simd_sum counts every key NL times. A tile with no valid key is
    // skipped outright: with the running max still finite_min,
    // exp(finite_min - finite_min) == 1 would poison the sum (happens past
    // a query's causal limit at verify width, or below row_start on a
    // left-padded row).
    float vs[QPS][C / NE];
    for (short p = 0; p < QPS; p++) {
      m_tile[p] = simd_max(m_tile[p]);
      if (m_tile[p] > Limits<float>::finite_min) {
        const float new_max = max(max_score[p], m_tile[p]);
        const float factor = fast::exp(max_score[p] - new_max);
        float vsum = 0;
        for (short cc = 0; cc < C / NE; cc++) {
          vs[p][cc] = fast::exp(mqk[p][cc] - new_max);
          vsum += vs[p][cc];
        }
        sum_exp_score[p] =
            sum_exp_score[p] * factor + simd_sum(vsum) * (1.0f / NL);
        max_score[p] = new_max;
        for (short ii = 0; ii < DP4; ii++) {
          lo[p][ii] *= factor;
        }
      } else {
        for (short cc = 0; cc < C / NE; cc++) {
          vs[p][cc] = 0;
        }
      }
    }

    for (short cc = 0; cc < C / NE; cc++) {
      for (short ii = 0; ii < DP4; ii++) {
        const float4 vv = float4(sV[(cc * NE + ty) * D4 + ii * NL + tx]);
        for (short p = 0; p < QPS; p++) {
          lo[p][ii] += vv * vs[p][cc];
        }
      }
    }
  }

  // Cross-ty reduction of the deferred output accumulators; the ty == 0 lane
  // group holds the chunk totals.
  for (short p = 0; p < QPS; p++) {
    if (qz0 + p >= nq) {
      continue;
    }
    for (short ii = 0; ii < DP4; ii++) {
      for (short off = (NE / 2) * NL; off >= NL; off >>= 1) {
        lo[p][ii][0] += simd_shuffle_down(lo[p][ii][0], off);
        lo[p][ii][1] += simd_shuffle_down(lo[p][ii][1], off);
        lo[p][ii][2] += simd_shuffle_down(lo[p][ii][2], off);
        lo[p][ii][3] += simd_shuffle_down(lo[p][ii][3], off);
      }
    }

    const size_t po =
        (((size_t)q_batch_head_idx * nq + qz0 + p) * gqa_splits + split_idx);
    const float nanf = as_type<float>(0x7fc00000u);
    const bool bad = pool_mode && saw_bad_page[p];
    if (ty == 0) {
      device float4* out4 = (device float4*)(out + po * D);
      for (short ii = 0; ii < DP4; ii++) {
        out4[ii * NL + tx] = bad ? float4(nanf) : lo[p][ii];
      }
    }
    if (lane == 0) {
      sums[po] = bad ? nanf : sum_exp_score[p];
      maxs[po] = bad ? nanf : max_score[p];
    }
  }
}

#include "mlx/backend/metal/kernels/kq_sdpa_rows_meta.h"

// Pass 1 of sdpa_paged_rows. Grid (n_kv_heads, B * q_len, gqa_splits), one
// threadgroup of (32, gqa_factor, 1) per (kv head, query, split): the
// query's page list is cut into gqa_splits runs, and each threadgroup walks
// its run in staged tiles of C key rows (C / PR pages of PR rows) shared by
// the GQA group, as kq_sdpa_gqa_2pass_1 does. Queries share no tile, so the
// work per query is a decode step's and the grid grows with the query
// count. A negative page is skipped; query l attends keys below ends[l].
// With tail_page each list has one more page, ends[l] / PR: the partial
// page the query's end falls in, so the caller appends nothing. A page is
// counted once however often it is listed, as in the shared-tile forms: a
// page listed before is skipped, and the tail page is the list's last
// entry for this, the same call as listing it. The first tile of each split
// searches each of its pages, the tail page too when it lands there. Past
// that tile a page in the list's ascending prefix needs no search, and the
// tail page after a list that is ascending to its end takes a binary search.
// Partials are [B, Hq, q_len, gqa_splits, D] float32, merged by
// kq_sdpa_gqa_2pass_2.
template <typename T, int D, int C, int PR, int NE = 4>
[[kernel]] void kq_sdpa_paged_rows_1(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* pages [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const constant KQPagedRowsMeta& pm [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pool_meta [[buffer(9)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12)]],
    const device uint8_t* s3 [[buffer(13)]],
    const device uint8_t* s4 [[buffer(14)]],
    const device uint8_t* s5 [[buffer(15)]],
    const device uint8_t* s6 [[buffer(16)]],
    const device uint8_t* s7 [[buffer(17)]],
    const device uint8_t* s8 [[buffer(18)]],
    const device uint8_t* s9 [[buffer(19)]],
    const device uint8_t* s10 [[buffer(20)]],
    const device uint8_t* s11 [[buffer(21)]],
    const device uint8_t* s12 [[buffer(22)]],
    const device uint8_t* s13 [[buffer(23)]],
    const device uint8_t* s14 [[buffer(24)]],
    const device uint8_t* s15 [[buffer(25)]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr int D4 = D / 4;
  constexpr int NL = 32 / NE; // lanes per in-flight key
  constexpr int DP4 = D4 / NL; // float4s per lane per key row
  constexpr int PPT = C / PR; // pages per staged tile
  using T4 = metal::vec<T, 4>;

  threadgroup T4 sK[C * D4];
  threadgroup T4 sV[C * D4];
  // Per page slot of a tile, in two buffers by tile parity: the tile index
  // when the slot's page was listed before (the slot is skipped). And the
  // first list position past the list's ascending prefix.
  threadgroup atomic_int sdup[2 * PPT];
  threadgroup atomic_int sfd[1];

  const int kv_head_idx = tid.x;
  const int nq = pm.q_len;
  const int batch_idx = tid.y / nq;
  const int query_idx = tid.y % nq;
  const int split_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int lane = tidtg.x;
  const int tx = lane % NL;
  const int ty = lane / NL;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * gqa_factor;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const size_t qrow =
      (size_t)(batch_idx * num_q_heads + q_head_idx) * nq + query_idx;
  const int N = pm.N;
  const int n_pages = pm.n_pages;
  const int base_len = pm.base_len;

  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device T* keys_tail = reinterpret_cast<const device T*>(s2);
  const device T* values_tail = reinterpret_cast<const device T*>(s3);

  const device T* kbase =
      keys + batch_idx * pm.k_batch + (size_t)kv_head_idx * pm.k_head;
  const device T* vbase =
      values + batch_idx * pm.v_batch + (size_t)kv_head_idx * pm.v_head;
  const device T* ktail =
      keys_tail + batch_idx * pm.kt_batch + (size_t)kv_head_idx * pm.kt_head;
  const device T* vtail =
      values_tail + batch_idx * pm.vt_batch + (size_t)kv_head_idx * pm.vt_head;
  const device int* prow = pages +
      ((size_t)(batch_idx * pm.page_heads +
                (pm.page_heads > 1 ? kv_head_idx : 0)) *
           nq +
       query_idx) *
          n_pages;

  // Pre-scaled query slices for this lane's key-row columns.
  const device T4* q4 = (const device T4*)(queries + qrow * D);
  float4 qf[DP4];
  for (short ii = 0; ii < DP4; ii++) {
    qf[ii] = pm.scale * float4(q4[ii * NL + tx]);
  }
  // Highest key the query may attend.
  int end = 0;
  bool saw_bad_page = false;
  int32_t trow = 0;
  int32_t max_pages = 0;
  if (pool_mode) {
    trow = params[pool_meta.row_slot + batch_idx];
    const int32_t raw_end = pm.has_ends
        ? ends[batch_idx * nq + query_idx]
        : params[pool_meta.len_slot + batch_idx];
    const int64_t max_tok = metal::min(
        int64_t(N), int64_t(pool_meta.table_cols) * pool_meta.pool_page_rows);
    const bool row_len_oob = trow < 0 || trow >= pool_meta.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    saw_bad_page = row_len_oob;
    end = row_len_oob ? 0 : int(raw_end);
    max_pages = end > 0 ? ((end - 1) / pool_meta.pool_page_rows + 1) : 0;
  } else {
    end = ends[batch_idx * nq + query_idx];
  }
  const int lim = min(end, N) - 1;
  const int n_all = n_pages + pm.tail_page;
  const int tail_pg = end / PR;
  // Pages at or past NP hold no key below N (and their first row would
  // not fit an int).
  const int NP = N > 0 ? ((N - 1) / PR + 1) : 0;

  float max_score = Limits<float>::finite_min;
  float sum_exp_score = 0;
  float4 lo[DP4];
  for (short ii = 0; ii < DP4; ii++) {
    lo[ii] = 0;
  }

  const int flat = tidtg.y * 32 + lane;
  const int n_threads = 32 * gqa_factor;

  // This threadgroup's run of the query's page list, in whole tiles.
  const int n_tiles = (n_all + PPT - 1) / PPT;
  const int tchunk = (n_tiles + gqa_splits - 1) / gqa_splits;
  const int t0 = split_idx * tchunk;
  const int t1 = min(t0 + tchunk, n_tiles);

  // A page listed before in the list (or, for the tail page, anywhere in
  // it) is skipped. The split's first tile searches all its pages. Past it
  // a listed page is searched for only past the list's ascending prefix
  // [0, fd): strictly ascending pages, then a run of negative entries that
  // may end the list (a page after a negative entry ends it). The tail
  // page after a list that is ascending to its end takes a binary search.
  // The searches run over the whole threadgroup, a tile ahead, between the
  // barriers the tile loop already has.
  const int p_end = min(t1 * PPT, n_pages);
  auto raw_page = [&](int pi) {
    const int pg = pi < n_pages ? prow[pi] : pi < n_all ? tail_pg : -1;
    // Pages at or past NP hold no key below N.
    return pg < NP ? pg : -1;
  };
  auto mark = [&](int t, bool prefix) {
    threadgroup atomic_int* st = sdup + (t & 1) * PPT;
    for (short sl = 0; sl < PPT; sl++) {
      const int pi = t * PPT + sl;
      const int pg = raw_page(pi);
      const int fd =
          prefix ? atomic_load_explicit(&sfd[0], memory_order_relaxed) : 0;
      if (pg < 0 || pi < fd) {
        continue;
      }
      if (prefix && pi >= n_pages && fd >= n_pages) {
        if (flat == 0) {
          int lo = 0;
          int hi = n_pages;
          while (lo < hi) {
            const int m = (lo + hi) / 2;
            const int v = prow[m];
            if (v >= 0 && v < pg) {
              lo = m + 1;
            } else {
              hi = m;
            }
          }
          if (lo < n_pages && prow[lo] == pg) {
            atomic_store_explicit(&st[sl], t, memory_order_relaxed);
          }
        }
        continue;
      }
      const int nj = min(pi, n_pages);
      for (int j = flat; j < nj; j += n_threads) {
        if (prow[j] == pg) {
          atomic_store_explicit(&st[sl], t, memory_order_relaxed);
          break;
        }
      }
    }
  };
  auto page_at = [&](int t, int sl) {
    const int pg = raw_page(t * PPT + sl);
    return atomic_load_explicit(
               &sdup[(t & 1) * PPT + sl], memory_order_relaxed) == t
        ? -1
        : pg;
  };
  if (t0 < t1) {
    if (flat < 2 * PPT) {
      atomic_store_explicit(&sdup[flat], -1, memory_order_relaxed);
    }
    if (flat == 0) {
      atomic_store_explicit(&sfd[0], p_end, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int first = p_end;
    for (int i = 1 + flat; i < p_end; i += n_threads) {
      const int v = prow[i];
      if (v >= 0 && (prow[i - 1] < 0 || v <= prow[i - 1])) {
        first = i;
        break;
      }
    }
    first = simd_min(first);
    if (lane == 0 && first < p_end) {
      atomic_fetch_min_explicit(&sfd[0], first, memory_order_relaxed);
    }
    mark(t0, false);
  }

  for (int t = t0; t < t1; t++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int spg[PPT];
    const device T* kp_slot[PPT];
    const device T* vp_slot[PPT];
    bool ok_slot[PPT];
    for (short sl = 0; sl < PPT; sl++) {
      spg[sl] = page_at(t, sl);
      kp_slot[sl] = nullptr;
      vp_slot[sl] = nullptr;
      ok_slot[sl] = false;
      if (pool_mode && spg[sl] >= 0 && spg[sl] * PR <= lim) {
        const int32_t p_phys = (spg[sl] * PR) / pool_meta.pool_page_rows;
        const int32_t r0_phys =
            spg[sl] * PR - p_phys * pool_meta.pool_page_rows;
        const device T* kb_p = nullptr;
        const device T* vb_p = nullptr;
        ok_slot[sl] = kq_pool_page_ptrs<T, D>(
            table,
            pool_meta,
            trow,
            p_phys,
            max_pages,
            kv_head_idx,
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            kb_p,
            vb_p);
        if (ok_slot[sl]) {
          kp_slot[sl] = kb_p + uint64_t(r0_phys) * uint64_t(D);
          vp_slot[sl] = vb_p + uint64_t(r0_phys) * uint64_t(D);
        } else {
          saw_bad_page = true;
        }
      }
    }
    // Cooperative tile load. A row of a skipped page, or one past the
    // query's end, zero-fills: stale threadgroup data never reaches the
    // accumulators, and a spare row of the buffers is never read, so where
    // the base ends changes no bit.
    for (int i = flat; i < C * D4; i += n_threads) {
      const int row = i / D4;
      const int col = i % D4;
      const int sl = row / PR;
      const int pg = spg[sl];
      const int kg = pg * PR + row % PR;
      if (pool_mode) {
        if (ok_slot[sl] && kg <= lim) {
          const uint64_t roff = uint64_t(row % PR) * uint64_t(D);
          sK[i] = ((const device T4*)(kp_slot[sl] + roff))[col];
          sV[i] = ((const device T4*)(vp_slot[sl] + roff))[col];
        } else {
          sK[i] = T4(T(0));
          sV[i] = T4(T(0));
        }
      } else if (pg >= 0 && kg <= lim) {
        if (kg < base_len) {
          sK[i] = ((const device T4*)(kbase + (size_t)kg * pm.k_seq))[col];
          sV[i] = ((const device T4*)(vbase + (size_t)kg * pm.v_seq))[col];
        } else {
          const size_t tr = (size_t)(kg - base_len);
          sK[i] = ((const device T4*)(ktail + tr * pm.kt_seq))[col];
          sV[i] = ((const device T4*)(vtail + tr * pm.vt_seq))[col];
        }
      } else {
        sK[i] = T4(T(0));
        sV[i] = T4(T(0));
      }
    }
    if (t + 1 < t1) {
      mark(t + 1, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scores: NE keys in flight, NL lanes per key, then reduce + broadcast.
    float mqk[C / NE];
    float m_tile = Limits<float>::finite_min;
    for (short cc = 0; cc < C / NE; cc++) {
      float s = 0;
      for (short ii = 0; ii < DP4; ii++) {
        const float4 kk = float4(sK[(cc * NE + ty) * D4 + ii * NL + tx]);
        s += dot(kk, qf[ii]);
      }
      for (short off = NL / 2; off > 0; off >>= 1) {
        s += simd_shuffle_down(s, off);
      }
      s = simd_shuffle(s, NL * ty);
      const int kr = cc * NE + ty;
      const int pg = spg[kr / PR];
      const int kg = pg * PR + kr % PR;
      const bool valid = pg >= 0 && kg <= lim;
      mqk[cc] = valid ? s : Limits<float>::finite_min;
      m_tile = max(m_tile, mqk[cc]);
    }

    // Online softmax; each lane sums its ty-group's keys, so the simd_sum
    // counts every key NL times. A tile with no valid key is skipped: with
    // the running max still finite_min, exp(finite_min - finite_min) == 1
    // would poison the sum.
    float vs[C / NE];
    m_tile = simd_max(m_tile);
    if (m_tile > Limits<float>::finite_min) {
      const float new_max = max(max_score, m_tile);
      const float factor = fast::exp(max_score - new_max);
      float vsum = 0;
      for (short cc = 0; cc < C / NE; cc++) {
        vs[cc] = fast::exp(mqk[cc] - new_max);
        vsum += vs[cc];
      }
      sum_exp_score = sum_exp_score * factor + simd_sum(vsum) * (1.0f / NL);
      max_score = new_max;
      for (short ii = 0; ii < DP4; ii++) {
        lo[ii] *= factor;
      }
    } else {
      for (short cc = 0; cc < C / NE; cc++) {
        vs[cc] = 0;
      }
    }

    for (short cc = 0; cc < C / NE; cc++) {
      for (short ii = 0; ii < DP4; ii++) {
        const float4 vv = float4(sV[(cc * NE + ty) * D4 + ii * NL + tx]);
        lo[ii] += vv * vs[cc];
      }
    }
  }

  // Cross-ty reduction of the deferred output accumulators; the ty == 0 lane
  // group holds the run totals.
  for (short ii = 0; ii < DP4; ii++) {
    for (short off = (NE / 2) * NL; off >= NL; off >>= 1) {
      lo[ii][0] += simd_shuffle_down(lo[ii][0], off);
      lo[ii][1] += simd_shuffle_down(lo[ii][1], off);
      lo[ii][2] += simd_shuffle_down(lo[ii][2], off);
      lo[ii][3] += simd_shuffle_down(lo[ii][3], off);
    }
  }
  const size_t po = qrow * gqa_splits + split_idx;
  const float nanf = as_type<float>(0x7fc00000u);
  const bool bad = pool_mode && saw_bad_page;
  if (ty == 0) {
    device float4* out4 = (device float4*)(out + po * D);
    for (short ii = 0; ii < DP4; ii++) {
      out4[ii * NL + tx] = bad ? float4(nanf) : lo[ii];
    }
  }
  if (lane == 0) {
    sums[po] = bad ? nanf : sum_exp_score;
    maxs[po] = bad ? nanf : max_score;
  }
}

// Row-wise reduce/broadcast ops for the steel MMATile helpers below.
struct KQMaxOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return metal::max(x, y);
  }
};

struct KQSumOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return x + y;
  }
};

struct KQMulOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return x * y;
  }
};

struct KQExpSubOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return fast::exp2(x - y);
  }
};

// Cooperative row-major tile staging for the FA verify kernels
template <typename T, int BK, int D, int LDS, int NT>
METAL_FUNC void kq_fa_stage_rows(
    threadgroup T* dst,
    const device T* src,
    size_t seq_stride,
    int rows_valid,
    int flat_tid) {
  using T4 = metal::vec<T, 4>;
  constexpr int D4 = D / 4;
  constexpr int LDS4 = LDS / 4;
  threadgroup T4* dst4 = (threadgroup T4*)dst;
  for (int i = flat_tid; i < BK * D4; i += NT) {
    const int r = i / D4;
    const int c = i - r * D4;
    dst4[r * LDS4 + c] = r < rows_valid
        ? ((const device T4*)(src + (size_t)r * seq_stride))[c]
        : T4(T(0));
  }
}

// q8 variant: rows arrive as packed uint32 affine wire (bits 8, group 64)
// with per-group scale/bias; dequant lands in the staged tile so the MMA
// consumers are unchanged. Works in uint4 units (16 codes) -- one
// vectorized wire load and one scale/bias pair per unit, never straddling
// a 64-element group (same staging shape as the decode kernel's q8 path).
template <typename T, int BK, int D, int LDS, int NT>
METAL_FUNC void kq_fa_stage_rows_q8(
    threadgroup T* dst,
    const device uint32_t* src,
    const device T* scales,
    const device T* biases,
    size_t seq_stride_w,
    size_t sb_seq_stride,
    int rows_valid,
    int flat_tid) {
  using T4 = metal::vec<T, 4>;
  constexpr int DU = D / 16; // uint4 units per row
  constexpr int LDS4 = LDS / 4;
  threadgroup T4* dst4 = (threadgroup T4*)dst;
  for (int u = flat_tid; u < BK * DU; u += NT) {
    const int r = u / DU;
    const int c16 = u - r * DU;
    const int i = r * LDS4 + c16 * 4;
    if (r < rows_valid) {
      const uint4 w =
          ((const device uint4*)(src + (size_t)r * seq_stride_w))[c16];
      const size_t g = (c16 * 16) / 64;
      const float sc = float(scales[(size_t)r * sb_seq_stride + g]);
      const float bi = float(biases[(size_t)r * sb_seq_stride + g]);
#pragma unroll
      for (short j = 0; j < 4; j++) {
        const uint32_t x = j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
        const float4 q4 = float4(
            float(x & 0xff),
            float((x >> 8) & 0xff),
            float((x >> 16) & 0xff),
            float(x >> 24));
        dst4[i + j] = T4(q4 * sc + bi);
      }
    } else {
#pragma unroll
      for (short j = 0; j < 4; j++) {
        dst4[i + j] = T4(T(0));
      }
    }
  }
}

// Simdgroup-matrix (steel MMA) speculative-verify attention, pass 1. The
// caller folds the GQA group into the query rows -- q [B, Hq, qL, D] becomes
// [B, Hkv, G*qL, D] with kv-major heads -- so the kernel sees an MHA problem
// whose n_rows = G*qL <= BQ queries fill one BQ-row tile (BQ 32, 48 or 64; one
// 8-row fragment strip per simdgroup, so per-thread register pressure is
// BQ-independent), held in per-thread fragments (each thread owns one row of
// every 8x8 fragment, so the online-softmax row max/sum live in registers
// with no threadgroup round-trips). Grid (n_kv_heads, B, gqa_splits): each
// threadgroup streams its contiguous key chunk once through
// threadgroup-staged K/V tiles (one shared buffer, steel style), computing
// S = Q @ K^T and O += P @ V on simdgroup_matrix with float32 accumulators.
//
// Each folded row is causally clamped to key <= kL - qL + (row % qL), with qL
// a runtime buffer param. Only tiles reaching past kL - qL or the split tail
// take the mask branch; split-interior tiles run mask-free (verify rows share
// the whole prefix). Scores run in exp2 space (scale premultiplied by
// log2(e)); the P values and row sums are base-independent (2^(log2(e)*x) =
// e^x), so only the stored row max converts back to natural log and the
// partials [B, Hkv, n_rows, gqa_splits, D] merge through kq_sdpa_gqa_2pass_2
// unchanged. A tile entirely past a row's limit leaves the row's running max
// at finite_min and zeroes its P row (exp2(0) == 1 would otherwise poison the
// sum); an empty split writes (O = 0, sum = 0, max = finite_min) partials
// that merge with weight zero.
//
// With starts (buffer 4) row b's keys begin at starts[b]; with ends (buffer
// 5) ends[b], clamped to kL, takes the place of kL for row b, and kL only
// sizes the splits. Plain K/V only.
template <typename T, int D, int BQ = 32>
[[kernel]] void kq_sdpa_fa_verify_2pass_1(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* starts [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const constant KQSdpaVerifyMeta& meta [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pm [[buffer(9)]],
    const device uint8_t* aux0 [[buffer(10)]],
    const device uint8_t* aux1 [[buffer(11)]],
    const device uint8_t* aux2 [[buffer(12)]],
    const device uint8_t* aux3 [[buffer(13)]],
    const device uint8_t* s0 [[buffer(14)]],
    const device uint8_t* s1 [[buffer(15)]],
    const device uint8_t* s2 [[buffer(16)]],
    const device uint8_t* s3 [[buffer(17)]],
    const device uint8_t* s4 [[buffer(18)]],
    const device uint8_t* s5 [[buffer(19)]],
    const device uint8_t* s6 [[buffer(20)]],
    const device uint8_t* s7 [[buffer(21)]],
    const device uint8_t* s8 [[buffer(22)]],
    const device uint8_t* s9 [[buffer(23)]],
    const device uint8_t* s10 [[buffer(24)]],
    const device uint8_t* s11 [[buffer(25)]],
    const device uint8_t* s12 [[buffer(26)]],
    const device uint8_t* s13 [[buffer(27)]],
    const device uint8_t* s14 [[buffer(28)]],
    const device uint8_t* s15 [[buffer(29)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr int BK = 32; // keys staged per tile
  constexpr int kNWarps = BQ / 8; // one 8-row fragment strip per simdgroup
  constexpr short kFragSize = 8;
  constexpr short TK = BK / kFragSize;
  constexpr short TD = D / kFragSize;
  constexpr short kPad = 16 / sizeof(T);
  constexpr short LDS = D + kPad; // K and V staged row-major [BK][D + pad]

  using MMAFrag_t = mlx::steel::BaseMMAFrag<float, kFragSize, kFragSize>;

  // K and V share the buffer (steel pattern): the S matmul consumes Ks
  // before the V load overwrites it, halving the threadgroup footprint.
  threadgroup T KV_smem[BK * LDS];

  const int N = meta.N;
  const int q_len = meta.q_len;
  const int n_rows = meta.n_rows;
  const int window = meta.window;
  const float scale = meta.scale;
  const size_t k_head_stride = size_t(meta.k_head_stride);
  const size_t k_seq_stride = size_t(meta.k_seq_stride);
  const size_t v_head_stride = size_t(meta.v_head_stride);
  const size_t v_seq_stride = size_t(meta.v_seq_stride);
  const size_t ks_head_stride = size_t(meta.ks_head_stride);
  const size_t ks_seq_stride = size_t(meta.ks_seq_stride);
  const size_t vs_head_stride = size_t(meta.vs_head_stride);
  const size_t vs_seq_stride = size_t(meta.vs_seq_stride);

  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device T* k_scales = reinterpret_cast<const device T*>(aux0);
  const device T* k_biases = reinterpret_cast<const device T*>(aux1);
  const device T* v_scales = reinterpret_cast<const device T*>(aux2);
  const device T* v_biases = reinterpret_cast<const device T*>(aux3);
  const device half* kvarn_axes_k = reinterpret_cast<const device half*>(aux0);
  const device half* kvarn_axes_v = reinterpret_cast<const device half*>(aux1);
  const device half* kvarn_stage_k = reinterpret_cast<const device half*>(aux2);
  const device half* kvarn_stage_v = reinterpret_cast<const device half*>(aux3);

  const int q_group_idx = tid.x;
  const int batch_idx = tid.y;
  const int split_idx = tid.z;
  const int n_q_groups = tpg.x;
  const int num_kv_heads = n_q_groups / verify_q_chunks;
  const int kv_head_idx = q_group_idx / verify_q_chunks;
  const int q_batch_head_idx = batch_idx * n_q_groups + q_group_idx;

  // Contiguous, BK-aligned chunk of the key axis for this threadgroup.
  const int64_t chunk = ((int64_t(N) + int64_t(gqa_splits) * int64_t(BK) - 1) /
                         (int64_t(gqa_splits) * int64_t(BK))) *
      int64_t(BK);
  int Ne = N;
  int sink_rows = meta.sink_rows;
  int n_rec_keys = meta.n_rec_keys;
  int body_end = N;
  const int32_t pool_trow = pool_mode ? params[pm.row_slot + batch_idx] : 0;
  bool row_len_oob = false;
  if (pool_mode) {
    const int32_t raw_end =
        verify_has_ends ? ends[batch_idx] : params[pm.len_slot + batch_idx];
    const int64_t cap_tok = gqa_kv_kvarn
        ? (int64_t(meta.live_row0) +
           int64_t(pm.table_cols) * pm.pool_page_rows + (KQ_KVARN_GROUP - 1))
        : (int64_t(pm.table_cols) * pm.pool_page_rows);
    const int64_t max_tok = metal::min(int64_t(N), cap_tok);
    row_len_oob = pool_trow < 0 || pool_trow >= pm.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    Ne = row_len_oob ? 0 : int(raw_end);
    body_end = max(0, Ne - (gqa_kv_kvarn ? meta.tail_rows : 0));
    if (gqa_kv_kvarn) {
      sink_rows = min(Ne, meta.live_row0);
      n_rec_keys =
          max(0, (Ne - meta.live_row0) / KQ_KVARN_GROUP) * KQ_KVARN_GROUP;
    }
  } else if (verify_has_ends) {
    Ne = clamp(ends[batch_idx], 0, N);
    body_end = Ne;
  }
  const int k_lo_base = verify_has_starts ? max(0, starts[batch_idx]) : 0;
  const int k_win_min = verify_has_window
      ? int(metal::max(int64_t(k_lo_base), int64_t(Ne) - q_len - window + 1))
      : k_lo_base;
  const int64_t raw_k0 =
      metal::max(int64_t(split_idx) * chunk, int64_t(k_win_min));
  const int64_t k1 =
      metal::min(int64_t(split_idx) * chunk + chunk, int64_t(body_end));
  const int64_t k0 = (pool_mode && gqa_kv_kvarn)
      ? (raw_k0 < k1 ? (raw_k0 / BK) * BK : k1)
      : raw_k0;
  const int32_t pool_max_pages = pool_mode
      ? int32_t(
            (int64_t(gqa_kv_kvarn ? n_rec_keys : Ne) + pm.pool_page_rows - 1) /
            pm.pool_page_rows)
      : 0;

  // With gqa_kv_q8 the k/v buffers hold packed uint32 wire and the strides
  // arrive in WORDS (D/4 per row); otherwise they hold T elements.
  const size_t kv_hb = (size_t)(batch_idx * num_kv_heads + kv_head_idx);
  const device T* kbase =
      keys + kv_hb * k_head_stride + (size_t)k0 * k_seq_stride;
  const device T* vbase =
      values + kv_hb * v_head_stride + (size_t)k0 * v_seq_stride;
  const device uint32_t* kwbase = (const device uint32_t*)keys +
      kv_hb * k_head_stride + (size_t)k0 * k_seq_stride;
  const device uint32_t* vwbase = (const device uint32_t*)values +
      kv_hb * v_head_stride + (size_t)k0 * v_seq_stride;
  const device T* ksb =
      k_scales + kv_hb * ks_head_stride + (size_t)k0 * ks_seq_stride;
  const device T* kbb =
      k_biases + kv_hb * ks_head_stride + (size_t)k0 * ks_seq_stride;
  const device T* vsb =
      v_scales + kv_hb * vs_head_stride + (size_t)k0 * vs_seq_stride;
  const device T* vbb =
      v_biases + kv_hb * vs_head_stride + (size_t)k0 * vs_seq_stride;
  // KVarN operands (compiled out unless gqa_kv_kvarn): records address per
  // tile by sealed group, so the bases carry no k0 offset.
  const device uint32_t* kwrec =
      (const device uint32_t*)keys + kv_hb * k_head_stride;
  const device uint32_t* vwrec =
      (const device uint32_t*)values + kv_hb * v_head_stride;
  const device half* kaxb = kvarn_axes_k + kv_hb * ks_head_stride;
  const device half* vaxb = kvarn_axes_v + kv_hb * vs_head_stride;
  const device half* stk = kvarn_stage_k + kv_hb * size_t(meta.stage_k_head);
  const device half* stv = kvarn_stage_v + kv_hb * size_t(meta.stage_v_head);
  const int rec_end = sink_rows + n_rec_keys;

  // Fragment coordinates: this thread owns row (row0 + sm) and the column
  // pair at sn of every 8x8 fragment.
  const short2 sc = MMAFrag_t::get_coord(simd_lid);
  const short sm = sc.y;
  const short sn = sc.x;
  const int row = int(simd_gid) * kFragSize + sm;
  const int flat_tid = int(simd_gid) * 32 + int(simd_lid);
  // Highest key this row attends. Padding rows (row >= n_rows) compute a
  // harmless in-range limit; their partials are never written.
  // full_vis (kvarn precision-tail body) lifts the clamp: every walked key
  // precedes every query.
  const bool full_vis = gqa_kv_kvarn && meta.full_vis != 0;
  const int q_pos = Ne - q_len + (row % q_len);
  const int lim = full_vis ? Ne - 1 : q_pos;
  const int lim_min = full_vis ? Ne - 1 : Ne - q_len; // every row reaches it
  const int lim_lo = verify_has_window
      ? int(metal::max(int64_t(k_lo_base), int64_t(q_pos) - window + 1))
      : k_lo_base;
  const int lo_max = verify_has_window
      ? int(metal::max(int64_t(k_lo_base), int64_t(Ne) - window))
      : k_lo_base;

  // Q tile in float32 fragments (one device read; rows past n_rows
  // zero-fill, so padding rows score 0 everywhere).
  mlx::steel::MMATile<float, 1, TD, MMAFrag_t> Qtile;
  {
    const device T* qrow =
        queries + ((size_t)q_batch_head_idx * n_rows + row) * D + sn;
    Qtile.template load_safe<T, 1, 1>(qrow, D, short2(D - sn, n_rows - row));
  }

  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Stile;
  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Ktile;
  mlx::steel::MMATile<float, 1, 1, MMAFrag_t> Vtile;
  mlx::steel::MMATile<float, 1, TD, MMAFrag_t> Otile;
  Otile.clear();

  // exp2-space online softmax (steel): scores carry scale * log2(e).
  const float scale2 = scale * M_LOG2E_F;
  float max_score = Limits<float>::finite_min;
  float sum_score = 0;

  int32_t cur_pool_page = -1;
  bool pool_page_ok = false;
  bool saw_bad_page = pool_mode && row_len_oob;
  const device T* k_page_base = nullptr;
  const device T* v_page_base = nullptr;
  const device uint32_t* krec_page_base = nullptr;
  const device half* kax_page_base = nullptr;
  const device uint32_t* vrec_page_base = nullptr;
  const device half* vax_page_base = nullptr;

  for (int64_t kt = k0; kt < k1;) {
    const int page_step = (pool_mode && !gqa_kv_kvarn)
        ? (pm.pool_page_rows - int(kt % pm.pool_page_rows))
        : BK;
    const int step = min(BK, page_step);
    const int krem = int(metal::min(k1 - kt, int64_t(step)));
    int r_in_page = 0;
    if (pool_mode) {
      if (gqa_kv_kvarn) {
        if (kt >= sink_rows && kt < rec_end) {
          const int32_t rec = int32_t((kt - sink_rows) >> KQ_KVARN_GROUP_SHIFT);
          if (rec != cur_pool_page) {
            cur_pool_page = rec;
            pool_page_ok = kq_pool_rec_ptrs_kvarn<D>(
                table,
                pm,
                pool_trow,
                rec,
                pool_max_pages,
                kv_head_idx,
                kvarn_k_bits,
                kvarn_v_bits,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15,
                krec_page_base,
                kax_page_base,
                vrec_page_base,
                vax_page_base);
          }
          if (!pool_page_ok) {
            const int64_t tile_lo = metal::max(kt, int64_t(lim_lo));
            const int64_t tile_hi = metal::min(kt + krem - 1, int64_t(lim));
            if (tile_lo <= tile_hi) {
              saw_bad_page = true;
            }
            kt += step;
            continue;
          }
        }
      } else {
        const int32_t p = int32_t(kt / pm.pool_page_rows);
        r_in_page = int(kt - int64_t(p) * pm.pool_page_rows);
        if (p != cur_pool_page) {
          cur_pool_page = p;
          pool_page_ok = kq_pool_page_ptrs<T, D>(
              table,
              pm,
              pool_trow,
              p,
              pool_max_pages,
              kv_head_idx,
              s0,
              s1,
              s2,
              s3,
              s4,
              s5,
              s6,
              s7,
              s8,
              s9,
              s10,
              s11,
              s12,
              s13,
              s14,
              s15,
              k_page_base,
              v_page_base);
        }
        if (!pool_page_ok) {
          const int64_t tile_lo = metal::max(kt, int64_t(lim_lo));
          const int64_t tile_hi = metal::min(kt + krem - 1, int64_t(lim));
          if (tile_lo <= tile_hi) {
            saw_bad_page = true;
          }
          kt += step;
          continue;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pool_mode && gqa_kv_kvarn) {
      const int r_min = int(metal::max(int64_t(0), raw_k0 - kt));
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem,
            stk + (size_t)srow0 * D,
            krem,
            flat_tid,
            kNWarps * 32,
            r_min);
      } else {
        const int c0 = int(kt - sink_rows) & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_k<T, BK, D, LDS>(
            KV_smem,
            krec_page_base,
            kax_page_base,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32,
            r_min);
      }
    } else if (pool_mode) {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem, k_page_base + size_t(r_in_page) * D, D, krem, flat_tid);
    } else if (gqa_kv_kvarn) {
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem, stk + (size_t)srow0 * D, krem, flat_tid, kNWarps * 32);
      } else {
        const int rk = int(kt - sink_rows);
        const int rec = rk >> KQ_KVARN_GROUP_SHIFT;
        const int c0 = rk & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_k<T, BK, D, LDS>(
            KV_smem,
            kwrec + (size_t)rec * k_seq_stride,
            kaxb + (size_t)rec * ks_seq_stride,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32);
      }
    } else if (gqa_kv_q8) {
      kq_fa_stage_rows_q8<T, BK, D, LDS, kNWarps * 32>(
          KV_smem,
          kwbase + (size_t)(kt - k0) * k_seq_stride,
          ksb + (size_t)(kt - k0) * ks_seq_stride,
          kbb + (size_t)(kt - k0) * ks_seq_stride,
          k_seq_stride,
          ks_seq_stride,
          krem,
          flat_tid);
    } else {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem,
          kbase + (size_t)(kt - k0) * k_seq_stride,
          k_seq_stride,
          krem,
          flat_tid);
    }
    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S = Q @ K^T, one 8-deep head-dim slab at a time. K is staged
    // row-major, so the K^T fragment load swaps its strides.
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Ktile.template load<T, 1, 1, 1, LDS>(
          &KV_smem[sn * LDS + dd * kFragSize + sm]);
      simdgroup_barrier(mem_flags::mem_none);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        MMAFrag_t::mma(
            Stile.frag_at(0, ik),
            Qtile.frag_at(0, dd),
            Ktile.frag_at(0, ik),
            Stile.frag_at(0, ik));
      }
    }

    // Scale in float32, then mask. Only the split tail or a tile reaching
    // past kL - qL can mask anything; interior tiles skip the branch.
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale2;
    }
    const bool need_lo_mask =
        verify_has_window || (pool_mode && gqa_kv_kvarn && verify_has_starts);
    if (krem < BK || kt + BK - 1 > int64_t(lim_min) ||
        (need_lo_mask && kt < int64_t(lo_max))) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const int64_t kg = kt + ik * kFragSize + sn;
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
          if (kg + jj >= kt + krem || kg + jj > int64_t(lim) ||
              (need_lo_mask && kg + jj < int64_t(lim_lo))) {
            Stile.frag_at(0, ik)[jj] = Limits<float>::finite_min;
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pool_mode && gqa_kv_kvarn) {
      const int r_min = int(metal::max(int64_t(0), raw_k0 - kt));
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem,
            stv + (size_t)srow0 * D,
            krem,
            flat_tid,
            kNWarps * 32,
            r_min);
      } else {
        const int c0 = int(kt - sink_rows) & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_v<T, BK, D, LDS>(
            KV_smem,
            vrec_page_base,
            vax_page_base,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32,
            r_min);
      }
    } else if (pool_mode) {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem, v_page_base + size_t(r_in_page) * D, D, krem, flat_tid);
    } else if (gqa_kv_kvarn) {
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem, stv + (size_t)srow0 * D, krem, flat_tid, kNWarps * 32);
      } else {
        const int rk = int(kt - sink_rows);
        const int rec = rk >> KQ_KVARN_GROUP_SHIFT;
        const int c0 = rk & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_v<T, BK, D, LDS>(
            KV_smem,
            vwrec + (size_t)rec * v_seq_stride,
            vaxb + (size_t)rec * vs_seq_stride,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32);
      }
    } else if (gqa_kv_q8) {
      kq_fa_stage_rows_q8<T, BK, D, LDS, kNWarps * 32>(
          KV_smem,
          vwbase + (size_t)(kt - k0) * v_seq_stride,
          vsb + (size_t)(kt - k0) * vs_seq_stride,
          vbb + (size_t)(kt - k0) * vs_seq_stride,
          v_seq_stride,
          vs_seq_stride,
          krem,
          flat_tid);
    } else {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem,
          vbase + (size_t)(kt - k0) * v_seq_stride,
          v_seq_stride,
          krem,
          flat_tid);
    }

    // Online softmax on this thread's row (registers only, overlapping the
    // V load). A row with no valid key yet keeps max at finite_min and
    // zeroes its P row instead of exponentiating.
    float new_max = max_score;
    Stile.template row_reduce<KQMaxOp>(&new_max);
    if (new_max > Limits<float>::finite_min) {
      Stile.template row_bin_op<KQExpSubOp>(&new_max);
      float factor = fast::exp2(max_score - new_max);
      float tile_sum = 0;
      Stile.template row_reduce<KQSumOp>(&tile_sum);
      sum_score = sum_score * factor + tile_sum;
      max_score = new_max;
      Otile.template row_bin_op<KQMulOp>(&factor);
    } else {
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] = 0;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O += P @ V
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        Vtile.template load<T, 1, 1, LDS, 1>(
            &KV_smem[(ik * kFragSize + sm) * LDS + id * kFragSize + sn]);
        MMAFrag_t::mma(
            Otile.frag_at(0, id),
            Stile.frag_at(0, ik),
            Vtile.frag_at(0, 0),
            Otile.frag_at(0, id));
      }
    }
    kt += step;
  }

  // Unnormalized partials in the kq_sdpa_gqa_2pass_1 layout. Each row's four
  // owner threads hold the reduced row stats after the shuffle reductions;
  // the sn == 0 owner writes them, with the max converted to natural log for
  // the shared merge.
  if (row < n_rows) {
    const float nanf = as_type<float>(0x7fc00000u);
    const bool bad = pool_mode && saw_bad_page;
    const size_t po =
        ((size_t)q_batch_head_idx * n_rows + row) * gqa_splits + split_idx;
    device float* orow = out + po * D + sn;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        orow[id * kFragSize + jj] = bad ? nanf : Otile.frag_at(0, id)[jj];
      }
    }
    if (sn == 0) {
      sums[po] = bad ? nanf : sum_score;
      maxs[po] = bad
          ? nanf
          : (max_score == Limits<float>::finite_min ? Limits<float>::finite_min
                                                    : max_score * M_LN2_F);
    }
  }
}

// head_dim-512 FA verify pass 1. At D=512 the per-thread Q and O fragment
// sets of the kernel above are ~256 floats (each thread owns two columns of
// every 8-wide fragment across the full head dim): certain register spill
// at 128 threads. The fold therefore also splits by HEAD-DIM HALF: 8
// simdgroups (256 threads), simdgroup sg owning row strip sg / 2 and d-half
// sg & 1. Q, O and the P @ V accumulation live entirely in the owning half,
// so the per-thread register budget matches the hd256 kernel. Only
// S = Q @ K^T spans the full head dim: each half computes a partial S over
// its 256 columns and the halves are summed through a small threadgroup
// scratch each tile (half 0 writes, half 1 adds in place -- sibling
// simdgroups own identical (row, key) elements, so the add is race-free --
// then both halves read the combined tile back and compute the row stats
// redundantly but identically, in registers). BK drops to 16 so a full-D
// K/V row tile fits the 32 KB threadgroup budget. The folded-causal mask,
// exp2-space softmax, empty-split/dead-row guards, partials layout and
// merge pass all match the hd256 kernel.
template <typename T, int D>
[[kernel]] void kq_sdpa_fa_verify_dsplit_2pass_1(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* starts [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const constant KQSdpaVerifyMeta& meta [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pm [[buffer(9)]],
    const device uint8_t* aux0 [[buffer(10)]],
    const device uint8_t* aux1 [[buffer(11)]],
    const device uint8_t* aux2 [[buffer(12)]],
    const device uint8_t* aux3 [[buffer(13)]],
    const device uint8_t* s0 [[buffer(14)]],
    const device uint8_t* s1 [[buffer(15)]],
    const device uint8_t* s2 [[buffer(16)]],
    const device uint8_t* s3 [[buffer(17)]],
    const device uint8_t* s4 [[buffer(18)]],
    const device uint8_t* s5 [[buffer(19)]],
    const device uint8_t* s6 [[buffer(20)]],
    const device uint8_t* s7 [[buffer(21)]],
    const device uint8_t* s8 [[buffer(22)]],
    const device uint8_t* s9 [[buffer(23)]],
    const device uint8_t* s10 [[buffer(24)]],
    const device uint8_t* s11 [[buffer(25)]],
    const device uint8_t* s12 [[buffer(26)]],
    const device uint8_t* s13 [[buffer(27)]],
    const device uint8_t* s14 [[buffer(28)]],
    const device uint8_t* s15 [[buffer(29)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr int BQ = 32; // query rows (the whole fold, zero-padded)
  constexpr int BK = 16; // keys staged per tile (full-D rows)
  constexpr int kNWarps = 8; // 4 row strips x 2 head-dim halves
  constexpr short kFragSize = 8;
  constexpr short TK = BK / kFragSize;
  constexpr short DH = D / 2; // columns per head-dim half
  constexpr short TDH = DH / kFragSize;
  constexpr short kPad = 16 / sizeof(T);
  constexpr short LDS = D + kPad; // K and V staged row-major [BK][D + pad]

  using MMAFrag_t = mlx::steel::BaseMMAFrag<float, kFragSize, kFragSize>;

  // K and V share the buffer (the S matmul consumes Ks before the V load
  // overwrites it); S_smem carries the half-partial score exchange.
  threadgroup T KV_smem[BK * LDS];
  threadgroup float S_smem[BQ * BK];

  const int N = meta.N;
  const int q_len = meta.q_len;
  const int n_rows = meta.n_rows;
  const int window = meta.window;
  const float scale = meta.scale;
  const size_t k_head_stride = size_t(meta.k_head_stride);
  const size_t k_seq_stride = size_t(meta.k_seq_stride);
  const size_t v_head_stride = size_t(meta.v_head_stride);
  const size_t v_seq_stride = size_t(meta.v_seq_stride);
  const size_t ks_head_stride = size_t(meta.ks_head_stride);
  const size_t ks_seq_stride = size_t(meta.ks_seq_stride);
  const size_t vs_head_stride = size_t(meta.vs_head_stride);
  const size_t vs_seq_stride = size_t(meta.vs_seq_stride);

  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device half* kvarn_axes_k = reinterpret_cast<const device half*>(aux0);
  const device half* kvarn_axes_v = reinterpret_cast<const device half*>(aux1);
  const device half* kvarn_stage_k = reinterpret_cast<const device half*>(aux2);
  const device half* kvarn_stage_v = reinterpret_cast<const device half*>(aux3);

  const int q_group_idx = tid.x;
  const int batch_idx = tid.y;
  const int split_idx = tid.z;
  const int n_q_groups = tpg.x;
  const int num_kv_heads = n_q_groups / verify_q_chunks;
  const int kv_head_idx = q_group_idx / verify_q_chunks;
  const int q_batch_head_idx = batch_idx * n_q_groups + q_group_idx;

  // Contiguous, BK-aligned chunk of the key axis for this threadgroup.
  const int64_t chunk = ((int64_t(N) + int64_t(gqa_splits) * int64_t(BK) - 1) /
                         (int64_t(gqa_splits) * int64_t(BK))) *
      int64_t(BK);
  int Ne = N;
  int sink_rows = meta.sink_rows;
  int n_rec_keys = meta.n_rec_keys;
  int body_end = N;
  const int32_t pool_trow = pool_mode ? params[pm.row_slot + batch_idx] : 0;
  bool row_len_oob = false;
  if (pool_mode) {
    const int32_t raw_end =
        verify_has_ends ? ends[batch_idx] : params[pm.len_slot + batch_idx];
    const int64_t cap_tok = gqa_kv_kvarn
        ? (int64_t(meta.live_row0) +
           int64_t(pm.table_cols) * pm.pool_page_rows + (KQ_KVARN_GROUP - 1))
        : (int64_t(pm.table_cols) * pm.pool_page_rows);
    const int64_t max_tok = metal::min(int64_t(N), cap_tok);
    row_len_oob = pool_trow < 0 || pool_trow >= pm.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    Ne = row_len_oob ? 0 : int(raw_end);
    body_end = max(0, Ne - (gqa_kv_kvarn ? meta.tail_rows : 0));
    if (gqa_kv_kvarn) {
      sink_rows = min(Ne, meta.live_row0);
      n_rec_keys =
          max(0, (Ne - meta.live_row0) / KQ_KVARN_GROUP) * KQ_KVARN_GROUP;
    }
  } else if (verify_has_ends) {
    Ne = clamp(ends[batch_idx], 0, N);
    body_end = Ne;
  }
  const int k_lo_base = verify_has_starts ? max(0, starts[batch_idx]) : 0;
  const int k_win_min = verify_has_window
      ? int(metal::max(int64_t(k_lo_base), int64_t(Ne) - q_len - window + 1))
      : k_lo_base;
  const int64_t raw_k0 =
      metal::max(int64_t(split_idx) * chunk, int64_t(k_win_min));
  const int64_t k1 =
      metal::min(int64_t(split_idx) * chunk + chunk, int64_t(body_end));
  const int64_t k0 = (pool_mode && gqa_kv_kvarn)
      ? (raw_k0 < k1 ? (raw_k0 / BK) * BK : k1)
      : raw_k0;
  const int32_t pool_max_pages = pool_mode
      ? int32_t(
            (int64_t(gqa_kv_kvarn ? n_rec_keys : Ne) + pm.pool_page_rows - 1) /
            pm.pool_page_rows)
      : 0;

  const size_t kv_hb = (size_t)(batch_idx * num_kv_heads + kv_head_idx);
  const device T* kbase =
      keys + kv_hb * k_head_stride + (size_t)k0 * k_seq_stride;
  const device T* vbase =
      values + kv_hb * v_head_stride + (size_t)k0 * v_seq_stride;
  // KVarN operands (compiled out unless gqa_kv_kvarn); see the hd256 kernel.
  const device uint32_t* kwrec =
      (const device uint32_t*)keys + kv_hb * k_head_stride;
  const device uint32_t* vwrec =
      (const device uint32_t*)values + kv_hb * v_head_stride;
  const device half* kaxb = kvarn_axes_k + kv_hb * ks_head_stride;
  const device half* vaxb = kvarn_axes_v + kv_hb * vs_head_stride;
  const device half* stk = kvarn_stage_k + kv_hb * size_t(meta.stage_k_head);
  const device half* stv = kvarn_stage_v + kv_hb * size_t(meta.stage_v_head);
  const int rec_end = sink_rows + n_rec_keys;

  const short dh_half = simd_gid & 1;
  const short strip = simd_gid >> 1;
  const short2 sc = MMAFrag_t::get_coord(simd_lid);
  const short sm = sc.y;
  const short sn = sc.x;
  const int row = int(strip) * kFragSize + sm;
  // full_vis (kvarn precision-tail body) lifts the clamp: every walked key
  // precedes every query.
  const bool full_vis = gqa_kv_kvarn && meta.full_vis != 0;
  const int q_pos = Ne - q_len + (row % q_len);
  const int lim = full_vis ? Ne - 1 : q_pos;
  const int lim_min = full_vis ? Ne - 1 : Ne - q_len; // every row reaches it
  const int lim_lo = verify_has_window
      ? int(metal::max(int64_t(k_lo_base), int64_t(q_pos) - window + 1))
      : k_lo_base;
  const int lo_max = verify_has_window
      ? int(metal::max(int64_t(k_lo_base), int64_t(Ne) - window))
      : k_lo_base;
  const int flat_tid = int(simd_gid) * 32 + int(simd_lid);

  // This half's Q columns in float32 fragments (one device read; rows past
  // n_rows zero-fill, so padding rows score 0 everywhere).
  mlx::steel::MMATile<float, 1, TDH, MMAFrag_t> Qtile;
  {
    const device T* qrow = queries +
        ((size_t)q_batch_head_idx * n_rows + row) * D + dh_half * DH + sn;
    Qtile.template load_safe<T, 1, 1>(qrow, D, short2(DH - sn, n_rows - row));
  }

  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Stile;
  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Ktile;
  mlx::steel::MMATile<float, 1, 1, MMAFrag_t> Vtile;
  mlx::steel::MMATile<float, 1, TDH, MMAFrag_t> Otile;
  Otile.clear();

  // exp2-space online softmax (steel): scores carry scale * log2(e).
  const float scale2 = scale * M_LOG2E_F;
  float max_score = Limits<float>::finite_min;
  float sum_score = 0;

  int32_t cur_pool_page = -1;
  bool pool_page_ok = false;
  bool saw_bad_page = pool_mode && row_len_oob;
  const device T* k_page_base = nullptr;
  const device T* v_page_base = nullptr;
  const device uint32_t* krec_page_base = nullptr;
  const device half* kax_page_base = nullptr;
  const device uint32_t* vrec_page_base = nullptr;
  const device half* vax_page_base = nullptr;

  for (int64_t kt = k0; kt < k1;) {
    const int page_step = (pool_mode && !gqa_kv_kvarn)
        ? (pm.pool_page_rows - int(kt % pm.pool_page_rows))
        : BK;
    const int step = min(BK, page_step);
    const int krem = int(metal::min(k1 - kt, int64_t(step)));
    int r_in_page = 0;
    if (pool_mode) {
      if (gqa_kv_kvarn) {
        if (kt >= sink_rows && kt < rec_end) {
          const int32_t rec = int32_t((kt - sink_rows) >> KQ_KVARN_GROUP_SHIFT);
          if (rec != cur_pool_page) {
            cur_pool_page = rec;
            pool_page_ok = kq_pool_rec_ptrs_kvarn<D>(
                table,
                pm,
                pool_trow,
                rec,
                pool_max_pages,
                kv_head_idx,
                kvarn_k_bits,
                kvarn_v_bits,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15,
                krec_page_base,
                kax_page_base,
                vrec_page_base,
                vax_page_base);
          }
          if (!pool_page_ok) {
            const int64_t tile_lo = metal::max(kt, int64_t(lim_lo));
            const int64_t tile_hi = metal::min(kt + krem - 1, int64_t(lim));
            if (tile_lo <= tile_hi) {
              saw_bad_page = true;
            }
            kt += step;
            continue;
          }
        }
      } else {
        const int32_t p = int32_t(kt / pm.pool_page_rows);
        r_in_page = int(kt - int64_t(p) * pm.pool_page_rows);
        if (p != cur_pool_page) {
          cur_pool_page = p;
          pool_page_ok = kq_pool_page_ptrs<T, D>(
              table,
              pm,
              pool_trow,
              p,
              pool_max_pages,
              kv_head_idx,
              s0,
              s1,
              s2,
              s3,
              s4,
              s5,
              s6,
              s7,
              s8,
              s9,
              s10,
              s11,
              s12,
              s13,
              s14,
              s15,
              k_page_base,
              v_page_base);
        }
        if (!pool_page_ok) {
          const int64_t tile_lo = metal::max(kt, int64_t(lim_lo));
          const int64_t tile_hi = metal::min(kt + krem - 1, int64_t(lim));
          if (tile_lo <= tile_hi) {
            saw_bad_page = true;
          }
          kt += step;
          continue;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pool_mode && gqa_kv_kvarn) {
      const int r_min = int(metal::max(int64_t(0), raw_k0 - kt));
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem,
            stk + (size_t)srow0 * D,
            krem,
            flat_tid,
            kNWarps * 32,
            r_min);
      } else {
        const int c0 = int(kt - sink_rows) & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_k<T, BK, D, LDS>(
            KV_smem,
            krec_page_base,
            kax_page_base,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32,
            r_min);
      }
    } else if (pool_mode) {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem, k_page_base + size_t(r_in_page) * D, D, krem, flat_tid);
    } else if (gqa_kv_kvarn) {
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem, stk + (size_t)srow0 * D, krem, flat_tid, kNWarps * 32);
      } else {
        const int rk = int(kt - sink_rows);
        const int rec = rk >> KQ_KVARN_GROUP_SHIFT;
        const int c0 = rk & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_k<T, BK, D, LDS>(
            KV_smem,
            kwrec + (size_t)rec * k_seq_stride,
            kaxb + (size_t)rec * ks_seq_stride,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32);
      }
    } else {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem,
          kbase + (size_t)(kt - k0) * k_seq_stride,
          k_seq_stride,
          krem,
          flat_tid);
    }
    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial S over this half's 256 columns (row-major staging, swapped
    // fragment load strides).
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDH; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Ktile.template load<T, 1, 1, 1, LDS>(
          &KV_smem[sn * LDS + dh_half * DH + dd * kFragSize + sm]);
      simdgroup_barrier(mem_flags::mem_none);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        MMAFrag_t::mma(
            Stile.frag_at(0, ik),
            Qtile.frag_at(0, dd),
            Ktile.frag_at(0, ik),
            Stile.frag_at(0, ik));
      }
    }

    // Half-partial exchange; the scale folds into the read-back.
    if (dh_half == 0) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
          S_smem[row * BK + ik * kFragSize + sn + jj] =
              Stile.frag_at(0, ik)[jj];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (dh_half == 1) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
          S_smem[row * BK + ik * kFragSize + sn + jj] +=
              Stile.frag_at(0, ik)[jj];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        Stile.frag_at(0, ik)[jj] =
            S_smem[row * BK + ik * kFragSize + sn + jj] * scale2;
      }
    }

    // Mask. Only the split tail or a tile reaching past kL - qL can mask
    // anything; interior tiles skip the branch.
    const bool need_lo_mask =
        verify_has_window || (pool_mode && gqa_kv_kvarn && verify_has_starts);
    if (krem < BK || kt + BK - 1 > int64_t(lim_min) ||
        (need_lo_mask && kt < int64_t(lo_max))) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const int64_t kg = kt + ik * kFragSize + sn;
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
          if (kg + jj >= kt + krem || kg + jj > int64_t(lim) ||
              (need_lo_mask && kg + jj < int64_t(lim_lo))) {
            Stile.frag_at(0, ik)[jj] = Limits<float>::finite_min;
          }
        }
      }
    }

    // The exchange barriers already ordered every K read before this
    // overwrite; no extra barrier needed.
    if (pool_mode && gqa_kv_kvarn) {
      const int r_min = int(metal::max(int64_t(0), raw_k0 - kt));
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem,
            stv + (size_t)srow0 * D,
            krem,
            flat_tid,
            kNWarps * 32,
            r_min);
      } else {
        const int c0 = int(kt - sink_rows) & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_v<T, BK, D, LDS>(
            KV_smem,
            vrec_page_base,
            vax_page_base,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32,
            r_min);
      }
    } else if (pool_mode) {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem, v_page_base + size_t(r_in_page) * D, D, krem, flat_tid);
    } else if (gqa_kv_kvarn) {
      if (kt < sink_rows || kt >= rec_end) {
        const int srow0 =
            kt < sink_rows ? int(kt) : meta.live_row0 + int(kt - rec_end);
        kq_kvarn_stage_rows<T, BK, D, LDS>(
            KV_smem, stv + (size_t)srow0 * D, krem, flat_tid, kNWarps * 32);
      } else {
        const int rk = int(kt - sink_rows);
        const int rec = rk >> KQ_KVARN_GROUP_SHIFT;
        const int c0 = rk & (KQ_KVARN_GROUP - 1);
        kq_kvarn_stage_v<T, BK, D, LDS>(
            KV_smem,
            vwrec + (size_t)rec * v_seq_stride,
            vaxb + (size_t)rec * vs_seq_stride,
            c0,
            krem,
            flat_tid,
            int(simd_lid),
            kNWarps * 32);
      }
    } else {
      kq_fa_stage_rows<T, BK, D, LDS, kNWarps * 32>(
          KV_smem,
          vbase + (size_t)(kt - k0) * v_seq_stride,
          v_seq_stride,
          krem,
          flat_tid);
    }

    // Online softmax on this thread's row (registers only, overlapping the
    // V load); both halves compute identical stats from the combined S. A
    // row with no valid key yet keeps max at finite_min and zeroes its P
    // row instead of exponentiating.
    float new_max = max_score;
    Stile.template row_reduce<KQMaxOp>(&new_max);
    if (new_max > Limits<float>::finite_min) {
      Stile.template row_bin_op<KQExpSubOp>(&new_max);
      float factor = fast::exp2(max_score - new_max);
      float tile_sum = 0;
      Stile.template row_reduce<KQSumOp>(&tile_sum);
      sum_score = sum_score * factor + tile_sum;
      max_score = new_max;
      Otile.template row_bin_op<KQMulOp>(&factor);
    } else {
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] = 0;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O_half += P @ V[:, half]
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDH; id++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        Vtile.template load<T, 1, 1, LDS, 1>(
            &KV_smem
                [(ik * kFragSize + sm) * LDS + dh_half * DH + id * kFragSize +
                 sn]);
        MMAFrag_t::mma(
            Otile.frag_at(0, id),
            Stile.frag_at(0, ik),
            Vtile.frag_at(0, 0),
            Otile.frag_at(0, id));
      }
    }
    kt += step;
  }

  // Unnormalized partials, each half writing its own columns; the sn == 0
  // owner of half 0 writes the row stats (both halves hold identical
  // values), with the max converted to natural log for the shared merge.
  if (row < n_rows) {
    const float nanf = as_type<float>(0x7fc00000u);
    const bool bad = pool_mode && saw_bad_page;
    const size_t po =
        ((size_t)q_batch_head_idx * n_rows + row) * gqa_splits + split_idx;
    device float* orow = out + po * D + dh_half * DH + sn;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDH; id++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        orow[id * kFragSize + jj] = bad ? nanf : Otile.frag_at(0, id)[jj];
      }
    }
    if (dh_half == 0 && sn == 0) {
      sums[po] = bad ? nanf : sum_score;
      maxs[po] = bad
          ? nanf
          : (max_score == Limits<float>::finite_min ? Limits<float>::finite_min
                                                    : max_score * M_LN2_F);
    }
  }
}

// Merge the per-split partials; one simdgroup per (q-head, batch, query).
// Grid z is the query axis (1 at decode; q_len at verify width). Sinks are
// a per-q-head extra logit with no value row: they raise the global max and
// add exp(sink - max) to the denominator; a query's own sink applies at
// every verify position identically.
template <typename T, int D>
[[kernel]] void kq_sdpa_gqa_2pass_2(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    const device float* sinks [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& n_q_heads [[buffer(5)]],
    device float* out_lse [[buffer(6)]],
    const device float* partials2 [[buffer(7)]],
    const device float* sums2 [[buffer(8)]],
    const device float* maxs2 [[buffer(9)]],
    const constant int& cascade_splits [[buffer(10)]],
    const constant int& cascade_gqa [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int EPT = D / 32; // output elements per lane
  const int head_idx = tid.x;
  const int batch_idx = tid.y;
  const size_t base =
      ((size_t)batch_idx * n_q_heads + head_idx) * tpg.z + tid.z;

  partials += base * gqa_splits * D;
  sums += base * gqa_splits;
  maxs += base * gqa_splits;

  // Second set: fa folded layout with the query axis innermost,
  // row = ((kv*B + b)*gqa + g)*qL + t (tpg.z = qL; decode width -> t = 0).
  int splits2 = 0;
  if (gqa_cascade) {
    const int kv = head_idx / cascade_gqa;
    const int g = head_idx % cascade_gqa;
    const size_t row =
        (((size_t)kv * tpg.y + batch_idx) * cascade_gqa + g) * tpg.z + tid.z;
    splits2 = cascade_splits;
    partials2 += row * splits2 * D;
    sums2 += row * splits2;
    maxs2 += row * splits2;
  }

  threadgroup float ws[128];
  threadgroup float ws2[128];

  float m = Limits<float>::finite_min;
  bool any_nan = false;
  for (int s = simd_lid; s < gqa_splits; s += 32) {
    const float ms = maxs[s];
    if ((as_type<uint>(ms) & 0x7FFFFFFFu) > 0x7F800000u ||
        (as_type<uint>(sums[s]) & 0x7FFFFFFFu) > 0x7F800000u) {
      any_nan = true;
    }
    m = max(m, ms);
  }
  for (int s = simd_lid; s < splits2; s += 32) {
    const float ms = maxs2[s];
    if ((as_type<uint>(ms) & 0x7FFFFFFFu) > 0x7F800000u ||
        (as_type<uint>(sums2[s]) & 0x7FFFFFFFu) > 0x7F800000u) {
      any_nan = true;
    }
    m = max(m, ms);
  }
  any_nan = simd_any(any_nan);
  m = simd_max(m);
  if (gqa_has_sinks) {
    m = max(m, sinks[head_idx]);
  }

  float denom = 0;
  for (int s = simd_lid; s < gqa_splits; s += 32) {
    const float w = fast::exp(maxs[s] - m);
    ws[s] = w;
    denom += w * sums[s];
  }
  for (int s = simd_lid; s < splits2; s += 32) {
    const float w = fast::exp(maxs2[s] - m);
    ws2[s] = w;
    denom += w * sums2[s];
  }
  denom = simd_sum(denom);
  if (gqa_has_sinks) {
    denom += fast::exp(sinks[head_idx] - m);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc[EPT] = {0};
  for (int s = 0; s < gqa_splits; s++) {
    const float w = ws[s];
    for (short e = 0; e < EPT; e++) {
      acc[e] += w * partials[s * D + e * 32 + simd_lid];
    }
  }
  for (int s = 0; s < splits2; s++) {
    const float w = ws2[s];
    for (short e = 0; e < EPT; e++) {
      acc[e] += w * partials2[s * D + e * 32 + simd_lid];
    }
  }
  const float nanf = as_type<float>(0x7fc00000u);
  out += base * D;
  for (short e = 0; e < EPT; e++) {
    out[e * 32 + simd_lid] =
        static_cast<T>(any_nan ? nanf : (denom == 0 ? 0.0f : acc[e] / denom));
  }
  // Natural-log softmax normalizer (sinks included when present): the
  // cascade merge weight for combining disjoint key regions.
  if (gqa_write_lse && simd_lid == 0) {
    out_lse[base] =
        any_nan ? nanf : (denom == 0 ? -INFINITY : (fast::log(denom) + m));
  }
}

// Page-gathered staging for the block-sparse prefill kernel: staged row r
// reads global key row srow[r] (a 4-row page member resolved by the caller);
// srow[r] < 0 zero-fills (page padding or a tail row past the key length).
template <typename T, int BK, int D, int LDS, int NT>
METAL_FUNC void kq_fa_stage_rows_paged(
    threadgroup T* dst,
    const device T* src,
    size_t seq_stride,
    const threadgroup int* srow,
    int flat_tid) {
  using T4 = metal::vec<T, 4>;
  constexpr int D4 = D / 4;
  constexpr int LDS4 = LDS / 4;
  threadgroup T4* dst4 = (threadgroup T4*)dst;
  for (int i = flat_tid; i < BK * D4; i += NT) {
    const int r = i / D4;
    const int c = i - r * D4;
    const int g = srow[r];
    // Unconditional load (row 0 always exists) so the loads batch; a
    // padded row selects zero afterwards.
    const T4 v =
        ((const device T4*)(src + (size_t)metal::max(g, 0) * seq_stride))[c];
    dst4[r * LDS4 + c] = g >= 0 ? v : T4(T(0));
  }
}

// Index-gathered attention over a shared K/V latent (absorbed MLA decode
// with a sparse key selection): query j attends the key rows listed in
// idx[j, :], where a negative or out-of-range entry is a padded slot. The
// query tile is one BQ-head strip of one query (grid x strips of the head
// axis, grid y the query, grid z the key split), so every row of a tile
// walks the same list and one staged key tile serves BQ heads. The body is
// the d-split verify kernel above (BQ / 8 row strips x 2 head-dim halves)
// without the causal clamp (the list is already causal), the kvarn/q8
// operands and the V restage: K and V are one array, so the staged K tile
// serves P @ V. Partials land at row h * Q + j and the shared merge,
// launched over (Hq, 1, Q), writes [1, Hq, Q, D] in place.
template <typename T, int D, int BQ>
[[kernel]] void kq_sdpa_fa_indexed_2pass_1(
    const device T* queries [[buffer(0)]],
    const device int32_t* idx [[buffer(1)]],
    device float* out [[buffer(2)]],
    device float* sums [[buffer(3)]],
    device float* maxs [[buffer(4)]],
    const device int32_t* ends [[buffer(5)]],
    const constant KQSdpaFaIndexedMeta& meta [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pm [[buffer(9)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12)]],
    const device uint8_t* s3 [[buffer(13)]],
    const device uint8_t* s4 [[buffer(14)]],
    const device uint8_t* s5 [[buffer(15)]],
    const device uint8_t* s6 [[buffer(16)]],
    const device uint8_t* s7 [[buffer(17)]],
    const device uint8_t* s8 [[buffer(18)]],
    const device uint8_t* s9 [[buffer(19)]],
    const device uint8_t* s10 [[buffer(20)]],
    const device uint8_t* s11 [[buffer(21)]],
    const device uint8_t* s12 [[buffer(22)]],
    const device uint8_t* s13 [[buffer(23)]],
    const device uint8_t* s14 [[buffer(24)]],
    const device uint8_t* s15 [[buffer(25)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr int BK = 16; // keys staged per tile (full-D rows)
  constexpr int kNWarps = (BQ / 8) * 2; // row strips x head-dim halves
  constexpr int NT = kNWarps * 32;
  constexpr short kFragSize = 8;
  constexpr short TK = BK / kFragSize;
  constexpr short DH = D / 2;
  constexpr short TDH = DH / kFragSize;
  constexpr short kPad = 16 / sizeof(T);
  constexpr short LDS = D + kPad;
  constexpr int D4 = D / 4;
  constexpr int LDS4 = LDS / 4;
  using T4 = metal::vec<T, 4>;

  using MMAFrag_t = mlx::steel::BaseMMAFrag<float, kFragSize, kFragSize>;

  threadgroup T KV_smem[BK * LDS];
  threadgroup float S_smem[BQ * BK];
  threadgroup int idx_smem[BK];
  threadgroup int32_t row_ext_smem[BK];
  threadgroup uint64_t row_phys_smem[BK];

  const int N = meta.N;
  const int n_heads = meta.n_heads;
  const int n_queries = meta.n_queries;
  const float scale = meta.scale;
  const size_t kv_seq_stride = size_t(meta.kv_seq_stride);
  const device T* kv = reinterpret_cast<const device T*>(s0);

  int kv_len = meta.kv_len;
  int32_t trow = 0;
  int32_t max_pages = 0;
  bool saw_bad_page = false;
  if (pool_mode) {
    trow = params[pm.row_slot];
    const int32_t raw_end = meta.has_ends ? ends[0] : params[pm.len_slot];
    const int64_t max_tok = metal::min(
        int64_t(meta.kv_len), int64_t(pm.table_cols) * pm.pool_page_rows);
    const bool row_len_oob = trow < 0 || trow >= pm.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    saw_bad_page = row_len_oob;
    kv_len = row_len_oob ? 0 : int(raw_end);
    max_pages = kv_len > 0 ? ((kv_len - 1) / pm.pool_page_rows + 1) : 0;
  }

  const int h0 = int(tid.x) * BQ;
  const int query_idx = tid.y;
  const int split_idx = tid.z;
  const int rows_valid = min(BQ, n_heads - h0);

  const int chunk = ((N + gqa_splits * BK - 1) / (gqa_splits * BK)) * BK;
  const int k0 = split_idx * chunk;
  const int k1 = min(k0 + chunk, N);
  const device int32_t* idx_row = idx + (size_t)query_idx * N;

  const short dh_half = simd_gid & 1;
  const short strip = simd_gid >> 1;
  const short2 sc = MMAFrag_t::get_coord(simd_lid);
  const short sm = sc.y;
  const short sn = sc.x;
  const int row = int(strip) * kFragSize + sm;
  const int flat_tid = int(simd_gid) * 32 + int(simd_lid);

  // This half's Q columns of head h0 + row at query j (natural
  // [1, Hq, Q, D] layout; heads past n_heads zero-fill).
  mlx::steel::MMATile<float, 1, TDH, MMAFrag_t> Qtile;
  {
    const device T* qrow = queries +
        ((size_t)(h0 + row) * n_queries + query_idx) * D + dh_half * DH + sn;
    Qtile.template load_safe<T, 1, 1>(
        qrow, D, short2(DH - sn, rows_valid - row));
  }

  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Stile;
  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Ktile;
  mlx::steel::MMATile<float, 1, 1, MMAFrag_t> Vtile;
  mlx::steel::MMATile<float, 1, TDH, MMAFrag_t> Otile;
  Otile.clear();

  const float scale2 = scale * M_LOG2E_F;
  float max_score = Limits<float>::finite_min;
  float sum_score = 0;

  for (int kt = k0; kt < k1; kt += BK) {
    // Resolve this tile's slots (a padded, out-of-range or past-the-split
    // slot stages as zero and is masked), then stage the rows. The first
    // barrier orders the restage after the previous tile's P @ V.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flat_tid < BK) {
      const int slot = kt + flat_tid;
      const int g = slot < k1 ? int(idx_row[slot]) : -1;
      if (pool_mode) {
        if (g >= 0 && g < kv_len) {
          const int32_t p_phys = g / pm.pool_page_rows;
          const int32_t r_in_p = g - p_phys * pm.pool_page_rows;
          int32_t ext = 0;
          int32_t pslot = 0;
          if (kq_pool_resolve_page(
                  table, pm, trow, p_phys, max_pages, ext, pslot)) {
            idx_smem[flat_tid] = g;
            row_ext_smem[flat_tid] = ext;
            row_phys_smem[flat_tid] =
                uint64_t(pslot) * uint64_t(pm.pool_page_rows) +
                uint64_t(r_in_p);
          } else {
            idx_smem[flat_tid] = -2;
          }
        } else {
          idx_smem[flat_tid] = -1;
        }
      } else {
        idx_smem[flat_tid] = (g >= 0 && g < kv_len) ? g : -1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pool_mode) {
      for (int b = 0; b < BK; ++b) {
        if (idx_smem[b] == -2) {
          saw_bad_page = true;
        }
      }
      threadgroup T4* dst4 = (threadgroup T4*)KV_smem;
      for (int i = flat_tid; i < BK * D4; i += NT) {
        const int r = i / D4;
        const int c = i - r * D4;
        if (idx_smem[r] >= 0) {
          const int32_t ext = row_ext_smem[r];
          const int32_t ei = (pool_ext_class == 1) ? 0
              : (pool_ext_class == 4)              ? (ext & 3)
                                                   : (ext & 15);
          const device uint8_t* slab = kq_pool_select_slab(
              ext,
              s0,
              s1,
              s2,
              s3,
              s4,
              s5,
              s6,
              s7,
              s8,
              s9,
              s10,
              s11,
              s12,
              s13,
              s14,
              s15);
          const device T* src = reinterpret_cast<const device T*>(
                                    slab + pm.k_region_offsets[ei]) +
              row_phys_smem[r] * uint64_t(D);
          dst4[r * LDS4 + c] = ((const device T4*)src)[c];
        } else {
          dst4[r * LDS4 + c] = T4(T(0));
        }
      }
    } else {
      kq_fa_stage_rows_paged<T, BK, D, LDS, NT>(
          KV_smem, kv, kv_seq_stride, idx_smem, flat_tid);
    }
    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDH; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Ktile.template load<T, 1, 1, 1, LDS>(
          &KV_smem[sn * LDS + dh_half * DH + dd * kFragSize + sm]);
      simdgroup_barrier(mem_flags::mem_none);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        MMAFrag_t::mma(
            Stile.frag_at(0, ik),
            Qtile.frag_at(0, dd),
            Ktile.frag_at(0, ik),
            Stile.frag_at(0, ik));
      }
    }

    // Half-partial exchange; the scale folds into the read-back and a
    // padded slot masks there.
    if (dh_half == 0) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
          S_smem[row * BK + ik * kFragSize + sn + jj] =
              Stile.frag_at(0, ik)[jj];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (dh_half == 1) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
          S_smem[row * BK + ik * kFragSize + sn + jj] +=
              Stile.frag_at(0, ik)[jj];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        const short kk = ik * kFragSize + sn + jj;
        Stile.frag_at(0, ik)[jj] = idx_smem[kk] < 0
            ? Limits<float>::finite_min
            : S_smem[row * BK + kk] * scale2;
      }
    }

    // Online softmax on this thread's row; a row with no valid key yet
    // keeps max at finite_min and zeroes its P row.
    float new_max = max_score;
    Stile.template row_reduce<KQMaxOp>(&new_max);
    if (new_max > Limits<float>::finite_min) {
      Stile.template row_bin_op<KQExpSubOp>(&new_max);
      float factor = fast::exp2(max_score - new_max);
      float tile_sum = 0;
      Stile.template row_reduce<KQSumOp>(&tile_sum);
      sum_score = sum_score * factor + tile_sum;
      max_score = new_max;
      Otile.template row_bin_op<KQMulOp>(&factor);
    } else {
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] = 0;
      }
    }

    // O_half += P @ V[:, half] from the staged K rows (K == V).
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDH; id++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        Vtile.template load<T, 1, 1, LDS, 1>(
            &KV_smem
                [(ik * kFragSize + sm) * LDS + dh_half * DH + id * kFragSize +
                 sn]);
        MMAFrag_t::mma(
            Otile.frag_at(0, id),
            Stile.frag_at(0, ik),
            Vtile.frag_at(0, 0),
            Otile.frag_at(0, id));
      }
    }
  }

  if (row < rows_valid) {
    const size_t po =
        ((size_t)(h0 + row) * n_queries + query_idx) * gqa_splits + split_idx;
    const float nanf = as_type<float>(0x7fc00000u);
    const bool bad = pool_mode && saw_bad_page;
    device float* orow = out + po * D + dh_half * DH + sn;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDH; id++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        orow[id * kFragSize + jj] = bad ? nanf : Otile.frag_at(0, id)[jj];
      }
    }
    if (dh_half == 0 && sn == 0) {
      sums[po] = bad ? nanf : sum_score;
      maxs[po] = bad
          ? nanf
          : (max_score == Limits<float>::finite_min ? Limits<float>::finite_min
                                                    : max_score * M_LN2_F);
    }
  }
}

// Block-sparse FA prefill (QSA selection): one threadgroup per
// (kv-head, QT-query window). The caller folds the GQA group into the rows
// -- q [B, Hq, L, D] becomes [B, Hkv, n_qt, GQA*QT, D] with kv-major heads
// -- and hands every window its own page list: the 4-row key blocks any of
// its QT queries selected, plus the window's causal tail span, padded past
// counts[qt] with -1. pmask mirrors the list with a per-page membership
// bitmask (bit qi set = query qi of the window selected the page). The
// kernel walks ONLY the listed pages through the steel MMA tile. A key
// counts for a row when its page's membership bit is set for the row's
// query (the builder only sets bits for blocks complete at that query, so
// no causal check) or when it lies in the query's own incomplete tail
// block (block id (pos+1)/4, keys <= pos). Single pass: every window's
// page list is walked by one threadgroup, the online softmax normalizes in
// registers and the output stores in T dtype in the folded layout. Every
// real row attends at least its own token, so the row sum is never zero.
//
// SPLIT: grid z is a split of every window's page list (contiguous runs of
// whole tiles, tpg.z splits, B == 1). Each threadgroup stores its rows'
// unnormalized float partials, sum and natural-log max at
// row * splits + split of the folded rows for kq_sdpa_gqa_2pass_2, which
// writes the folded output. More threadgroups when a chunk has few windows
// over a long key list.
template <typename T, int D, int QT = 4, int GQA = 12, bool SPLIT = false>
[[kernel]] void kq_sdpa_bs_prefill(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& S [[buffer(4)]],
    const constant size_t& k_head_stride [[buffer(5)]],
    const constant size_t& k_seq_stride [[buffer(6)]],
    const constant size_t& v_head_stride [[buffer(7)]],
    const constant size_t& v_seq_stride [[buffer(8)]],
    const constant float& scale [[buffer(9)]],
    const constant int& offset [[buffer(10)]],
    const constant int& max_pages [[buffer(11)]],
    const device int* pages [[buffer(12)]],
    const device ushort* pmask [[buffer(13)]],
    const device int* counts [[buffer(14)]],
    device float* partials [[buffer(15)]],
    device float* psums [[buffer(16)]],
    device float* pmaxs [[buffer(17)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr int BQ = GQA * QT;
  constexpr int BK = 32;
  constexpr int PPT = BK / 4; // pages staged per tile
  constexpr short kFragSize = 8;
  constexpr short TK = BK / kFragSize;
  constexpr short TD = D / kFragSize;
  constexpr short kPad = 16 / sizeof(T);
  constexpr short LDS = D + kPad;
  constexpr int kNWarps = BQ / kFragSize;

  using MMAFrag_t = mlx::steel::BaseMMAFrag<float, kFragSize, kFragSize>;

  threadgroup T KV_smem[BK * LDS];
  threadgroup int srow[BK];
  threadgroup ushort spm[PPT];

  const int kv_head_idx = tid.x;
  const int qt = tid.y;
  const int batch_idx = SPLIT ? 0 : int(tid.z);
  const int num_kv_heads = tpg.x;
  const int n_qt = tpg.y;
  const size_t kv_hb = (size_t)(batch_idx * num_kv_heads + kv_head_idx);
  const device T* kbase = keys + kv_hb * k_head_stride;
  const device T* vbase = values + kv_hb * v_head_stride;
  // Page lists are per query window, shared across batch and kv heads
  // (selection is per query); the host currently restricts to B == 1.
  const device int* prow = pages + (size_t)qt * max_pages;
  const device ushort* pmrow = pmask + (size_t)qt * max_pages;
  const int cnt = counts[qt];
  int t_lo = 0;
  int t_hi = cnt;
  if (SPLIT) {
    // Whole tiles, so every split but the last ends on a tile edge and the
    // page reads below keep their pi < cnt guard.
    const int n_tiles = (cnt + PPT - 1) / PPT;
    const int splits = int(tpg.z);
    const int s = int(tid.z);
    t_lo = (n_tiles * s / splits) * PPT;
    t_hi = min(cnt, (n_tiles * (s + 1) / splits) * PPT);
  }

  const short2 sc = MMAFrag_t::get_coord(simd_lid);
  const short sm = sc.y;
  const short sn = sc.x;
  const int row = int(simd_gid) * kFragSize + sm;
  const int flat_tid = int(simd_gid) * 32 + int(simd_lid);
  const int pos = offset + qt * QT + (row % QT);
  const int tail_lo = ((pos + 1) / 4) * 4;
  const ushort qbit = ushort(1) << (row % QT);

  mlx::steel::MMATile<float, 1, TD, MMAFrag_t> Qtile;
  {
    const device T* qrow =
        queries + (((size_t)kv_hb * n_qt + qt) * BQ + row) * D + sn;
    Qtile.template load_safe<T, 1, 1>(qrow, D, short2(D - sn, BQ - row));
  }

  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Stile;
  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Ktile;
  mlx::steel::MMATile<float, 1, 1, MMAFrag_t> Vtile;
  mlx::steel::MMATile<float, 1, TD, MMAFrag_t> Otile;
  Otile.clear();

  const float scale2 = scale * M_LOG2E_F;
  float max_score = Limits<float>::finite_min;
  float sum_score = 0;

  for (int t0 = t_lo; t0 < t_hi; t0 += PPT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Resolve this tile's staged row sources and membership masks.
    if (flat_tid < BK) {
      const int pi = t0 + flat_tid / 4;
      const int pg = pi < cnt ? prow[pi] : -1;
      const int g = pg < 0 ? -1 : pg * 4 + (flat_tid % 4);
      srow[flat_tid] = (g >= 0 && g < S) ? g : -1;
      if ((flat_tid & 3) == 0) {
        spm[flat_tid / 4] = pi < cnt ? pmrow[pi] : ushort(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kq_fa_stage_rows_paged<T, BK, D, LDS, kNWarps * 32>(
        KV_smem, kbase, k_seq_stride, srow, flat_tid);
    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S = Q @ K^T (K staged row-major; transposed fragment load).
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Ktile.template load<T, 1, 1, 1, LDS>(
          &KV_smem[sn * LDS + dd * kFragSize + sm]);
      simdgroup_barrier(mem_flags::mem_none);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        MMAFrag_t::mma(
            Stile.frag_at(0, ik),
            Qtile.frag_at(0, dd),
            Ktile.frag_at(0, ik),
            Stile.frag_at(0, ik));
      }
    }

    // Scale, then per-(row, key) block-sparse mask -- every tile masks.
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale2;
    }
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      const int c = ik * kFragSize + sn;
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        const int g = srow[c + jj];
        const bool member = (spm[(c + jj) >> 2] & qbit) != 0;
        if (g < 0 || !(member || (g >= tail_lo && g <= pos))) {
          Stile.frag_at(0, ik)[jj] = Limits<float>::finite_min;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    kq_fa_stage_rows_paged<T, BK, D, LDS, kNWarps * 32>(
        KV_smem, vbase, v_seq_stride, srow, flat_tid);

    // Online softmax on this thread's row (registers only, overlapping the
    // V load). A tile with no valid key for the row zeroes its P row.
    float new_max = max_score;
    Stile.template row_reduce<KQMaxOp>(&new_max);
    if (new_max > Limits<float>::finite_min) {
      Stile.template row_bin_op<KQExpSubOp>(&new_max);
      float factor = fast::exp2(max_score - new_max);
      float tile_sum = 0;
      Stile.template row_reduce<KQSumOp>(&tile_sum);
      sum_score = sum_score * factor + tile_sum;
      max_score = new_max;
      Otile.template row_bin_op<KQMulOp>(&factor);
    } else {
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] = 0;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O += P @ V
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        Vtile.template load<T, 1, 1, LDS, 1>(
            &KV_smem[(ik * kFragSize + sm) * LDS + id * kFragSize + sn]);
        MMAFrag_t::mma(
            Otile.frag_at(0, id),
            Stile.frag_at(0, ik),
            Vtile.frag_at(0, 0),
            Otile.frag_at(0, id));
      }
    }
  }

  if (SPLIT) {
    const size_t po = (((size_t)kv_hb * n_qt + qt) * BQ + row) * tpg.z + tid.z;
    device float* prow_out = partials + po * D + sn;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        prow_out[id * kFragSize + jj] = Otile.frag_at(0, id)[jj];
      }
    }
    if (sn == 0) {
      psums[po] = sum_score;
      pmaxs[po] = max_score == Limits<float>::finite_min
          ? Limits<float>::finite_min
          : max_score * M_LN2_F;
    }
    return;
  }

  // Normalize in registers and store in the folded layout.
  const float inv = sum_score > 0 ? 1.0f / sum_score : 0.0f;
  device T* orow = out + (((size_t)kv_hb * n_qt + qt) * BQ + row) * D + sn;
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TD; id++) {
    STEEL_PRAGMA_UNROLL
    for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
      orow[id * kFragSize + jj] = T(Otile.frag_at(0, id)[jj] * inv);
    }
  }
}

// Shared-tile pass 1 of sdpa_paged_rows: a window of pm.win queries walks
// the union of its page lists once, so a K/V tile any of them selected is
// staged once for all of them. Grid (n_kv_heads, B * windows, gqa_splits),
// one threadgroup of 8-row MMA strips over the window's gqa * win rows
// (head-major, query fastest). Split z owns every gqa_splits-th run of BK /
// PR pages of the key axis. KQ_PR_UNION_MAX of its pages at a time, it
// marks in threadgroup memory which queries listed each page (tail_page
// adds each query's page ends / PR), compacts the
// marked pages, and walks them BK rows a tile through S = Q K^T and
// O += P V on simdgroup matrices. A key counts for a row when its page is
// marked for the row's query and it lies below the query's end. Partials
// [B, Hq, q_len, gqa_splits, D] merge through kq_sdpa_gqa_2pass_2, as the
// per-query form's do.
// Stages BK key rows of the shared-tile paged rows kernel: staged row r
// reads key row srow[r] from the base (below base_len) or the tail, and a
// negative srow[r] zero-fills. The load is unconditional, from a clamped row,
// so a thread's loads batch.
template <typename T, int D, int BK, int LDS>
METAL_FUNC void kq_pr_stage_rows(
    threadgroup metal::vec<T, 4>* dst4,
    const device T* base,
    ulong base_seq,
    const device T* tail,
    ulong tail_seq,
    int base_len,
    const threadgroup int* srow,
    int flat,
    int NT) {
  using T4 = metal::vec<T, 4>;
  constexpr int D4 = D / 4;
  constexpr int LDS4 = LDS / 4;
#pragma unroll(4)
  for (int i = flat; i < BK * D4; i += NT) {
    const int r = i / D4;
    const int c = i - r * D4;
    const int kg = srow[r];
    const int kc = metal::max(kg, 0);
    const device T* src = kc < base_len
        ? base + (size_t)kc * base_seq
        : tail + (size_t)(kc - base_len) * tail_seq;
    const T4 x = ((const device T4*)src)[c];
    dst4[r * LDS4 + c] = kg >= 0 ? x : T4(T(0));
  }
}

template <typename T, int D, int PR>
[[kernel]] void kq_sdpa_paged_rows_u(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* pages [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const constant KQPagedRowsMeta& pm [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pool_meta [[buffer(9)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12)]],
    const device uint8_t* s3 [[buffer(13)]],
    const device uint8_t* s4 [[buffer(14)]],
    const device uint8_t* s5 [[buffer(15)]],
    const device uint8_t* s6 [[buffer(16)]],
    const device uint8_t* s7 [[buffer(17)]],
    const device uint8_t* s8 [[buffer(18)]],
    const device uint8_t* s9 [[buffer(19)]],
    const device uint8_t* s10 [[buffer(20)]],
    const device uint8_t* s11 [[buffer(21)]],
    const device uint8_t* s12 [[buffer(22)]],
    const device uint8_t* s13 [[buffer(23)]],
    const device uint8_t* s14 [[buffer(24)]],
    const device uint8_t* s15 [[buffer(25)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr int BK = 32;
  constexpr int PPT = BK / PR; // pages staged per tile
  constexpr short kFragSize = 8;
  constexpr short TK = BK / kFragSize;
  constexpr short TD = D / kFragSize;
  constexpr short kPad = 16 / sizeof(T);
  constexpr short LDS = D + kPad;
  constexpr int D4 = D / 4;
  constexpr int LDS4 = LDS / 4;
  using T4 = metal::vec<T, 4>;
  using MMAFrag_t = mlx::steel::BaseMMAFrag<float, kFragSize, kFragSize>;

  threadgroup T KV_smem[BK * LDS];
  threadgroup atomic_uint marks[KQ_PR_UNION_MAX];
  // Bucket-scan mode stores ulist[0..KQ_PR_UNION_MAX-1] and
  // umask[KQ_PR_UNION_MAX..2*KQ_PR_UNION_MAX-1]. Deep-context bitonic union
  // packs (pg << 4) | mask into ubuf[0..2051] in one O(1)-depth pass.
  constexpr int kBitonicMax = 2048;
  static_assert(
      kBitonicMax + 4 >= 2 * KQ_PR_UNION_MAX,
      "ubuf must fit both bucket-scan and bitonic union layouts");
  threadgroup uint ubuf[kBitonicMax + 4];
  threadgroup int srow[BK];
  threadgroup uint spm[PPT];
  threadgroup int ucount[1];
  threadgroup int32_t sp_ext[PPT];
  threadgroup uint64_t sp_r0[PPT];
  threadgroup uchar sp_ok[PPT];

  const int nq = pm.q_len;
  const int W = pm.win;
  const int G = pm.gqa;
  const int n_win = (nq + W - 1) / W;
  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y / n_win;
  const int l0 = (tid.y % n_win) * W;
  const int wl = min(W, nq - l0); // queries in this window
  const int split_idx = tid.z;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * G;
  const int N = pm.N;
  const int n_pages = pm.n_pages;
  const int n_all = n_pages + pm.tail_page;
  const int base_len = pm.base_len;
  const int flat = int(simd_gid) * 32 + int(simd_lid);
  const int NT = int(tptg.x * tptg.y);

  const device int* plist = pages +
      ((size_t)(batch_idx * pm.page_heads +
                (pm.page_heads > 1 ? kv_head_idx : 0)) *
       nq) *
          n_pages;
  const device int* wends = ends + batch_idx * nq;
  const int32_t trow = pool_mode ? params[pool_meta.row_slot + batch_idx] : 0;
  const int64_t max_tok = pool_mode
      ? metal::min(
            int64_t(N),
            int64_t(pool_meta.table_cols) * pool_meta.pool_page_rows)
      : int64_t(N);
  auto q_end_at = [&](int l_idx, thread bool& oob) -> int {
    if (pool_mode) {
      const int32_t raw_e =
          pm.has_ends ? wends[l_idx] : params[pool_meta.len_slot + batch_idx];
      oob = trow < 0 || trow >= pool_meta.table_rows || int64_t(raw_e) < 0 ||
          int64_t(raw_e) > max_tok;
      return oob ? 0 : int(raw_e);
    }
    oob = false;
    return wends[l_idx];
  };
  // Rows at or past the window's last end belong to no query of it: they
  // zero-fill, so a spare row of the buffers is never read.
  int wend = 0;
  for (int j = 0; j < wl; j++) {
    bool tmp_oob = false;
    wend = max(wend, q_end_at(l0 + j, tmp_oob));
  }
  const int row_end = min(wend, N);
  const int32_t win_max_pages = (pool_mode && row_end > 0)
      ? ((row_end - 1) / pool_meta.pool_page_rows + 1)
      : 0;

  // This split's pages: every gqa_splits-th run of PPT pages (a tile's
  // worth), so a split's share of a clustered selection stays even. Slot
  // i of the split is page (i / PPT) * PPT * gqa_splits + split * PPT +
  // i % PPT. The split walks its slots KQ_PR_UNION_MAX at a time in key
  // order, so its tiles, and the order it adds them in, are the same for
  // any key capacity: where the base ends and how many spare rows the tails
  // hold change no bit. In pool_mode, bounding NP by row_end avoids scanning
  // millions of empty rounds when max_kv_len is near INT32_MAX.
  const int np_tok = pool_mode ? row_end : N;
  const int NP = np_tok > 0 ? ((np_tok - 1) / PR + 1) : 0;
  const int n_gran = (NP + PPT - 1) / PPT;
  const int nr = ((n_gran + gqa_splits - 1) / gqa_splits) * PPT;
  const int stride = PPT * gqa_splits;

  // This thread's fragment row: head g of the group, window query lq.
  const short2 sc = MMAFrag_t::get_coord(simd_lid);
  const short sm = sc.y;
  const short sn = sc.x;
  const int row = int(simd_gid) * kFragSize + sm;
  const int n_rows = G * wl;
  const bool live = row < n_rows;
  // Strips past the rows only stage tiles.
  const bool strip_live = int(simd_gid) * kFragSize < n_rows;
  const int rr = live ? row : 0;
  const int g = rr / wl;
  const int lq = rr - g * wl;
  const int l = l0 + lq;
  const uint qbit = 1u << lq;
  bool my_oob = false;
  const int my_end = q_end_at(l, my_oob);
  const int lim = min(my_end, N) - 1;
  bool saw_bad_page = pool_mode && my_oob;
  const int qh = kv_head_idx * G + g;
  const size_t qrow_idx = (size_t)(batch_idx * num_q_heads + qh) * nq + l;

  mlx::steel::MMATile<float, 1, TD, MMAFrag_t> Qtile;
  Qtile.template load_safe<T, 1, 1>(
      queries + qrow_idx * D + sn, D, short2(D - sn, live ? 1 : 0));

  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Stile;
  mlx::steel::MMATile<float, 1, TK, MMAFrag_t> Ktile;
  mlx::steel::MMATile<float, 1, 1, MMAFrag_t> Vtile;
  mlx::steel::MMATile<float, 1, TD, MMAFrag_t> Otile;
  Otile.clear();

  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device T* keys_tail = reinterpret_cast<const device T*>(s2);
  const device T* values_tail = reinterpret_cast<const device T*>(s3);
  const device T* kbase =
      keys + batch_idx * pm.k_batch + (size_t)kv_head_idx * pm.k_head;
  const device T* vbase =
      values + batch_idx * pm.v_batch + (size_t)kv_head_idx * pm.v_head;
  const device T* ktail =
      keys_tail + batch_idx * pm.kt_batch + (size_t)kv_head_idx * pm.kt_head;
  const device T* vtail =
      values_tail + batch_idx * pm.vt_batch + (size_t)kv_head_idx * pm.vt_head;

  const float scale2 = pm.scale * M_LOG2E_F;
  float max_score = Limits<float>::finite_min;
  float sum_score = 0;
  threadgroup T4* kv4 = (threadgroup T4*)KV_smem;

  const bool use_bitonic = nr > 2 * KQ_PR_UNION_MAX && W <= 4 &&
      wl * n_pages <= kBitonicMax && NP < (1 << 27);

  for (int r0 = 0; r0 < nr; r0 += KQ_PR_UNION_MAX) {
    if (use_bitonic) {
      if (flat == 0) {
        atomic_store_explicit(&marks[0], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = flat; i < wl * n_pages; i += NT) {
        const int mq = i / n_pages;
        const int pi = i - mq * n_pages;
        const int pg = plist[(size_t)(l0 + mq) * n_pages + pi];
        if (pg >= 0 && pg < NP && (pg / PPT) % gqa_splits == split_idx) {
          const uint pos =
              atomic_fetch_add_explicit(&marks[0], 1u, memory_order_relaxed);
          ubuf[pos] = (uint(pg) << 4) | (1u << mq);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int m = int(atomic_load_explicit(&marks[0], memory_order_relaxed));
      int p2 = m > 0 ? 1 : 0;
      while (p2 < m) {
        p2 <<= 1;
      }
      for (int i = m + flat; i < p2; i += NT) {
        ubuf[i] = 0xFFFFFFFFu;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          for (int pair = flat; pair < (p2 >> 1); pair += NT) {
            const int low = pair & (j - 1);
            const int idx = ((pair - low) << 1) | low;
            const int ixj = idx | j;
            const bool asc = (idx & k) == 0;
            const uint a = ubuf[idx];
            const uint b = ubuf[ixj];
            if ((a > b) == asc) {
              ubuf[idx] = b;
              ubuf[ixj] = a;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      if (flat == 0) {
        int out_n = 0;
        for (int i = 0; i < m; ++i) {
          const uint v = ubuf[i];
          const uint pg = v >> 4;
          if (out_n > 0 && (ubuf[out_n - 1] >> 4) == pg) {
            ubuf[out_n - 1] |= (v & 0xFu);
          } else {
            ubuf[out_n++] = v;
          }
        }
        if (pm.tail_page) {
          for (int mq = 0; mq < wl; ++mq) {
            bool tmp_oob = false;
            const int qe = q_end_at(l0 + mq, tmp_oob);
            const int pg = qe / PR;
            if (pg >= 0 && pg < NP && (pg / PPT) % gqa_splits == split_idx) {
              const uint bit = 1u << mq;
              int lo = 0;
              int hi = out_n;
              while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if ((ubuf[mid] >> 4) < uint(pg)) {
                  lo = mid + 1;
                } else {
                  hi = mid;
                }
              }
              if (lo < out_n && (ubuf[lo] >> 4) == uint(pg)) {
                ubuf[lo] |= bit;
              } else {
                for (int s = out_n; s > lo; --s) {
                  ubuf[s] = ubuf[s - 1];
                }
                ubuf[lo] = (uint(pg) << 4) | bit;
                out_n++;
              }
            }
          }
        }
        ucount[0] = out_n;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      const int rn = min(nr - r0, KQ_PR_UNION_MAX);
      // Mark, per page of the round, which of the window's queries listed it.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = flat; i < rn; i += NT) {
        atomic_store_explicit(&marks[i], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = flat; i < wl * n_all; i += NT) {
        const int mq = i / n_all;
        const int pi = i - mq * n_all;
        const int ml = l0 + mq;
        bool tmp_oob = false;
        const int pg = pi < n_pages ? plist[(size_t)ml * n_pages + pi]
                                    : q_end_at(ml, tmp_oob) / PR;
        if (pg >= 0 && pg < NP && (pg / PPT) % gqa_splits == split_idx) {
          const int slot = (pg / stride) * PPT + pg % PPT - r0;
          if (slot >= 0 && slot < rn) {
            atomic_fetch_or_explicit(
                &marks[slot], 1u << mq, memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Compact the marked pages, in key order.
      if (simd_gid == 0) {
        int base = 0;
        for (int j0 = 0; j0 < rn; j0 += 32) {
          const int i = j0 + int(simd_lid);
          const uint m = i < rn
              ? atomic_load_explicit(&marks[i], memory_order_relaxed)
              : 0u;
          const int hit = m != 0u ? 1 : 0;
          const int at = base + simd_prefix_exclusive_sum(hit);
          if (hit) {
            const int si = r0 + i;
            ubuf[at] = uint((si / PPT) * stride + split_idx * PPT + si % PPT);
            ubuf[KQ_PR_UNION_MAX + at] = m;
          }
          base += simd_sum(hit);
        }
        if (simd_lid == 0) {
          ucount[0] = base;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int cnt = ucount[0];

    for (int t0 = 0; t0 < cnt; t0 += PPT) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (flat < BK) {
        const int pi = t0 + flat / PR;
        const int pg =
            pi < cnt ? (use_bitonic ? int(ubuf[pi] >> 4) : int(ubuf[pi])) : -1;
        const int kg = pg * PR + flat % PR;
        srow[flat] = (pg >= 0 && kg < row_end) ? kg : -1;
        if (flat % PR == 0) {
          const int sl = flat / PR;
          spm[sl] = pi < cnt
              ? (use_bitonic ? (ubuf[pi] & 0xFu) : ubuf[KQ_PR_UNION_MAX + pi])
              : 0u;
          if (pool_mode) {
            if (pg >= 0 && pg * PR < row_end) {
              const int32_t p_phys = (pg * PR) / pool_meta.pool_page_rows;
              const int32_t r0_phys =
                  pg * PR - p_phys * pool_meta.pool_page_rows;
              int32_t ext = 0;
              int32_t pslot = 0;
              if (kq_pool_resolve_page(
                      table,
                      pool_meta,
                      trow,
                      p_phys,
                      win_max_pages,
                      ext,
                      pslot)) {
                sp_ok[sl] = 1u;
                sp_ext[sl] = ext;
                sp_r0[sl] =
                    uint64_t(pslot) * uint64_t(pool_meta.pool_page_rows) +
                    uint64_t(r0_phys);
              } else {
                sp_ok[sl] = 0u;
              }
            } else {
              sp_ok[sl] = 2u;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (pool_mode) {
        for (short sl = 0; sl < PPT; sl++) {
          if (sp_ok[sl] == 0u && (spm[sl] & qbit) != 0u) {
            const int kg0 = srow[sl * PR];
            if (kg0 >= 0 && kg0 <= lim) {
              saw_bad_page = true;
            }
          }
        }
        for (int i = flat; i < BK * D4; i += NT) {
          const int r = i / D4;
          const int c = i - r * D4;
          const int sl = r / PR;
          if (srow[r] >= 0 && sp_ok[sl] == 1u) {
            const int32_t ext = sp_ext[sl];
            const int32_t ei = (pool_ext_class == 1) ? 0
                : (pool_ext_class == 4)              ? (ext & 3)
                                                     : (ext & 15);
            const device uint8_t* slab = kq_pool_select_slab(
                ext,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15);
            const uint64_t phys_row = sp_r0[sl] + uint64_t(r % PR);
            const uint64_t elem_off =
                (uint64_t(kv_head_idx) * pool_meta.extent_rows[ei] + phys_row) *
                uint64_t(D);
            const device T* src = reinterpret_cast<const device T*>(
                                      slab + pool_meta.k_region_offsets[ei]) +
                elem_off;
            kv4[r * LDS4 + c] = ((const device T4*)src)[c];
          } else {
            kv4[r * LDS4 + c] = T4(T(0));
          }
        }
      } else {
        kq_pr_stage_rows<T, D, BK, LDS>(
            kv4, kbase, pm.k_seq, ktail, pm.kt_seq, base_len, srow, flat, NT);
      }
      Stile.clear();
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (strip_live) {
        STEEL_PRAGMA_UNROLL
        for (short dd = 0; dd < TD; dd++) {
          simdgroup_barrier(mem_flags::mem_none);
          Ktile.template load<T, 1, 1, 1, LDS>(
              &KV_smem[sn * LDS + dd * kFragSize + sm]);
          simdgroup_barrier(mem_flags::mem_none);
          STEEL_PRAGMA_UNROLL
          for (short ik = 0; ik < TK; ik++) {
            MMAFrag_t::mma(
                Stile.frag_at(0, ik),
                Qtile.frag_at(0, dd),
                Ktile.frag_at(0, ik),
                Stile.frag_at(0, ik));
          }
        }
      }

      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] *= scale2;
      }
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const int c = ik * kFragSize + sn;
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
          const int kg = srow[c + jj];
          const bool member = (spm[(c + jj) / PR] & qbit) != 0u;
          if (kg < 0 || kg > lim || !member) {
            Stile.frag_at(0, ik)[jj] = Limits<float>::finite_min;
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (pool_mode) {
        for (int i = flat; i < BK * D4; i += NT) {
          const int r = i / D4;
          const int c = i - r * D4;
          const int sl = r / PR;
          if (srow[r] >= 0 && sp_ok[sl] == 1u) {
            const int32_t ext = sp_ext[sl];
            const int32_t ei = (pool_ext_class == 1) ? 0
                : (pool_ext_class == 4)              ? (ext & 3)
                                                     : (ext & 15);
            const device uint8_t* slab = kq_pool_select_slab(
                ext,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15);
            const uint64_t phys_row = sp_r0[sl] + uint64_t(r % PR);
            const uint64_t elem_off =
                (uint64_t(kv_head_idx) * pool_meta.extent_rows[ei] + phys_row) *
                uint64_t(D);
            const device T* src = reinterpret_cast<const device T*>(
                                      slab + pool_meta.v_region_offsets[ei]) +
                elem_off;
            kv4[r * LDS4 + c] = ((const device T4*)src)[c];
          } else {
            kv4[r * LDS4 + c] = T4(T(0));
          }
        }
      } else {
        kq_pr_stage_rows<T, D, BK, LDS>(
            kv4, vbase, pm.v_seq, vtail, pm.vt_seq, base_len, srow, flat, NT);
      }

      // Online softmax in exp2 space; a tile with no key for the row zeroes
      // its P row.
      float new_max = max_score;
      Stile.template row_reduce<KQMaxOp>(&new_max);
      if (new_max > Limits<float>::finite_min) {
        Stile.template row_bin_op<KQExpSubOp>(&new_max);
        float factor = fast::exp2(max_score - new_max);
        float tile_sum = 0;
        Stile.template row_reduce<KQSumOp>(&tile_sum);
        sum_score = sum_score * factor + tile_sum;
        max_score = new_max;
        Otile.template row_bin_op<KQMulOp>(&factor);
      } else {
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
          Stile.elems()[ii] = 0;
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!strip_live) {
        continue;
      }
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TD; id++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          Vtile.template load<T, 1, 1, LDS, 1>(
              &KV_smem[(ik * kFragSize + sm) * LDS + id * kFragSize + sn]);
          MMAFrag_t::mma(
              Otile.frag_at(0, id),
              Stile.frag_at(0, ik),
              Vtile.frag_at(0, 0),
              Otile.frag_at(0, id));
        }
      }
    }
    if (use_bitonic) {
      break;
    }
  }

  if (live) {
    const size_t po = qrow_idx * gqa_splits + split_idx;
    const float nanf = as_type<float>(0x7fc00000u);
    const bool bad = pool_mode && saw_bad_page;
    device float* orow = out + po * D + sn;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_t::kElemCols; jj++) {
        orow[id * kFragSize + jj] = bad ? nanf : Otile.frag_at(0, id)[jj];
      }
    }
    if (sn == 0) {
      sums[po] = bad ? nanf : sum_score;
      maxs[po] = bad
          ? nanf
          : (max_score == Limits<float>::finite_min ? Limits<float>::finite_min
                                                    : max_score * M_LN2_F);
    }
  }
}
