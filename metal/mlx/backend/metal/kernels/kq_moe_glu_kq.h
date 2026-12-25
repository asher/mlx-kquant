// Fused MoE gather kernels for K-quant codecs, decode-shaped (one activation
// row per gathered expert row). K-quant counterpart of kq_moe_glu.h (mxfp4):
//
//   kq_<codec>_moe_glu_gather:  out = act(gate(x)) * up(x) in ONE dispatch --
//     both expert matvecs share each activation load and the GLU epilogue
//     replaces the gather/act/mul kernel chain. No biases (K-quant MoE
//     checkpoints in the wild carry none); ACT selects the activation.
//   kq_<codec>_gather_qmv:  a gathered matvec (the down projection), one
//     activation row per (token, expert-slot).
//   kq_<codec>_moe_glu_gather_shexp:  moe_glu_gather with the shared expert
//     folded in as NS extra grid rows (tid.y == R + j reads rows
//     [j N, (j + 1) N) of the 2-D shexp gate/up tensors [NS N, row bytes]
//     instead of the expert stack); out is [T, R + NS, N].
//   kq_<codec>_gather_qmv_mix:  down projection with the routing mix folded
//     in: one threadgroup accumulates all S slots (the last NS = shared
//     expert, slot R + j reading columns [j K, (j + 1) K) of the shared down
//     tensor [N, row bytes of NS K]) weighted by scores[t, s] in f32,
//     writing [T, N] directly -- no [T, R, N] intermediate and no
//     mul/sum/add glue kernels.
//
// Weights are GGUF wire bytes (n_experts, out_dims, bytes_per_row), the same
// layout KQuantSwitchLinear stores and kq.gather_qmm reads. Inner loops mirror
// the per-codec kq_<codec>_qmv_fast_impl thread mappings exactly (bit-exact
// dequant); only the row addressing (expert offset) and the epilogue differ.
//
// Grid: (N / 8, R, T) threadgroups of (32, 2, 1); R = expert slots per token,
// T = tokens. Each threadgroup computes 8 output rows (2 simdgroups x 4).
// Alignment: q6_k requires K % 256 == 0 (superblock); q8_0 uses the fast-path
// mapping and requires K % 256 == 0 as well (validated host-side).

#include "mlx/backend/metal/kernels/kq_shape.h"
#include "mlx/backend/metal/kernels/kq_x16.h"

// An expert id with this bit set names no expert (absent=True on the
// host): the GLU writes zeros for its pair and the score-mixed down adds
// nothing for its slot. The plain, dedupe, loop and slot-parallel GLU and
// mix_ns kernels honor it, Ext and qf alike; the host keeps the grouped,
// tile and half forms off.
#define KQ_MOE_ABSENT_ID 0x80000000u

// Activation selector (epilogue): out = act(g) * u.
#define KQ_GLU_ACT_SILU 0
#define KQ_GLU_ACT_GELU 1
#define KQ_GLU_ACT_SILU_LIMIT 2
#define KQ_GLU_ACT_SWIGLU_CLAMP 3
// A kernel compiled once for silu, gelu and silu_limit takes KQ_GLU_ACT_FC,
// and function constant 391 (kq_glu_act) picks the activation when the
// pipeline is built. The host names such a kernel "act" in place of the
// activation (kq_get_kernel).
#define KQ_GLU_ACT_FC 4
constant int kq_glu_act [[function_constant(391)]];

#define KQ_EXT_NX_FC 0
constant int kq_moe_nx_fc [[function_constant(397)]];

template <int NX>
inline int kq_ext_nx_of() {
  return NX;
}

template <>
inline int kq_ext_nx_of<KQ_EXT_NX_FC>() {
  return kq_moe_nx_fc;
}

// Half-float shared-expert weight codec (bf16 and f16 folded into one code
// shape): function constant 396 selects bfloat16 (true) or float16 (false).
// 32-weight virtual blocks match KqQ8_0Ext and align with every routed codec.
constant bool kq_sw_bf16 [[function_constant(396)]];

struct KqF16xExt {
  MLX_MTL_CONST int superblock = 32;
  MLX_MTL_CONST int block_bytes = 64;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    const device ushort4* p =
        reinterpret_cast<const device ushort4*>(block + 32 * il);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const ushort4 b = p[i];
      reg[i] =
          kq_sw_bf16 ? float4(as_type<bfloat4>(b)) : float4(as_type<half4>(b));
    }
  }
};

// Only the KQ_GLU_ACT_FC kernels read the constant.
template <int ACT>
inline int kq_glu_act_of() {
  return ACT;
}

template <>
inline int kq_glu_act_of<KQ_GLU_ACT_FC>() {
  return kq_glu_act;
}

// The clamps of the limited activations, as mx.minimum and mx.clip give
// them: a NaN passes. min() and clamp() return a bound for a NaN, which
// would turn a NaN gate or up value into a finite output, so each side is
// one comparison.
inline float kq_glu_cap(float g, float limit) {
  return g > limit ? limit : g;
}

inline float kq_glu_clip(float u, float limit) {
  u = u > limit ? limit : u;
  u = u < -limit ? -limit : u;
  return u;
}

// Act swiglu_oai (gpt-oss and MiniMax-M3 clamped SwiGLU without biases)
// rides the silu kernels: bit 4 of function constant 380 (kq_swiglu_oai)
// turns their epilogue into the swiglu_clamp one, with the run-time limit
// and the sigmoid slope alpha. A GLU kernel takes alpha as KQ_GLU_ALPHA_ARG,
// bound only with the bit, and passes KQ_GLU_ALPHA to the epilogue.
// Act situ rides them the same way under bit 6 (kq_situ), with beta as the
// run-time limit and linear_beta as alpha.
#define KQ_GLU_ALPHA_SLOT 26
#define KQ_GLU_ALPHA_ARG      \
  const constant float& alpha \
      [[buffer(KQ_GLU_ALPHA_SLOT), function_constant(kq_glu_alpha_bound)]]
#define KQ_GLU_ALPHA (kq_glu_alpha_bound ? alpha : 1.0f)

// With kq_shexp_pre a mix kernel reads its shared slots' rows from
// shexp_pre [T, N], the dense route's product of the shared slots' h
// with the shared down weights.
#define KQ_SHEXP_PRE_SLOT 25
#define KQ_SHEXP_PRE_ARG    \
  const device T* shexp_pre \
      [[buffer(KQ_SHEXP_PRE_SLOT), function_constant(kq_shexp_pre)]]

template <int ACT>
inline float
kq_glu_epilogue(float g, float u, float limit, float alpha = 1.0f) {
  const int act = kq_glu_act_of<ACT>();
  if (act == KQ_GLU_ACT_GELU) {
    // tanh-approx gelu (matches mlx nn.gelu_approx / gemma usage)
    const float g3 = 0.044715f * g * g * g;
    const float t = metal::precise::tanh(0.7978845608028654f * (g + g3));
    return (0.5f * g * (1.0f + t)) * u;
  }
  if (act == KQ_GLU_ACT_SILU && kq_situ) {
    // situ (Kimi K3, Inkling 2): beta * tanh(g / beta) * sigmoid(g) on the
    // gate, linear_beta * tanh(u / linear_beta) on the up branch (a
    // linear_beta of 0 leaves it as is). beta is the limit, linear_beta
    // alpha.
    const float sig = 1.0f / (1.0f + metal::exp(-g));
    const float a = limit * metal::precise::tanh(g / limit) * sig;
    if (alpha > 0.0f) {
      u = alpha * metal::precise::tanh(u / alpha);
    }
    return a * u;
  }
  if (act == KQ_GLU_ACT_SWIGLU_CLAMP ||
      (act == KQ_GLU_ACT_SILU && kq_swiglu_oai)) {
    // gpt-oss clamped SwiGLU: gate clamped from above only, up clamped both
    // sides, sigmoid slope alpha, and a (u + 1) linear term -- matches the
    // packed kq_moe_glu_gather epilogue (kq_moe_glu.h).
    g = kq_glu_cap(g, limit);
    u = kq_glu_clip(u, limit);
    const float sig = 1.0f / (1.0f + metal::exp(-alpha * g));
    return (g * sig) * (u + 1.0f);
  }
  if (act == KQ_GLU_ACT_SILU_LIMIT ||
      (act == KQ_GLU_ACT_SILU && limit > 0.0f)) {
    // deepseek-v4 LimitedSwiGLU: gate clamped from above only, up clamped
    // both sides, then plain silu(g) * u (alpha 1, no +1 -- NOT gpt-oss).
    // The silu instantiations take the same clamp from a positive run-time
    // limit; the shexp family dispatches silu_limit that way (no _silu_limit
    // shexp kernels). Hosts pass 0 for plain silu.
    g = kq_glu_cap(g, limit);
    u = kq_glu_clip(u, limit);
  }
  const float sig = 1.0f / (1.0f + metal::exp(-g));
  return (g * sig) * u;
}

// ---------------------------------------------------------------------------
// q6_k (superblock 256): thread mapping mirrors kq_q6_k_qmv_fast_impl.
// ---------------------------------------------------------------------------
template <typename T, int ACT>
[[kernel]] void kq_q6_k_moe_glu_gather(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device T* x [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant float& limit [[buffer(7)]],
    KQ_GLU_ALPHA_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int results_per_simdgroup = 4;
  typedef float U;

  thread U yl[16];
  thread U rg[results_per_simdgroup] = {0};
  thread U ru[results_per_simdgroup] = {0};

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int R = tpg.y;
  const int expert = indices[tid.z * R + tid.y];
  const int out_row = tid.x * 8 + simd_gid * results_per_simdgroup;

  const int row_bytes = K * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int nb = K / KQ_Q6_K_SUPERBLOCK;
  const int64_t row0 = (int64_t)expert * N + out_row;

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * R + tid.y) * N + out_row;
  if (uint(expert) & KQ_MOE_ABSENT_ID) {
    if (simd_lid == 0) {
      for (int row = 0; row < results_per_simdgroup; row++) {
        out[row] = static_cast<T>(0.0f);
      }
    }
    return;
  }

  for (int ib = ix; ib < nb; ib += 2) {
    const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      yl[4 * l + 0] = U(x[x_base + l + 0]);
      yl[4 * l + 1] = U(x[x_base + l + 32]);
      yl[4 * l + 2] = U(x[x_base + l + 64]);
      yl[4 * l + 3] = U(x[x_base + l + 96]);
    }

#pragma unroll
    for (int side = 0; side < 2; side++) {
      const device uint8_t* w = side == 0 ? gw : uw;
      thread U* acc = side == 0 ? rg : ru;
      for (int row = 0; row < results_per_simdgroup; row++) {
        const device uint8_t* sb_addr =
            w + (row0 + row) * row_bytes + ib * KQ_Q6_K_BLOCK_BYTES;
        const device uint8_t* q1 = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
        const device uint8_t* q2 = q1 + 32;
        const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0;
        const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;

        U sums[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int l = 0; l < 4; l++) {
          const uint8_t q1l = q1[l];
          const uint8_t q2l = q2[l];
          const uint8_t qhl = qh[l];
          const int8_t v0 =
              int8_t((q1l & 0x0F) | ((qhl & 0x03) << 4)) - int8_t(32);
          const int8_t v1 =
              int8_t((q2l & 0x0F) | ((qhl & 0x0C) << 2)) - int8_t(32);
          const int8_t v2 =
              int8_t((q1l >> 4) | ((qhl & 0x30) << 0)) - int8_t(32);
          const int8_t v3 =
              int8_t((q2l >> 4) | ((qhl & 0xC0) >> 2)) - int8_t(32);
          sums[0] += yl[4 * l + 0] * U(v0);
          sums[1] += yl[4 * l + 1] * U(v1);
          sums[2] += yl[4 * l + 2] * U(v2);
          sums[3] += yl[4 * l + 3] * U(v3);
        }
        const U d = U(kq_q6_k_d(sb_addr));
        acc[row] += d *
            (sums[0] * U(sc[0]) + sums[1] * U(sc[2]) + sums[2] * U(sc[4]) +
             sums[3] * U(sc[6]));
      }
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    U g = simd_sum(rg[row]);
    U u = simd_sum(ru[row]);
    if (simd_lid == 0) {
      out[row] =
          static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
    }
  }
}

template <typename T, int results_per_simdgroup = 4>
[[kernel]] void kq_q6_k_gather_qmv(
    const device uint8_t* w [[buffer(0)]],
    const device T* x [[buffer(1)]],
    const device uint32_t* indices [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& N [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  typedef float U;

  thread U yl[16];
  thread U result[results_per_simdgroup] = {0};

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int R = tpg.y;
  const int64_t row_idx = (int64_t)tid.z * R + tid.y;
  const int expert = indices[row_idx];
  const int out_row =
      tid.x * (2 * results_per_simdgroup) + simd_gid * results_per_simdgroup;

  const int row_bytes = K * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int nb = K / KQ_Q6_K_SUPERBLOCK;
  const int64_t row0 = (int64_t)expert * N + out_row;

  x += row_idx * K;
  out += row_idx * N + out_row;

  for (int ib = ix; ib < nb; ib += 2) {
    const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      yl[4 * l + 0] = U(x[x_base + l + 0]);
      yl[4 * l + 1] = U(x[x_base + l + 32]);
      yl[4 * l + 2] = U(x[x_base + l + 64]);
      yl[4 * l + 3] = U(x[x_base + l + 96]);
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb_addr =
          w + (row0 + row) * row_bytes + ib * KQ_Q6_K_BLOCK_BYTES;
      const device uint8_t* q1 = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
      const device uint8_t* q2 = q1 + 32;
      const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0;
      const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;

      U sums[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
      for (int l = 0; l < 4; l++) {
        const uint8_t q1l = q1[l];
        const uint8_t q2l = q2[l];
        const uint8_t qhl = qh[l];
        const int8_t v0 =
            int8_t((q1l & 0x0F) | ((qhl & 0x03) << 4)) - int8_t(32);
        const int8_t v1 =
            int8_t((q2l & 0x0F) | ((qhl & 0x0C) << 2)) - int8_t(32);
        const int8_t v2 = int8_t((q1l >> 4) | ((qhl & 0x30) << 0)) - int8_t(32);
        const int8_t v3 = int8_t((q2l >> 4) | ((qhl & 0xC0) >> 2)) - int8_t(32);
        sums[0] += yl[4 * l + 0] * U(v0);
        sums[1] += yl[4 * l + 1] * U(v1);
        sums[2] += yl[4 * l + 2] * U(v2);
        sums[3] += yl[4 * l + 3] * U(v3);
      }
      const U d = U(kq_q6_k_d(sb_addr));
      result[row] += d *
          (sums[0] * U(sc[0]) + sums[1] * U(sc[2]) + sums[2] * U(sc[4]) +
           sums[3] * U(sc[6]));
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      out[row] = static_cast<T>(result[row]);
    }
  }
}

template <typename T, int ACT>
[[kernel]] void kq_q6_k_moe_glu_gather_shexp(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int results_per_simdgroup = 4;
  typedef float U;

  thread U yl[16];
  thread U rg[results_per_simdgroup] = {0};
  thread U ru[results_per_simdgroup] = {0};

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int n_route = kq_shexp_pre ? int(tpg.y) : int(tpg.y) - NS;
  const int slots = n_route + NS;
  const bool shared_slot = !kq_shexp_pre && int(tid.y) >= n_route;
  const int expert = shared_slot ? int(tid.y) - n_route
                                 : int(indices[tid.z * n_route + tid.y]);
  const device uint8_t* gsrc = shared_slot ? sgw : gw;
  const device uint8_t* usrc = shared_slot ? suw : uw;
  const int out_row = tid.x * 8 + simd_gid * results_per_simdgroup;

  const int row_bytes = K * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int nb = K / KQ_Q6_K_SUPERBLOCK;
  const int64_t row0 = (int64_t)expert * N + out_row;

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * slots + tid.y) * N + out_row;

  for (int ib = ix; ib < nb; ib += 2) {
    const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      yl[4 * l + 0] = U(x[x_base + l + 0]);
      yl[4 * l + 1] = U(x[x_base + l + 32]);
      yl[4 * l + 2] = U(x[x_base + l + 64]);
      yl[4 * l + 3] = U(x[x_base + l + 96]);
    }

#pragma unroll
    for (int side = 0; side < 2; side++) {
      const device uint8_t* w = side == 0 ? gsrc : usrc;
      thread U* acc = side == 0 ? rg : ru;
      for (int row = 0; row < results_per_simdgroup; row++) {
        const device uint8_t* sb_addr =
            w + (row0 + row) * row_bytes + ib * KQ_Q6_K_BLOCK_BYTES;
        const device uint8_t* q1 = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
        const device uint8_t* q2 = q1 + 32;
        const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0;
        const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;

        U sums[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int l = 0; l < 4; l++) {
          const uint8_t q1l = q1[l];
          const uint8_t q2l = q2[l];
          const uint8_t qhl = qh[l];
          const int8_t v0 =
              int8_t((q1l & 0x0F) | ((qhl & 0x03) << 4)) - int8_t(32);
          const int8_t v1 =
              int8_t((q2l & 0x0F) | ((qhl & 0x0C) << 2)) - int8_t(32);
          const int8_t v2 =
              int8_t((q1l >> 4) | ((qhl & 0x30) << 0)) - int8_t(32);
          const int8_t v3 =
              int8_t((q2l >> 4) | ((qhl & 0xC0) >> 2)) - int8_t(32);
          sums[0] += yl[4 * l + 0] * U(v0);
          sums[1] += yl[4 * l + 1] * U(v1);
          sums[2] += yl[4 * l + 2] * U(v2);
          sums[3] += yl[4 * l + 3] * U(v3);
        }
        const U d = U(kq_q6_k_d(sb_addr));
        acc[row] += d *
            (sums[0] * U(sc[0]) + sums[1] * U(sc[2]) + sums[2] * U(sc[4]) +
             sums[3] * U(sc[6]));
      }
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    U g = simd_sum(rg[row]);
    U u = simd_sum(ru[row]);
    if (simd_lid == 0) {
      out[row] =
          static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
    }
  }
}

template <typename T, int results_per_simdgroup = 4>
[[kernel]] void kq_q6_k_gather_qmv_mix(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* sw [[buffer(1)]],
    const device T* h [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant int& K [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& S [[buffer(8)]],
    const constant int& SC [[buffer(9)]],
    const constant int& NS [[buffer(10)]],
    KQ_SHEXP_PRE_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  typedef float U;

  thread U yl[16];
  thread U result[results_per_simdgroup] = {0};

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int out_row =
      tid.x * (2 * results_per_simdgroup) + simd_gid * results_per_simdgroup;
  const int row_bytes = K * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int nb = K / KQ_Q6_K_SUPERBLOCK;

  const int n_route = S - NS;
  for (int slot = 0; slot < (kq_shexp_pre ? n_route : S); slot++) {
    // Shared slot j reads columns [j K, (j + 1) K) of each shared row.
    const bool shared_slot = slot >= n_route;
    const device uint8_t* src =
        shared_slot ? sw + (int64_t)(slot - n_route) * row_bytes : w;
    const int64_t rstride = (int64_t)(shared_slot ? NS : 1) * row_bytes;
    const int expert = shared_slot ? 0 : int(indices[tid.z * n_route + slot]);
    // SC == S - NS: the shared slots' weight is an implicit 1
    const U score = slot < SC ? U(scores[tid.z * SC + slot]) : U(1);
    const device T* xs = h + ((int64_t)tid.z * S + slot) * K;
    const int64_t row0 = (int64_t)expert * N + out_row;

    thread U acc[results_per_simdgroup] = {0};
    for (int ib = ix; ib < nb; ib += 2) {
      const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;
#pragma unroll
      for (int l = 0; l < 4; l++) {
        yl[4 * l + 0] = U(xs[x_base + l + 0]);
        yl[4 * l + 1] = U(xs[x_base + l + 32]);
        yl[4 * l + 2] = U(xs[x_base + l + 64]);
        yl[4 * l + 3] = U(xs[x_base + l + 96]);
      }
      for (int row = 0; row < results_per_simdgroup; row++) {
        const device uint8_t* sb_addr =
            src + (row0 + row) * rstride + ib * KQ_Q6_K_BLOCK_BYTES;
        const device uint8_t* q1 = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
        const device uint8_t* q2 = q1 + 32;
        const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0;
        const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;

        U sums[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int l = 0; l < 4; l++) {
          const uint8_t q1l = q1[l];
          const uint8_t q2l = q2[l];
          const uint8_t qhl = qh[l];
          const int8_t v0 =
              int8_t((q1l & 0x0F) | ((qhl & 0x03) << 4)) - int8_t(32);
          const int8_t v1 =
              int8_t((q2l & 0x0F) | ((qhl & 0x0C) << 2)) - int8_t(32);
          const int8_t v2 =
              int8_t((q1l >> 4) | ((qhl & 0x30) << 0)) - int8_t(32);
          const int8_t v3 =
              int8_t((q2l >> 4) | ((qhl & 0xC0) >> 2)) - int8_t(32);
          sums[0] += yl[4 * l + 0] * U(v0);
          sums[1] += yl[4 * l + 1] * U(v1);
          sums[2] += yl[4 * l + 2] * U(v2);
          sums[3] += yl[4 * l + 3] * U(v3);
        }
        const U d = U(kq_q6_k_d(sb_addr));
        acc[row] += d *
            (sums[0] * U(sc[0]) + sums[1] * U(sc[2]) + sums[2] * U(sc[4]) +
             sums[3] * U(sc[6]));
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] += score * acc[row];
    }
  }

  out += (int64_t)tid.z * N + out_row;
  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (kq_shexp_pre) {
      // NS == 1, or SC == S - NS (host)
      result[row] += (SC == S ? U(scores[tid.z * SC + n_route]) : U(1)) *
          U(shexp_pre[(int64_t)tid.z * N + out_row + row]);
    }
    if (simd_lid == 0) {
      out[row] = static_cast<T>(result[row]);
    }
  }
}

// ---------------------------------------------------------------------------
// q8_0 (block 32): thread mapping mirrors kq_q8_0_qmv_fast_impl.
// ---------------------------------------------------------------------------
template <typename T, int ACT>
[[kernel]] void kq_q8_0_moe_glu_gather(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device T* x [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K_rt [[buffer(5)]],
    const constant int& N_rt [[buffer(6)]],
    const constant float& limit [[buffer(7)]],
    KQ_GLU_ALPHA_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int K = KQ_SHAPE(0, K_rt);
  const int N = KQ_SHAPE(1, N_rt);
  constexpr int results_per_simdgroup = 4;
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  typedef float U;

  thread U x_thread[values_per_thread];
  thread U rg[results_per_simdgroup] = {0};
  thread U ru[results_per_simdgroup] = {0};

  const int R = tpg.y;
  const int expert = indices[tid.z * R + tid.y];
  const int out_row = tid.x * 8 + simd_gid * results_per_simdgroup;

  const int row_bytes = K * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int64_t row0 = (int64_t)expert * N + out_row;
  const int lane_k_offset = simd_lid * values_per_thread;

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * R + tid.y) * N + out_row;
  if (uint(expert) & KQ_MOE_ABSENT_ID) {
    if (simd_lid == 0) {
      for (int row = 0; row < results_per_simdgroup; row++) {
        out[row] = static_cast<T>(0.0f);
      }
    }
    return;
  }

  for (int k = 0; k < K; k += block_size) {
    const int k_global = k + lane_k_offset;
#pragma unroll
    for (int i = 0; i < values_per_thread; i++) {
      x_thread[i] = U(x[k_global + i]);
    }
    const int block_id = k_global / KQ_Q8_0_GROUP;
    const int within = k_global - block_id * KQ_Q8_0_GROUP;

#pragma unroll
    for (int side = 0; side < 2; side++) {
      const device uint8_t* w = side == 0 ? gw : uw;
      thread U* acc = side == 0 ? rg : ru;
      for (int row = 0; row < results_per_simdgroup; row++) {
        const device uint8_t* block_addr =
            w + (row0 + row) * row_bytes + block_id * KQ_Q8_0_BLOCK_BYTES;
        const U d = U(kq_q8_0_d(block_addr));
        const device int8_t* q_ptr = kq_q8_0_q_ptr(block_addr) + within;
        U partial = 0;
#pragma unroll
        for (int i = 0; i < values_per_thread; i++) {
          partial += x_thread[i] * U(q_ptr[i]);
        }
        acc[row] += d * partial;
      }
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    U g = simd_sum(rg[row]);
    U u = simd_sum(ru[row]);
    if (simd_lid == 0) {
      out[row] =
          static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
    }
  }
}

template <typename T, int results_per_simdgroup = 4>
[[kernel]] void kq_q8_0_gather_qmv(
    const device uint8_t* w [[buffer(0)]],
    const device T* x [[buffer(1)]],
    const device uint32_t* indices [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& K_rt [[buffer(4)]],
    const constant int& N_rt [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int K = KQ_SHAPE(0, K_rt);
  const int N = KQ_SHAPE(1, N_rt);
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int R = tpg.y;
  const int64_t row_idx = (int64_t)tid.z * R + tid.y;
  const int expert = indices[row_idx];
  const int out_row =
      tid.x * (2 * results_per_simdgroup) + simd_gid * results_per_simdgroup;

  const int row_bytes = K * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int64_t row0 = (int64_t)expert * N + out_row;
  const int lane_k_offset = simd_lid * values_per_thread;

  x += row_idx * K;
  out += row_idx * N + out_row;

  for (int k = 0; k < K; k += block_size) {
    const int k_global = k + lane_k_offset;
#pragma unroll
    for (int i = 0; i < values_per_thread; i++) {
      x_thread[i] = U(x[k_global + i]);
    }
    const int block_id = k_global / KQ_Q8_0_GROUP;
    const int within = k_global - block_id * KQ_Q8_0_GROUP;

    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* block_addr =
          w + (row0 + row) * row_bytes + block_id * KQ_Q8_0_BLOCK_BYTES;
      const U d = U(kq_q8_0_d(block_addr));
      const device int8_t* q_ptr = kq_q8_0_q_ptr(block_addr) + within;
      U partial = 0;
#pragma unroll
      for (int i = 0; i < values_per_thread; i++) {
        partial += x_thread[i] * U(q_ptr[i]);
      }
      result[row] += d * partial;
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      out[row] = static_cast<T>(result[row]);
    }
  }
}

template <typename T, int ACT>
[[kernel]] void kq_q8_0_moe_glu_gather_shexp(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int results_per_simdgroup = 4;
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  typedef float U;

  thread U x_thread[values_per_thread];
  thread U rg[results_per_simdgroup] = {0};
  thread U ru[results_per_simdgroup] = {0};

  const int n_route = kq_shexp_pre ? int(tpg.y) : int(tpg.y) - NS;
  const int slots = n_route + NS;
  const bool shared_slot = !kq_shexp_pre && int(tid.y) >= n_route;
  const int expert = shared_slot ? int(tid.y) - n_route
                                 : int(indices[tid.z * n_route + tid.y]);
  const device uint8_t* gsrc = shared_slot ? sgw : gw;
  const device uint8_t* usrc = shared_slot ? suw : uw;
  const int out_row = tid.x * 8 + simd_gid * results_per_simdgroup;

  const int row_bytes = K * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int64_t row0 = (int64_t)expert * N + out_row;
  const int lane_k_offset = simd_lid * values_per_thread;

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * slots + tid.y) * N + out_row;

  for (int k = 0; k < K; k += block_size) {
    const int k_global = k + lane_k_offset;
#pragma unroll
    for (int i = 0; i < values_per_thread; i++) {
      x_thread[i] = U(x[k_global + i]);
    }
    const int block_id = k_global / KQ_Q8_0_GROUP;
    const int within = k_global - block_id * KQ_Q8_0_GROUP;

#pragma unroll
    for (int side = 0; side < 2; side++) {
      const device uint8_t* w = side == 0 ? gsrc : usrc;
      thread U* acc = side == 0 ? rg : ru;
      for (int row = 0; row < results_per_simdgroup; row++) {
        const device uint8_t* block_addr =
            w + (row0 + row) * row_bytes + block_id * KQ_Q8_0_BLOCK_BYTES;
        const U d = U(kq_q8_0_d(block_addr));
        const device int8_t* q_ptr = kq_q8_0_q_ptr(block_addr) + within;
        U partial = 0;
#pragma unroll
        for (int i = 0; i < values_per_thread; i++) {
          partial += x_thread[i] * U(q_ptr[i]);
        }
        acc[row] += d * partial;
      }
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    U g = simd_sum(rg[row]);
    U u = simd_sum(ru[row]);
    if (simd_lid == 0) {
      out[row] =
          static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
    }
  }
}

template <typename T, int results_per_simdgroup = 4, bool SW_F16X = false>
[[kernel]] void kq_q8_0_gather_qmv_mix(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* sw [[buffer(1)]],
    const device T* h [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant int& K [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& S [[buffer(8)]],
    const constant int& SC [[buffer(9)]],
    const constant int& NS [[buffer(10)]],
    KQ_SHEXP_PRE_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * 32;
  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int out_row =
      tid.x * (2 * results_per_simdgroup) + simd_gid * results_per_simdgroup;
  const int row_bytes = K * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int lane_k_offset = simd_lid * values_per_thread;

  const int n_route = S - NS;
  for (int slot = 0; slot < (kq_shexp_pre ? n_route : S); slot++) {
    // Shared slot j reads columns [j K, (j + 1) K) of each shared row.
    const bool shared_slot = slot >= n_route;
    // SC == S - NS: the shared slots' weight is an implicit 1
    const U score = slot < SC ? U(scores[tid.z * SC + slot]) : U(1);
    const device T* xs = h + ((int64_t)tid.z * S + slot) * K;
    thread U acc[results_per_simdgroup] = {0};
    bool ran_f16x = false;
    if constexpr (SW_F16X) {
      if (shared_slot) {
        ran_f16x = true;
        const int s_row_bytes = K * 2;
        const device uint8_t* src =
            sw + (int64_t)(slot - n_route) * s_row_bytes;
        const int64_t rstride = (int64_t)NS * s_row_bytes;
        for (int k = 0; k < K; k += block_size) {
          const int k_global = k + lane_k_offset;
#pragma unroll
          for (int i = 0; i < values_per_thread; i++) {
            x_thread[i] = U(xs[k_global + i]);
          }
          for (int row = 0; row < results_per_simdgroup; row++) {
            const device ushort4* p = reinterpret_cast<const device ushort4*>(
                src + (int64_t)(out_row + row) * rstride + k_global * 2);
            const ushort4 b0 = p[0];
            const ushort4 b1 = p[1];
            const float4 w0 = kq_sw_bf16 ? float4(as_type<bfloat4>(b0))
                                         : float4(as_type<half4>(b0));
            const float4 w1 = kq_sw_bf16 ? float4(as_type<bfloat4>(b1))
                                         : float4(as_type<half4>(b1));
            acc[row] += x_thread[0] * w0[0] + x_thread[1] * w0[1] +
                x_thread[2] * w0[2] + x_thread[3] * w0[3] +
                x_thread[4] * w1[0] + x_thread[5] * w1[1] +
                x_thread[6] * w1[2] + x_thread[7] * w1[3];
          }
        }
      }
    }
    if (!ran_f16x) {
      const device uint8_t* src =
          shared_slot ? sw + (int64_t)(slot - n_route) * row_bytes : w;
      const int64_t rstride = (int64_t)(shared_slot ? NS : 1) * row_bytes;
      const int expert = shared_slot ? 0 : int(indices[tid.z * n_route + slot]);
      const int64_t row0 = (int64_t)expert * N + out_row;

      for (int k = 0; k < K; k += block_size) {
        const int k_global = k + lane_k_offset;
#pragma unroll
        for (int i = 0; i < values_per_thread; i++) {
          x_thread[i] = U(xs[k_global + i]);
        }
        const int block_id = k_global / KQ_Q8_0_GROUP;
        const int within = k_global - block_id * KQ_Q8_0_GROUP;

        for (int row = 0; row < results_per_simdgroup; row++) {
          const device uint8_t* block_addr =
              src + (row0 + row) * rstride + block_id * KQ_Q8_0_BLOCK_BYTES;
          const U d = U(kq_q8_0_d(block_addr));
          const device int8_t* q_ptr = kq_q8_0_q_ptr(block_addr) + within;
          U partial = 0;
#pragma unroll
          for (int i = 0; i < values_per_thread; i++) {
            partial += x_thread[i] * U(q_ptr[i]);
          }
          acc[row] += d * partial;
        }
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] += score * acc[row];
    }
  }

  out += (int64_t)tid.z * N + out_row;
  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (kq_shexp_pre) {
      // NS == 1, or SC == S - NS (host)
      result[row] += (SC == S ? U(scores[tid.z * SC + n_route]) : U(1)) *
          U(shexp_pre[(int64_t)tid.z * N + out_row + row]);
    }
    if (simd_lid == 0) {
      out[row] = static_cast<T>(result[row]);
    }
  }
}

// ---------------------------------------------------------------------------
// Codec-matrix kernels: one generic implementation per family, templated on
// the Ext codec traits from kq_quantized*.h (superblock, block_bytes,
// deq_chunk16(block, il, reg) -> 16 weights in natural order). Row loops
// use the deq_chunk16s form and fold the returned scale once per chunk
// dot. Thread
// mapping follows kq_mv_ext_impl, templated on the K-lane width NX: the 32
// simdgroup lanes split into NX K-lanes x (32 / NX) output rows (each thread
// owns one row); the K-reduction is a log2(NX)-step simd_shuffle_down within
// the NX-lane row group. Grid: (N / rows_per_tg, R, T) threadgroups of
// (32, SG, 1), rows_per_tg = SG * 32 / NX, SG simdgroups per threadgroup
// picked by the host (kq_moe_pick_sg; the tuned kernels above stay at 2).
// SG = 8 amortizes the per-threadgroup LUT staging and barrier over 4x the
// rows, which pays for codecs staging a large table (iq2_xs: +10% at t=1,
// +47% at t=4) and is flat-to-negative for the rest, which stay at SG = 2
// like the tuned kernels. NX = 8 matches the tuned mapping; NX = 16 / 32
// halve/quarter the rows per threadgroup so decode-scale launches fill
// the device: the default grid underfills it and the kernels sit at 57-77%
// of DRAM peak until the threadgroup count is 2-4x higher. (Fine tiling --
// fewer rows per threadgroup at constant NX, the lever that pays on the
// tuned q6_k/q8_0 and packed-mxfp4 gathers -- was measured E2E-neutral on
// these Ext kernels at both 2x and 4x threadgroups and is not instantiated
// for them.) The tuned
// q6_k/q8_0 kernels stay the uniform-codec dispatch targets at NX = 8;
// these cover the remaining codecs, wide-NX dispatches (q6_k_ext/q8_0_ext
// stems), and mixed-codec shared experts (SCodec != Codec, the UD-style
// q8_0 shexp over k-quant expert stacks).
// ---------------------------------------------------------------------------

#define KQ_EXT_NXPSG 8

// The routed codec argument of the GLU gathers is one codec, or KqGluPair
// for a gate stack in G and an up stack in U (quant recipes that pick a
// codec per tensor). A pair's staged tables hold G's, then U's from
// KqGluTraits::up_luts on; the GLU row helpers below read gate and up each
// through its own codec. A single codec runs the same code with both roles
// on one codec and one table, so its kernels keep their bits.
template <typename G, typename U>
struct KqGluPair {};

template <typename Codec>
struct KqGluTraits {
  typedef Codec gate;
  typedef Codec up;
  MLX_MTL_CONST int up_luts = 0;
};

template <typename G, typename U>
struct KqGluTraits<KqGluPair<G, U>> {
  typedef G gate;
  typedef U up;
  MLX_MTL_CONST int up_luts = (KqTgLuts<G>::bytes + 15) / 16 * 16;
};

template <typename G, typename U>
struct KqTgLuts<KqGluPair<G, U>> {
  MLX_MTL_CONST int bytes =
      KqGluTraits<KqGluPair<G, U>>::up_luts + KqTgLuts<U>::bytes;
  static METAL_FUNC void
  stage(threadgroup uint8_t* dst, ushort lin, ushort n_threads) {
    KqTgLuts<G>::stage(dst, lin, n_threads);
    KqTgLuts<U>::stage(
        dst + KqGluTraits<KqGluPair<G, U>>::up_luts, lin, n_threads);
  }
};

// A 32-weight group ig of a weight row: the c32 step where the codec has
// it, else its two 16-weight chunks (a pair's other codec in a c32 loop).
template <typename Codec>
METAL_FUNC float2 kq_ext_deq32(
    const device uint8_t* w_row,
    int ig,
    thread float4x4& l0,
    thread float4x4& l1,
    const threadgroup uint8_t* luts) {
  if (KqExtC32<Codec>::ok) {
    constexpr short gpb = Codec::superblock / 32;
    return KqExtC32<Codec>::deq_group32s(
        w_row + (int64_t)(ig / gpb) * Codec::block_bytes,
        short(ig % gpb),
        l0,
        l1,
        luts);
  }
  constexpr short chpb = Codec::superblock / 16;
  const int i0 = 2 * ig;
  const int i1 = i0 + 1;
  float s0, s1;
  KqTgLuts<Codec>::deq_chunk16s(
      w_row + (int64_t)(i0 / chpb) * Codec::block_bytes,
      short(i0 % chpb),
      l0,
      luts,
      s0);
  KqTgLuts<Codec>::deq_chunk16s(
      w_row + (int64_t)(i1 / chpb) * Codec::block_bytes,
      short(i1 % chpb),
      l1,
      luts,
      s1);
  return float2(s0, s1);
}

// Dot of a 32-weight group (l0, l1 unscaled, sc their two scales) with
// x[0..31].
template <typename T>
METAL_FUNC float kq_ext_dot32(
    const thread float4x4& l0,
    const thread float4x4& l1,
    float2 sc,
    const device T* xp) {
  return sc.x *
      (dot(l0[0], kq_ld4(xp + 0)) + dot(l0[1], kq_ld4(xp + 4)) +
       dot(l0[2], kq_ld4(xp + 8)) + dot(l0[3], kq_ld4(xp + 12))) +
      sc.y *
      (dot(l1[0], kq_ld4(xp + 16)) + dot(l1[1], kq_ld4(xp + 20)) +
       dot(l1[2], kq_ld4(xp + 24)) + dot(l1[3], kq_ld4(xp + 28)));
}

// The 64-weight loops: a codec with KqExtC64 steps whole 64-weight spans.
// kq_ext_dot64 is the scaled dot of span ic of a weight row with a, its 64
// activations held as float4s in natural order: the codec's quarters where
// it has the step, else its two 32-weight groups (a pair's other codec in a
// 64-weight loop).
template <typename T>
METAL_FUNC void kq_ext_x64(const device T* xp, thread float4* a) {
#pragma unroll
  for (short i = 0; i < 16; ++i) {
    a[i] = kq_ld4(xp + 4 * i);
  }
}

// s plus the products of quarter v with its activations x0..x3, the float4s
// of activations 4k, 16 + 4k, 32 + 4k and 48 + 4k of the span.
METAL_FUNC float4 kq_ext_fma_quarter(
    const thread float4* v,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3,
    float4 s) {
#pragma unroll
  for (short j = 0; j < 4; ++j) {
    s += v[j] * float4(x0[j], x1[j], x2[j], x3[j]);
  }
  return s;
}

template <typename Codec>
METAL_FUNC float kq_ext_dot64(
    const device uint8_t* w_row,
    int ic,
    const thread float4* a,
    const threadgroup uint8_t* luts) {
  if (KqExtC64<Codec>::ok) {
    // 1 for 32-weight blocks: their codecs compile this branch, never run it
    constexpr short cpb = Codec::superblock >= 64 ? Codec::superblock / 64 : 1;
    const device uint8_t* block =
        w_row + (int64_t)(ic / cpb) * Codec::block_bytes;
    const short c = short(ic % cpb);
    float4 s = 0.0f;
#pragma unroll
    for (short k = 0; k < 4; ++k) {
      float4 v[4];
      KqExtC64<Codec>::quarter(block, c, k, v, luts);
      s = kq_ext_fma_quarter(v, a[k], a[4 + k], a[8 + k], a[12 + k], s);
    }
    return KqExtC64<Codec>::scale(block) * (s.x + s.y + s.z + s.w);
  }
  float s = 0.0f;
#pragma unroll
  for (short h = 0; h < 2; ++h) {
    float4x4 l0, l1;
    const float2 sc = kq_ext_deq32<Codec>(w_row, 2 * ic + h, l0, l1, luts);
    const thread float4* ah = a + 8 * h;
    s += sc.x *
            (dot(l0[0], ah[0]) + dot(l0[1], ah[1]) + dot(l0[2], ah[2]) +
             dot(l0[3], ah[3])) +
        sc.y *
            (dot(l1[0], ah[4]) + dot(l1[1], ah[5]) + dot(l1[2], ah[6]) +
             dot(l1[3], ah[7]));
  }
  return s;
}

// kq_ext_dot64 against activations read from x[0..63].
template <typename T, typename Codec>
METAL_FUNC float kq_ext_dot64x(
    const device T* xp,
    const device uint8_t* w_row,
    int ic,
    const threadgroup uint8_t* luts) {
  float4 a[16];
  kq_ext_x64(xp, a);
  return kq_ext_dot64<Codec>(w_row, ic, a, luts);
}

// Span ic of a weight row against NR activation rows x0.. (each at the
// span's start), the span decoded once: component r of the result is row
// r's scaled dot. A codec with KqExtC64 decodes a quarter at a time and
// reads each row's activations for it; another decodes its four 16-weight
// chunks.
template <typename T, typename Codec, int NR>
METAL_FUNC float4 kq_ext_dot64_rows(
    const device uint8_t* w_row,
    int ic,
    const device T* x0,
    const device T* x1,
    const device T* x2,
    const device T* x3,
    const threadgroup uint8_t* luts) {
  const device T* xs[4] = {x0, x1, x2, x3};
  float4 out = 0.0f;
  if (KqExtC64<Codec>::ok) {
    // 1 for 32-weight blocks: their codecs compile this branch, never run it
    constexpr short cpb = Codec::superblock >= 64 ? Codec::superblock / 64 : 1;
    const device uint8_t* block =
        w_row + (int64_t)(ic / cpb) * Codec::block_bytes;
    const short c = short(ic % cpb);
    float4 s[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      s[r] = 0.0f;
    }
#pragma unroll
    for (short k = 0; k < 4; ++k) {
      float4 v[4];
      KqExtC64<Codec>::quarter(block, c, k, v, luts);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        const device T* xp = xs[r] + 4 * k;
        s[r] = kq_ext_fma_quarter(
            v,
            kq_ld4(xp),
            kq_ld4(xp + 16),
            kq_ld4(xp + 32),
            kq_ld4(xp + 48),
            s[r]);
      }
    }
    const float d = KqExtC64<Codec>::scale(block);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = d * (s[r].x + s[r].y + s[r].z + s[r].w);
    }
    return out;
  }
  constexpr short chpb = Codec::superblock / 16;
#pragma unroll
  for (short q = 0; q < 4; ++q) {
    const int ich = 4 * ic + q;
    float4x4 lw;
    float sc;
    KqTgLuts<Codec>::deq_chunk16s(
        w_row + (int64_t)(ich / chpb) * Codec::block_bytes,
        short(ich % chpb),
        lw,
        luts,
        sc);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      const device T* xp = xs[r] + 16 * q;
      out[r] += sc *
          (dot(lw[0], kq_ld4(xp + 0)) + dot(lw[1], kq_ld4(xp + 4)) +
           dot(lw[2], kq_ld4(xp + 8)) + dot(lw[3], kq_ld4(xp + 12)));
    }
  }
  return out;
}

// Chunks a lane of a gather decodes ahead of its sums (function constant
// 395, 1 when unset, 2 otherwise): the loads of two chunks issue before
// their products, and each sum still adds its chunks in order, so the step
// leaves the bits as they are.
constant int kq_ext_step_fc [[function_constant(395)]];
constant bool kq_ext_step =
    is_function_constant_defined(kq_ext_step_fc) && kq_ext_step_fc > 1;

// The codecs that carry the step: in the down sums the ones the host turns
// it on for (q6_k, q5_k, q8_0, iq3_xxs, iq2_xxs), in the GLU sums q8_0.
// The row helpers below take it only under their Step argument, which only
// the kernels the host can give the constant pass: the slot-parallel and
// loop score-mixed downs, the grouped one where the shared codec is the
// routed one (the call with no shared expert), and the plain and dedupe
// GLU. Every other kernel and codec compiles the one-chunk loop alone and
// ignores the constant, which keeps the metallib small. The host
// (kq_moe_step, kq_moe_glu_step) asks a step only of these kernels.
template <typename Codec>
struct KqExtStep {
  MLX_MTL_CONST bool down = false;
  MLX_MTL_CONST bool glu = false;
};
template <>
struct KqExtStep<KqQ6_KExt> {
  MLX_MTL_CONST bool down = true;
  MLX_MTL_CONST bool glu = false;
};
template <>
struct KqExtStep<KqQ5_KExt> {
  MLX_MTL_CONST bool down = true;
  MLX_MTL_CONST bool glu = false;
};
template <>
struct KqExtStep<KqQ8_0Ext> {
  MLX_MTL_CONST bool down = true;
  MLX_MTL_CONST bool glu = true;
};

// Chunks ich, ich + NX, ... of weight row w_row against rows xs[0..NR),
// two at a time, while two remain; returns the first chunk left.
template <typename T, typename Codec, int NX, int NR>
METAL_FUNC int kq_ext_rows_chunks(
    const device uint8_t* w_row,
    const thread array<const device T*, 4>& xs,
    int ich,
    int K,
    thread float4& acc,
    const threadgroup uint8_t* luts) {
  constexpr short chpb = Codec::superblock / 16;
  const int nx = kq_ext_nx_of<NX>();
  for (; 16 * (ich + nx) < K; ich += 2 * nx) {
    float4x4 lw[2];
    float sc[2];
#pragma unroll
    for (short u = 0; u < 2; ++u) {
      const int c = ich + u * nx;
      KqTgLuts<Codec>::deq_chunk16s(
          w_row + (int64_t)(c / chpb) * Codec::block_bytes,
          short(c % chpb),
          lw[u],
          luts,
          sc[u]);
    }
#pragma unroll
    for (short u = 0; u < 2; ++u) {
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        const device T* xp = xs[r] + (ich + u * nx) * 16;
        acc[r] += sc[u] *
            (dot(lw[u][0], kq_ld4(xp + 0)) + dot(lw[u][1], kq_ld4(xp + 4)) +
             dot(lw[u][2], kq_ld4(xp + 8)) + dot(lw[u][3], kq_ld4(xp + 12)));
      }
    }
  }
  return ich;
}

// The GLU form of kq_ext_rows_chunks: gate and up sums of rows xs[0..NR)
// in ag and au.
template <typename T, typename Codec, int NX, int NR>
METAL_FUNC int kq_ext_glu_chunks(
    const device uint8_t* g_row,
    const device uint8_t* u_row,
    const thread array<const device T*, 4>& xs,
    int ich,
    int K,
    thread float4& ag,
    thread float4& au,
    const threadgroup uint8_t* luts,
    const threadgroup uint8_t* uluts) {
  typedef typename KqGluTraits<Codec>::gate G;
  typedef typename KqGluTraits<Codec>::up Up;
  constexpr short gch = G::superblock / 16;
  constexpr short uch = Up::superblock / 16;
  const int nx = kq_ext_nx_of<NX>();
  for (; 16 * (ich + nx) < K; ich += 2 * nx) {
    float4x4 lg[2], lu[2];
    float sg[2], su[2];
#pragma unroll
    for (short u = 0; u < 2; ++u) {
      const int c = ich + u * nx;
      KqTgLuts<G>::deq_chunk16s(
          g_row + (int64_t)(c / gch) * G::block_bytes,
          short(c % gch),
          lg[u],
          luts,
          sg[u]);
      KqTgLuts<Up>::deq_chunk16s(
          u_row + (int64_t)(c / uch) * Up::block_bytes,
          short(c % uch),
          lu[u],
          uluts,
          su[u]);
    }
#pragma unroll
    for (short u = 0; u < 2; ++u) {
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        const device T* xp = xs[r] + (ich + u * nx) * 16;
        const float4 a0 = kq_ld4(xp + 0);
        const float4 a1 = kq_ld4(xp + 4);
        const float4 a2 = kq_ld4(xp + 8);
        const float4 a3 = kq_ld4(xp + 12);
        ag[r] += sg[u] *
            (dot(lg[u][0], a0) + dot(lg[u][1], a1) + dot(lg[u][2], a2) +
             dot(lg[u][3], a3));
        au[r] += su[u] *
            (dot(lu[u][0], a0) + dot(lu[u][1], a1) + dot(lu[u][2], a2) +
             dot(lu[u][3], a3));
      }
    }
  }
  return ich;
}

// Partial dot of x (one activation row) against wire-byte weight row `row`,
// this thread's K-stripe only (chunks tx, tx + NX, ...). `luts` is the
// codec's threadgroup-staged table block (KqTgLuts; unused for table-free
// codecs). With C32 a lane steps one 32-weight group at a time through
// KqExtC32 (the "_c32" kernels).
template <
    typename T,
    typename Codec,
    int NX,
    bool C32 = false,
    bool Step = false>
METAL_FUNC float kq_ext_span_partial(
    const device uint8_t* w_row,
    const device T* x,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  constexpr short chpb = Codec::superblock / 16;
  const int nx = kq_ext_nx_of<NX>();
  float acc = 0.0f;
  if (KqExtC64<Codec>::ok) {
    for (int ic = tx; 64 * ic < K; ic += nx) {
      acc += kq_ext_dot64x<T, Codec>(x + ic * 64, w_row, ic, luts);
    }
    return acc;
  }
  if (C32 && KqExtStream<Codec>::ok) {
    constexpr short gpb = Codec::superblock / 32;
    for (int ig = tx; 32 * ig < K; ig += nx) {
      const device T* xp = x + ig * 32;
      const array<const device T*, 4> xa = {xp, xp, xp, xp};
      acc += KqExtStream<Codec>::template dot_group32s<T, 1>(
                 w_row + (int64_t)(ig / gpb) * Codec::block_bytes,
                 short(ig % gpb),
                 xa)
                 .x;
    }
    return acc;
  }
  if (C32 && KqExtC32<Codec>::ok) {
    constexpr short gpb = Codec::superblock / 32;
    for (int ig = tx; 32 * ig < K; ig += nx) {
      float4x4 l0, l1;
      const float2 sc = KqExtC32<Codec>::deq_group32s(
          w_row + (int64_t)(ig / gpb) * Codec::block_bytes,
          short(ig % gpb),
          l0,
          l1,
          luts);
      acc += kq_ext_dot32(l0, l1, sc, x + ig * 32);
    }
    return acc;
  }
  if (KqExtStream<Codec>::ok) {
    for (int ich = tx; 16 * ich < K; ich += nx) {
      const device T* xp = x + ich * 16;
      const array<const device T*, 4> xa = {xp, xp, xp, xp};
      acc += KqExtStream<Codec>::template dot_chunk16s<T, 1>(
                 w_row + (int64_t)(ich / chpb) * Codec::block_bytes,
                 short(ich % chpb),
                 xa)
                 .x;
    }
    return acc;
  }
  int ich0 = tx;
  if (Step && KqExtStep<Codec>::down && kq_ext_step) {
    const array<const device T*, 4> xa = {x, x, x, x};
    float4 a4 = float4(acc, 0.0f, 0.0f, 0.0f);
    ich0 = kq_ext_rows_chunks<T, Codec, NX, 1>(w_row, xa, ich0, K, a4, luts);
    acc = a4.x;
  }
  for (int ich = ich0; 16 * ich < K; ich += nx) {
    const device uint8_t* block =
        w_row + (int64_t)(ich / chpb) * Codec::block_bytes;
    float4x4 lw;
    float sc;
    KqTgLuts<Codec>::deq_chunk16s(block, short(ich % chpb), lw, luts, sc);
    const device T* xp = x + ich * 16;
    acc += sc *
        (dot(lw[0], kq_ld4(xp + 0)) + dot(lw[1], kq_ld4(xp + 4)) +
         dot(lw[2], kq_ld4(xp + 8)) + dot(lw[3], kq_ld4(xp + 12)));
  }
  return acc;
}

// kq_ext_span_partial over weight row `row`, K weights wide.
template <
    typename T,
    typename Codec,
    int NX,
    bool C32 = false,
    bool Step = false>
METAL_FUNC float kq_ext_row_partial(
    const device uint8_t* w,
    const device T* x,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  const int nb = K / Codec::superblock;
  return kq_ext_span_partial<T, Codec, NX, C32, Step>(
      w + row * (int64_t)nb * Codec::block_bytes, x, K, tx, luts);
}

// Piece q of SP of weight row `row`: its blocks [q nb / SP, (q + 1) nb / SP).
// At SP 1 the one piece is kq_ext_row_partial.
template <typename T, typename Codec, int NX, bool C32 = false>
METAL_FUNC float kq_ext_piece_partial(
    const device uint8_t* w,
    const device T* x,
    int64_t row,
    int K,
    int q,
    int SP,
    short tx,
    const threadgroup uint8_t* luts) {
  const int nb = K / Codec::superblock;
  const int b0 = q * nb / SP;
  const int b1 = (q + 1) * nb / SP;
  return kq_ext_span_partial<T, Codec, NX, C32>(
      w + (row * nb + b0) * Codec::block_bytes,
      x + b0 * Codec::superblock,
      (b1 - b0) * Codec::superblock,
      tx,
      luts);
}

// GLU pair variant: gate and up rows share each activation chunk load.
// Codec is one codec or a KqGluPair. With C32 the loop steps 32 weights
// where either codec has the c32 step.
template <
    typename T,
    typename Codec,
    int NX,
    bool C32 = false,
    bool Step = false>
METAL_FUNC float2 kq_ext_glu_row_partial(
    const device uint8_t* gw,
    const device uint8_t* uw,
    const device T* x,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  typedef typename KqGluTraits<Codec>::gate G;
  typedef typename KqGluTraits<Codec>::up U;
  constexpr short gch = G::superblock / 16;
  constexpr short uch = U::superblock / 16;
  const device uint8_t* g_row =
      gw + row * (int64_t)(K / G::superblock) * G::block_bytes;
  const device uint8_t* u_row =
      uw + row * (int64_t)(K / U::superblock) * U::block_bytes;
  const threadgroup uint8_t* uluts = luts + KqGluTraits<Codec>::up_luts;
  const int nx = kq_ext_nx_of<NX>();
  float2 acc = float2(0.0f);
  if (KqExtC64<G>::ok || KqExtC64<U>::ok) {
    for (int ic = tx; 64 * ic < K; ic += nx) {
      float4 a[16];
      kq_ext_x64(x + ic * 64, a);
      acc.x += kq_ext_dot64<G>(g_row, ic, a, luts);
      acc.y += kq_ext_dot64<U>(u_row, ic, a, uluts);
    }
    return acc;
  }
  if constexpr (C32 && metal::is_same_v<G, U> && KqExtStream<G>::ok) {
    constexpr short gpb = G::superblock / 32;
    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    for (int ig = tx; 32 * ig < K; ig += nx) {
      const int64_t boff = (int64_t)(ig / gpb) * G::block_bytes;
      const device T* xp = x + ig * 32;
      const array<const device T*, 4> xa = {xp, xp, xp, xp};
      KqExtStream<G>::template dot_glu32s<T, 1>(
          g_row + boff, u_row + boff, short(ig % gpb), xa, ag, au);
    }
    return float2(ag.x, au.x);
  }
  if (C32 && (KqExtC32<G>::ok || KqExtC32<U>::ok)) {
    for (int ig = tx; 32 * ig < K; ig += nx) {
      const device T* xp = x + ig * 32;
      float4 a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[i] = kq_ld4(xp + 4 * i);
      }
      float4x4 l0, l1;
      float2 sc = kq_ext_deq32<G>(g_row, ig, l0, l1, luts);
      acc.x += sc.x *
              (dot(l0[0], a[0]) + dot(l0[1], a[1]) + dot(l0[2], a[2]) +
               dot(l0[3], a[3])) +
          sc.y *
              (dot(l1[0], a[4]) + dot(l1[1], a[5]) + dot(l1[2], a[6]) +
               dot(l1[3], a[7]));
      sc = kq_ext_deq32<U>(u_row, ig, l0, l1, uluts);
      acc.y += sc.x *
              (dot(l0[0], a[0]) + dot(l0[1], a[1]) + dot(l0[2], a[2]) +
               dot(l0[3], a[3])) +
          sc.y *
              (dot(l1[0], a[4]) + dot(l1[1], a[5]) + dot(l1[2], a[6]) +
               dot(l1[3], a[7]));
    }
    return acc;
  }
  if constexpr (metal::is_same_v<G, U> && KqExtStream<G>::ok) {
    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    for (int ich = tx; 16 * ich < K; ich += nx) {
      const int64_t boff = (int64_t)(ich / gch) * G::block_bytes;
      const device T* xp = x + ich * 16;
      const array<const device T*, 4> xa = {xp, xp, xp, xp};
      KqExtStream<G>::template dot_glu16s<T, 1>(
          g_row + boff, u_row + boff, short(ich % gch), xa, ag, au);
    }
    return float2(ag.x, au.x);
  }
  if constexpr (KqExtAffine<G>::ok && KqExtAffine<U>::ok) {
    for (int ich = tx; 16 * ich < K; ich += nx) {
      const device T* xp = x + ich * 16;
      const float4 a0 = kq_ld4(xp + 0);
      const float4 a1 = kq_ld4(xp + 4);
      const float4 a2 = kq_ld4(xp + 8);
      const float4 a3 = kq_ld4(xp + 12);
      const float4 as = a0 + a1 + a2 + a3;
      const float xsum = as.x + as.y + as.z + as.w;
      float4x4 lw;
      float dl, ml;
      KqExtAffine<G>::deq_chunk16a(
          g_row + (int64_t)(ich / gch) * G::block_bytes,
          short(ich % gch),
          lw,
          dl,
          ml);
      acc.x += dl *
              (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) +
               dot(lw[3], a3)) -
          ml * xsum;
      KqExtAffine<U>::deq_chunk16a(
          u_row + (int64_t)(ich / uch) * U::block_bytes,
          short(ich % uch),
          lw,
          dl,
          ml);
      acc.y += dl *
              (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) +
               dot(lw[3], a3)) -
          ml * xsum;
    }
    return acc;
  }
  int ich0 = tx;
  if (Step && KqExtStep<Codec>::glu && kq_ext_step) {
    const array<const device T*, 4> xa = {x, x, x, x};
    float4 ag = float4(0.0f), au = float4(0.0f);
    ich0 = kq_ext_glu_chunks<T, Codec, NX, 1>(
        g_row, u_row, xa, ich0, K, ag, au, luts, uluts);
    acc = float2(ag.x, au.x);
  }
  for (int ich = ich0; 16 * ich < K; ich += nx) {
    const device T* xp = x + ich * 16;
    const float4 a0 = kq_ld4(xp + 0);
    const float4 a1 = kq_ld4(xp + 4);
    const float4 a2 = kq_ld4(xp + 8);
    const float4 a3 = kq_ld4(xp + 12);
    float4x4 lw;
    float sc;
    KqTgLuts<G>::deq_chunk16s(
        g_row + (int64_t)(ich / gch) * G::block_bytes,
        short(ich % gch),
        lw,
        luts,
        sc);
    acc.x += sc *
        (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) + dot(lw[3], a3));
    KqTgLuts<U>::deq_chunk16s(
        u_row + (int64_t)(ich / uch) * U::block_bytes,
        short(ich % uch),
        lw,
        uluts,
        sc);
    acc.y += sc *
        (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) + dot(lw[3], a3));
  }
  return acc;
}

// Declares `name` and stages CodecT's decode LUTs into it (no-op, 16-byte
// stub array for table-free codecs). Gather threadgroups are (32, SG, 1)
// with SG simdgroups chosen by the host (kq_moe_pick_sg), so the staging
// stride comes from the launch.
#define KQ_EXT_STAGE_LUTS(CodecT, name)                                \
  threadgroup uint4 name##_v[(KqTgLuts<CodecT>::bytes + 15) / 16 + 1]; \
  threadgroup uint8_t* name =                                          \
      reinterpret_cast<threadgroup uint8_t*>(name##_v);                \
  if (KqTgLuts<CodecT>::bytes > 0) {                                   \
    KqTgLuts<CodecT>::stage(                                           \
        name, ushort(simd_gid * 32 + simd_lid), ushort(32 * tptg.y));  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                   \
  }

// NX-lane K-stripe reduction (row groups are consecutive lanes; only lane
// tx == 0 of each group holds the full sum afterwards). NX = 8 keeps the
// shipped 3-step order bit-identical.
template <int NX>
METAL_FUNC float kq_ext_reduce(float v) {
  const int nx = kq_ext_nx_of<NX>();
  if (nx >= 32) {
    v += simd_shuffle_down(v, 16);
  }
  if (nx >= 16) {
    v += simd_shuffle_down(v, 8);
  }
  if (nx >= 8) {
    v += simd_shuffle_down(v, 4);
  }
  if (nx >= 4) {
    v += simd_shuffle_down(v, 2);
  }
  if (nx >= 2) {
    v += simd_shuffle_down(v, 1);
  }
  return v;
}

// nvfp4 output scales (kq_out_scale.h). kq_moe_glu_kq_os.metal includes this
// header with KQ_MOE_OS 1 and instantiates the nvfp4 kernels from it, under
// the "_os" names of KQ_MOE_KERNEL. There each ext kernel below takes the
// scales of its call: the routed experts' at KQ_OUT_SCALE_SLOT (a GLU's
// gate) and a GLU's up at KQ_UP_SCALE_SLOT, in the mode of function constant
// 380, and with its shared bit one value for the shared expert at
// KQ_SHEXP_SCALE_SLOT (a GLU's gate, a mix's down) and a GLU's up at
// KQ_SHEXP_UP_SCALE_SLOT. A GLU scales gate and up before its biases and the
// activation; a mix scales each slot's weight. With KQ_MOE_OS 0 every hook
// is empty, so the other codecs' kernels compile from the source they had.
#ifndef KQ_MOE_OS
#define KQ_MOE_OS 0
#endif

#define KQ_UP_SCALE_SLOT 29
#define KQ_SHEXP_SCALE_SLOT 28
#define KQ_SHEXP_UP_SCALE_SLOT 27

#if KQ_MOE_OS
#define KQ_MOE_KERNEL(name) name##_os
#define KQ_MOE_DO(...) __VA_ARGS__
#define KQ_MOE_MUL(v, s) ((v) * (s))

#define KQ_UP_SCALE_ARG        \
  const device float* up_scale \
      [[buffer(KQ_UP_SCALE_SLOT), function_constant(kq_has_out_scale)]]
#define KQ_SHEXP_SCALE_ARG        \
  const device float* shexp_scale \
      [[buffer(KQ_SHEXP_SCALE_SLOT), function_constant(kq_has_shexp_scale)]]
#define KQ_SHEXP_UP_SCALE_ARG           \
  const device float* shexp_up_scale    \
      [[buffer(KQ_SHEXP_UP_SCALE_SLOT), \
        function_constant(kq_has_shexp_scale)]]
#define KQ_MOE_ARGS_ROUTED , KQ_OUT_SCALE_ARG
#define KQ_MOE_ARGS_GLU , KQ_OUT_SCALE_ARG, KQ_UP_SCALE_ARG
#define KQ_MOE_ARGS_SHEXP_GLU \
  , KQ_OUT_SCALE_ARG, KQ_UP_SCALE_ARG, KQ_SHEXP_SCALE_ARG, KQ_SHEXP_UP_SCALE_ARG
#define KQ_MOE_ARGS_MIX , KQ_OUT_SCALE_ARG, KQ_SHEXP_SCALE_ARG

// Scale of output row n of expert e, 1 when the call scales only its shared
// expert.
METAL_FUNC float kq_moe_row_scale(const device float* s, uint e, int N, int n) {
  return kq_has_out_scale ? kq_out_scale_col(kq_out_scale_at(s, e, N), n)
                          : 1.0f;
}

// The shared expert's scale, 1 when the call has none.
METAL_FUNC float kq_moe_shexp_scale(const device float* s) {
  return kq_has_shexp_scale ? s[0] : 1.0f;
}
#else
#define KQ_MOE_KERNEL(name) name
#define KQ_MOE_DO(...)
#define KQ_MOE_MUL(v, s) (v)
#define KQ_MOE_ARGS_ROUTED
#define KQ_MOE_ARGS_GLU
#define KQ_MOE_ARGS_SHEXP_GLU
#define KQ_MOE_ARGS_MIX
#endif

// The shared slots of a fused GLU whose shared expert ran on the dense
// route (kq_shexp_pre): out[t, R + j] = act(g[t, j], u[t, j]), g and u
// the gate and up products [T, NS * N], shared scales applied. Grid
// (N, NS, T) threads.
template <typename T, int ACT>
[[kernel]] void kq_moe_shexp_glu_pre(
    const device T* g [[buffer(0)]],
    const device T* u [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& N [[buffer(3)]],
    const constant int& R [[buffer(4)]],
    const constant float& limit [[buffer(5)]],
    KQ_GLU_ALPHA_ARG,
    uint3 gid [[thread_position_in_grid]],
    uint3 gsz [[threads_per_grid]]) {
  const int NS = int(gsz.y);
  const int64_t src = ((int64_t)gid.z * NS + gid.y) * N + gid.x;
  const int64_t dst = ((int64_t)gid.z * (R + NS) + R + gid.y) * N + gid.x;
  out[dst] = static_cast<T>(
      kq_glu_epilogue<ACT>(float(g[src]), float(u[src]), limit, KQ_GLU_ALPHA));
}

// clang-format off
#define instantiate_kq_moe_shexp_glu_pre(type)                         \
  instantiate_kernel("kq_moe_shexp_glu_pre_act_" #type,               \
      kq_moe_shexp_glu_pre, type, KQ_GLU_ACT_FC)
// clang-format on

template <
    typename T,
    typename Codec,
    int ACT,
    int NX = KQ_EXT_NXPSG,
    bool C32 = false>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_moe_glu_gather)(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device T* x [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K_rt [[buffer(5)]],
    const constant int& N_rt [[buffer(6)]],
    const constant float& limit [[buffer(7)]],
    KQ_GLU_ALPHA_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_GLU) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx; // rows per simdgroup (tptg.y simdgroups per tg)
  const int K = KQ_SHAPE(0, K_rt);
  const int N = KQ_SHAPE(1, N_rt);
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int R = tpg.y;
  const int expert = indices[tid.z * R + tid.y];
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  if (uint(expert) & KQ_MOE_ABSENT_ID) {
    if (tx == 0) {
      out[((int64_t)tid.z * R + tid.y) * N + out_row] = static_cast<T>(0.0f);
    }
    return;
  }
  KQ_MOE_DO(const float2 kq_s = float2(
                kq_moe_row_scale(out_scale, expert, N, out_row),
                kq_moe_row_scale(up_scale, expert, N, out_row));)

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * R + tid.y) * N;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  const float2 gu = kq_ext_glu_row_partial<T, Codec, NX, C32, true>(
      gw, uw, x, (int64_t)expert * N + out_row, K, tx, kq_luts);
  const float g = kq_ext_reduce<NX>(gu.x);
  const float u = kq_ext_reduce<NX>(gu.y);
  if (tx == 0) {
    out[out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
        KQ_MOE_MUL(g, kq_s.x), KQ_MOE_MUL(u, kq_s.y), limit, KQ_GLU_ALPHA));
  }
}

// Biased variants (gpt-oss experts): per-(expert, out_dim) f32 biases added
// to the accumulated dots before the epilogue / store. Only the uniform
// family carries biases; shexp/mix stay bias-free (no such checkpoints).
template <typename T, typename Codec, int ACT, int NX = KQ_EXT_NXPSG>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_moe_glu_gather_bias)(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device float* gb [[buffer(2)]],
    const device float* ub [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    const constant float& alpha [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_GLU) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int R = tpg.y;
  const int expert = indices[tid.z * R + tid.y];
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * R + tid.y) * N;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  const int64_t row = (int64_t)expert * N + out_row;
  KQ_MOE_DO(const float2 kq_s = float2(
                kq_moe_row_scale(out_scale, expert, N, out_row),
                kq_moe_row_scale(up_scale, expert, N, out_row));)
  // Bias loads issued before the dot-product loop so their DRAM latency
  // hides behind it instead of stalling the epilogue store.
  float gbv = 0.0f;
  float ubv = 0.0f;
  if (tx == 0) {
    gbv = gb[row];
    ubv = ub[row];
  }
  const float2 gu =
      kq_ext_glu_row_partial<T, Codec, NX>(gw, uw, x, row, K, tx, kq_luts);
  const float g = kq_ext_reduce<NX>(gu.x);
  const float u = kq_ext_reduce<NX>(gu.y);
  if (tx == 0) {
    out[out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
        KQ_MOE_MUL(g, kq_s.x) + gbv,
        KQ_MOE_MUL(u, kq_s.y) + ubv,
        limit,
        alpha));
  }
}

template <typename T, typename Codec, int NX = KQ_EXT_NXPSG>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv_bias)(
    const device uint8_t* w [[buffer(0)]],
    const device float* b [[buffer(1)]],
    const device T* x [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_ROUTED) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int R = tpg.y;
  const int64_t row_idx = (int64_t)tid.z * R + tid.y;
  const int expert = indices[row_idx];
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  x += row_idx * K;
  out += row_idx * N;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  const int64_t row = (int64_t)expert * N + out_row;
  KQ_MOE_DO(const float kq_s = kq_moe_row_scale(out_scale, expert, N, out_row);)
  float bv = 0.0f;
  if (tx == 0) {
    bv = b[row];
  }
  const float r = kq_ext_reduce<NX>(
      kq_ext_row_partial<T, Codec, NX>(w, x, row, K, tx, kq_luts));
  if (tx == 0) {
    out[out_row] = static_cast<T>(KQ_MOE_MUL(r, kq_s) + bv);
  }
}

template <typename T, typename Codec, int NX = KQ_EXT_NXPSG, bool C32 = false>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv)(
    const device uint8_t* w [[buffer(0)]],
    const device T* x [[buffer(1)]],
    const device uint32_t* indices [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& K_rt [[buffer(4)]],
    const constant int& N_rt [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_ROUTED) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const int K = KQ_SHAPE(0, K_rt);
  const int N = KQ_SHAPE(1, N_rt);
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int R = tpg.y;
  const int64_t row_idx = (int64_t)tid.z * R + tid.y;
  const int expert = indices[row_idx];
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  KQ_MOE_DO(const float kq_s = kq_moe_row_scale(out_scale, expert, N, out_row);)

  x += row_idx * K;
  out += row_idx * N;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  const float r = kq_ext_reduce<NX>(kq_ext_row_partial<T, Codec, NX, C32>(
      w, x, (int64_t)expert * N + out_row, K, tx, kq_luts));
  if (tx == 0) {
    out[out_row] = static_cast<T>(KQ_MOE_MUL(r, kq_s));
  }
}

// Dense one-row mat-vec through the c32 row step: the M = 1 quantized_matmul
// of the grid codecs. w is (N, row bytes), x one row of K. Dispatch: group
// (32, sg, 1), grid (N / (sg * 32 / NX), 1, 1).
template <typename T, typename Codec, int NX>
[[kernel]] void kq_ext_qmv_c32(
    const device uint8_t* w [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& K [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  const float r = kq_ext_reduce<NX>(kq_ext_row_partial<T, Codec, NX, true>(
      w, x, (int64_t)out_row, K, tx, kq_luts));
  if (tx == 0) {
    out[out_row] = static_cast<T>(r);
  }
}

template <
    typename T,
    typename Codec,
    typename SCodec,
    int ACT,
    int NX = KQ_EXT_NXPSG,
    bool C32 = false>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp)(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_SHEXP_GLU) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int n_route = kq_shexp_pre ? int(tpg.y) : int(tpg.y) - NS;
  const int slots = n_route + NS;
  const bool shared_slot = !kq_shexp_pre && int(tid.y) >= n_route;
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * slots + tid.y) * N;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  KQ_EXT_STAGE_LUTS(SCodec, kq_sluts)
  float2 gu;
  KQ_MOE_DO(float2 kq_s;)
  if (shared_slot) {
    KQ_MOE_DO(kq_s = float2(
                  kq_moe_shexp_scale(shexp_scale),
                  kq_moe_shexp_scale(shexp_up_scale));)
    // Shared slot j reads shared rows [j N, (j + 1) N).
    gu = kq_ext_glu_row_partial<T, SCodec, NX, C32>(
        sgw,
        suw,
        x,
        (int64_t)(int(tid.y) - n_route) * N + out_row,
        K,
        tx,
        kq_sluts);
  } else {
    const int expert = int(indices[tid.z * n_route + tid.y]);
    KQ_MOE_DO(kq_s = float2(
                  kq_moe_row_scale(out_scale, expert, N, out_row),
                  kq_moe_row_scale(up_scale, expert, N, out_row));)
    gu = kq_ext_glu_row_partial<
        T,
        Codec,
        NX,
        C32,
        metal::is_same_v<SCodec, KqF16xExt>>(
        gw, uw, x, (int64_t)expert * N + out_row, K, tx, kq_luts);
  }
  const float g = kq_ext_reduce<NX>(gu.x);
  const float u = kq_ext_reduce<NX>(gu.y);
  if (tx == 0) {
    out[out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
        KQ_MOE_MUL(g, kq_s.x), KQ_MOE_MUL(u, kq_s.y), limit, KQ_GLU_ALPHA));
  }
}

// kq_ext_moe_glu_gather_shexp with the shared expert's gate and up tensors
// each in its own codec (quantizers that pick a codec per tensor). The
// shared slot runs two single-row dots; the routed slots are unchanged.
template <
    typename T,
    typename Codec,
    typename SGCodec,
    typename SUCodec,
    int ACT,
    int NX = KQ_EXT_NXPSG>
[[kernel]] void kq_ext_moe_glu_gather_shexp2(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int n_route = tpg.y - NS;
  const bool shared_slot = int(tid.y) >= n_route;
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * tpg.y + tid.y) * N;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  KQ_EXT_STAGE_LUTS(SGCodec, kq_sgluts)
  KQ_EXT_STAGE_LUTS(SUCodec, kq_suluts)
  float2 gu;
  if (shared_slot) {
    const int64_t srow = (int64_t)(int(tid.y) - n_route) * N + out_row;
    gu.x = kq_ext_row_partial<T, SGCodec, NX>(sgw, x, srow, K, tx, kq_sgluts);
    gu.y = kq_ext_row_partial<T, SUCodec, NX>(suw, x, srow, K, tx, kq_suluts);
  } else {
    const int expert = int(indices[tid.z * n_route + tid.y]);
    gu = kq_ext_glu_row_partial<T, Codec, NX>(
        gw, uw, x, (int64_t)expert * N + out_row, K, tx, kq_luts);
  }
  const float g = kq_ext_reduce<NX>(gu.x);
  const float u = kq_ext_reduce<NX>(gu.y);
  if (tx == 0) {
    out[out_row] =
        static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
  }
}

// No-shared-expert mix (gemma-style MoE: plain score-weighted sum over the
// routed slots): indices and scores are both [T, S], every slot gathers from
// the expert stack.
template <typename T, typename Codec, int NX = KQ_EXT_NXPSG, bool C32 = false>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_ns)(
    const device uint8_t* w [[buffer(0)]],
    const device T* h [[buffer(1)]],
    const device uint32_t* indices [[buffer(2)]],
    const device float* scores [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& S [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_ROUTED) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  float result = 0.0f;
  for (int slot = 0; slot < S; slot++) {
    const uint e = indices[tid.z * S + slot];
    if (e & KQ_MOE_ABSENT_ID) {
      continue;
    }
    const int expert = int(e);
    const device T* xs = h + ((int64_t)tid.z * S + slot) * K;
    result += KQ_MOE_MUL(
                  scores[tid.z * S + slot],
                  kq_moe_row_scale(out_scale, expert, N, out_row)) *
        kq_ext_row_partial<T, Codec, NX, C32, true>(
                  w, xs, (int64_t)expert * N + out_row, K, tx, kq_luts);
  }
  result = kq_ext_reduce<NX>(result);
  if (tx == 0) {
    out[(int64_t)tid.z * N + out_row] = static_cast<T>(result);
  }
}

// Slot-parallel mix_ns: same math as kq_ext_gather_qmv_mix_ns with the S
// slot dots spread across S simdgroup pairs instead of a per-thread loop.
// The loop kernel launches N / 8 threadgroups at decode (T = 1); the
// per-thread slot loop leaves the device underfilled and the solo op runs
// at ~2/3 of its cross-call-overlapped bandwidth -- chained probe calls
// recover the gap, the real serialized decode graph does not. Widening
// K-lanes (NX = 16/32) shortens per-thread chains and measured
// flat-to-negative; this mapping keeps the chunk chains at NX = 8 length
// and multiplies resident threads by S. Each simdgroup owns one
// (slot, row-half); raw lane partials stage through threadgroup memory and
// the slot-0 simdgroup pair replays the loop kernel's serial score-FMA
// chain and 3-step lane reduce, so outputs are bit-identical to it.
// Dispatch: group (32, 2 * S, 1), grid (N / (2 * RPS), 1, T); host gates
// S <= KQ_MOE_SP_MAX_S.
#define KQ_MOE_SP_MAX_S 16

template <typename T, typename Codec, int NX = KQ_EXT_NXPSG, bool C32 = false>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_ns_sp)(
    const device uint8_t* w [[buffer(0)]],
    const device T* h [[buffer(1)]],
    const device uint32_t* indices [[buffer(2)]],
    const device float* scores [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& S [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_ROUTED) {
  constexpr int RPS = 32 / NX;
  const short tx = short(simd_lid % NX);
  const short ty = short(simd_lid / NX);
  const int slot = int(simd_gid >> 1);
  const short lrow = short((simd_gid & 1) * RPS) + ty;
  const int out_row = tid.x * (2 * RPS) + lrow;

  threadgroup uint4 kq_luts_v[(KqTgLuts<Codec>::bytes + 15) / 16 + 1];
  threadgroup uint8_t* kq_luts =
      reinterpret_cast<threadgroup uint8_t*>(kq_luts_v);
  if (KqTgLuts<Codec>::bytes > 0) {
    KqTgLuts<Codec>::stage(
        kq_luts, ushort(simd_gid * 32 + simd_lid), ushort(tptg.x * tptg.y));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float parts[2 * RPS][NX][KQ_MOE_SP_MAX_S];

  const uint expert = indices[tid.z * S + slot];
  const device T* xs = h + ((int64_t)tid.z * S + slot) * K;
  parts[lrow][tx][slot] = (expert & KQ_MOE_ABSENT_ID)
      ? 0.0f
      : kq_ext_row_partial<T, Codec, NX, C32, true>(
            w, xs, (int64_t)expert * N + out_row, K, tx, kq_luts);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (slot == 0) {
    float result = 0.0f;
    for (int s = 0; s < S; s++) {
      if (indices[tid.z * S + s] & KQ_MOE_ABSENT_ID) {
        continue;
      }
      result +=
          KQ_MOE_MUL(
              scores[tid.z * S + s],
              kq_moe_row_scale(out_scale, indices[tid.z * S + s], N, out_row)) *
          parts[lrow][tx][s];
    }
    result = kq_ext_reduce<NX>(result);
    if (tx == 0) {
      out[(int64_t)tid.z * N + out_row] = static_cast<T>(result);
    }
  }
}

template <
    typename T,
    typename Codec,
    typename SCodec,
    int NX = KQ_EXT_NXPSG,
    bool C32 = false>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv_mix)(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* sw [[buffer(1)]],
    const device T* h [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant int& K [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& S [[buffer(8)]],
    const constant int& SC [[buffer(9)]],
    const constant int& NS [[buffer(10)]],
    const constant int& SP [[buffer(11)]],
    KQ_SHEXP_PRE_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_MIX) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  KQ_EXT_STAGE_LUTS(SCodec, kq_sluts)
  const int n_route = S - NS;
  float result = 0.0f;
  for (int slot = 0; slot < n_route; slot++) {
    const int expert = int(indices[tid.z * n_route + slot]);
    const device T* xs = h + ((int64_t)tid.z * S + slot) * K;
    result += KQ_MOE_MUL(
                  scores[tid.z * SC + slot],
                  kq_moe_row_scale(out_scale, expert, N, out_row)) *
        kq_ext_row_partial<T, Codec, NX, C32>(
                  w, xs, (int64_t)expert * N + out_row, K, tx, kq_luts);
  }
  // Shared slot j reads columns [j K, (j + 1) K) of each shared row, the
  // K-wide row out_row * NS + j. SC == S - NS: an implicit weight of 1.
  // Each shared row runs in SP pieces, summed in piece order as the
  // slot-parallel kernel sums them.
  for (int slot = n_route; !kq_shexp_pre && slot < S; slot++) {
    const device T* xs = h + ((int64_t)tid.z * S + slot) * K;
    const int64_t srow = (int64_t)out_row * NS + (slot - n_route);
    float sp = kq_ext_piece_partial<T, SCodec, NX, C32>(
        sw, xs, srow, K, 0, SP, tx, kq_sluts);
    for (int q = 1; q < SP; q++) {
      sp += kq_ext_piece_partial<T, SCodec, NX, C32>(
          sw, xs, srow, K, q, SP, tx, kq_sluts);
    }
    result += KQ_MOE_MUL(
                  (SC == S ? scores[tid.z * SC + slot] : 1.0f),
                  kq_moe_shexp_scale(shexp_scale)) *
        sp;
  }
  result = kq_ext_reduce<NX>(result);
  if (tx == 0) {
    if (kq_shexp_pre) {
      result += KQ_MOE_MUL(
                    (SC == S ? scores[tid.z * SC + n_route] : 1.0f),
                    kq_moe_shexp_scale(shexp_scale)) *
          float(shexp_pre[(int64_t)tid.z * N + out_row]);
    }
    out[(int64_t)tid.z * N + out_row] = static_cast<T>(result);
  }
}

// Slot-parallel kq_ext_gather_qmv_mix: each simdgroup pair owns one routed
// slot or one of the SP pieces of a shared slot, as in
// kq_ext_gather_qmv_mix_ns_sp. The slot-0 pair replays the loop kernel's
// score chain and piece sums, so outputs are bit-identical to it.
// Dispatch: group (32, 2 * (S - NS + NS * SP), 1), or (32, 2 * (S - NS), 1)
// with kq_shexp_pre, grid (N / (2 * RPS), 1, T); host gates the pairs <=
// KQ_MOE_SP_MAX_S.
template <
    typename T,
    typename Codec,
    typename SCodec,
    int NX = KQ_EXT_NXPSG,
    bool C32 = false>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_sp)(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* sw [[buffer(1)]],
    const device T* h [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant int& K [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& S [[buffer(8)]],
    const constant int& SC [[buffer(9)]],
    const constant int& NS [[buffer(10)]],
    const constant int& SP [[buffer(11)]],
    KQ_SHEXP_PRE_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_MIX) {
  constexpr int RPS = 32 / NX;
  const short tx = short(simd_lid % NX);
  const short ty = short(simd_lid / NX);
  const int pair = int(simd_gid >> 1);
  const short lrow = short((simd_gid & 1) * RPS) + ty;
  const int out_row = tid.x * (2 * RPS) + lrow;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  KQ_EXT_STAGE_LUTS(SCodec, kq_sluts)

  threadgroup float parts[2 * RPS][NX][KQ_MOE_SP_MAX_S];

  const int n_route = S - NS;
  if (pair < n_route) {
    const int expert = int(indices[tid.z * n_route + pair]);
    const device T* xs = h + ((int64_t)tid.z * S + pair) * K;
    parts[lrow][tx][pair] = kq_ext_row_partial<T, Codec, NX, C32>(
        w, xs, (int64_t)expert * N + out_row, K, tx, kq_luts);
  } else {
    const int j = (pair - n_route) / SP;
    const device T* xs = h + ((int64_t)tid.z * S + n_route + j) * K;
    parts[lrow][tx][pair] = kq_ext_piece_partial<T, SCodec, NX, C32>(
        sw,
        xs,
        (int64_t)out_row * NS + j,
        K,
        pair - n_route - j * SP,
        SP,
        tx,
        kq_sluts);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (pair == 0) {
    float result = 0.0f;
    for (int s = 0; s < n_route; s++) {
      result += KQ_MOE_MUL(
                    scores[tid.z * SC + s],
                    kq_moe_row_scale(
                        out_scale, indices[tid.z * n_route + s], N, out_row)) *
          parts[lrow][tx][s];
    }
    // SC == S - NS: the shared slots' weight is an implicit 1. The dense
    // route leaves the shared parts unwritten.
    for (int j = 0; !kq_shexp_pre && j < NS; j++) {
      const int p0 = n_route + j * SP;
      float sp = parts[lrow][tx][p0];
      for (int q = 1; q < SP; q++) {
        sp += parts[lrow][tx][p0 + q];
      }
      result += KQ_MOE_MUL(
                    (SC == S ? scores[tid.z * SC + n_route + j] : 1.0f),
                    kq_moe_shexp_scale(shexp_scale)) *
          sp;
    }
    result = kq_ext_reduce<NX>(result);
    if (tx == 0) {
      if (kq_shexp_pre) {
        result += KQ_MOE_MUL(
                      (SC == S ? scores[tid.z * SC + n_route] : 1.0f),
                      kq_moe_shexp_scale(shexp_scale)) *
            float(shexp_pre[(int64_t)tid.z * N + out_row]);
      }
      out[(int64_t)tid.z * N + out_row] = static_cast<T>(result);
    }
  }
}

// ---------------------------------------------------------------------------
// Dedupe gathers for the MTP verify widths (T = 2..8 rows per step). The
// rows of a verify block route to overlapping expert sets (GLM-5.3-Flash
// measured 3.65 of 8 shared between two consecutive rows), and the plain
// gathers dequantize a shared expert once per (row, slot) pair. These
// kernels pair the (row, slot) pairs that route to one expert: the first
// pair in row-major order owns the expert, dequantizes its weight row
// once and dots it against both pairs' activation rows; the second pair's
// threadgroup returns before staging. A third pair on the same expert
// starts a new owner (pairs only: two accumulators keep the register
// budget of the single-row kernels). Per row the chunk accumulation and
// the reduce keep the single-row order, so the GLU outputs are
// bit-identical to the plain kernels. The shared expert pairs rows the
// same way (row 0 with row 1, row 2 with row 3, ...).
//   moe_glu_gather_dd / moe_glu_gather_shexp_dd: grid (N-tiles, slots, T).
//   gather_qmv_mix_ns_dd / gather_qmv_mix_dd: row pairs on the down
//     projection (kq_ext_gather_qmv_mix_pair), the loop kernel's launch
//     over row pairs, bit-identical to the loop kernels.
// ---------------------------------------------------------------------------

// One threadgroup LUT buffer sized for the larger of two codecs; the
// branch that runs stages its own tables (branch conditions are
// threadgroup-uniform, so the barrier inside is safe).
#define KQ_EXT_DECL_LUTS2(CodecA, CodecB, name)            \
  threadgroup uint4 name##_v                               \
      [((KqTgLuts<CodecA>::bytes > KqTgLuts<CodecB>::bytes \
             ? KqTgLuts<CodecA>::bytes                     \
             : KqTgLuts<CodecB>::bytes) +                  \
        15) /                                              \
           16 +                                            \
       1];                                                 \
  threadgroup uint8_t* name = reinterpret_cast<threadgroup uint8_t*>(name##_v);
#define KQ_EXT_STAGE_INTO(CodecT, name)                               \
  if (KqTgLuts<CodecT>::bytes > 0) {                                  \
    KqTgLuts<CodecT>::stage(                                          \
        name, ushort(simd_gid * 32 + simd_lid), ushort(32 * tptg.y)); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                  \
  }

// Pair ownership: pair p owns its expert when an even number of earlier
// pairs route to the same expert; it then also serves the next such pair.
METAL_FUNC int
kq_dd_partner(const device uint32_t* indices, int p, int P, uint32_t e) {
  int rank = 0;
  for (int q = 0; q < p; ++q) {
    rank += int(indices[q] == e);
  }
  if (rank & 1) {
    return -2; // served by the previous pair
  }
  for (int q = p + 1; q < P; ++q) {
    if (indices[q] == e) {
      return q;
    }
  }
  return -1; // sole owner
}

template <
    typename T,
    typename Codec,
    int NX,
    bool Step = false,
    bool C32 = false>
METAL_FUNC float2 kq_ext_span_partial_pair(
    const device uint8_t* w_row,
    const device T* x0,
    const device T* x1,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  const int nx = kq_ext_nx_of<NX>();
  constexpr short chpb = Codec::superblock / 16;
  float2 acc = float2(0.0f);
  if (KqExtC64<Codec>::ok) {
    for (int ic = tx; 64 * ic < K; ic += nx) {
      const int o = ic * 64;
      acc += kq_ext_dot64_rows<T, Codec, 2>(
                 w_row, ic, x0 + o, x1 + o, x0 + o, x0 + o, luts)
                 .xy;
    }
    return acc;
  }
  if (C32 && KqExtStream<Codec>::ok) {
    constexpr short gpb = Codec::superblock / 32;
    for (int ig = tx; 32 * ig < K; ig += nx) {
      const int o = ig * 32;
      const array<const device T*, 4> xa = {x0 + o, x1 + o, x0 + o, x0 + o};
      acc += KqExtStream<Codec>::template dot_group32s<T, 2>(
                 w_row + (int64_t)(ig / gpb) * Codec::block_bytes,
                 short(ig % gpb),
                 xa)
                 .xy;
    }
    return acc;
  }
  if (C32 && KqExtC32<Codec>::ok) {
    constexpr short gpb = Codec::superblock / 32;
    for (int ig = tx; 32 * ig < K; ig += nx) {
      float4x4 l0, l1;
      const float2 sc = KqExtC32<Codec>::deq_group32s(
          w_row + (int64_t)(ig / gpb) * Codec::block_bytes,
          short(ig % gpb),
          l0,
          l1,
          luts);
      const int o = ig * 32;
      acc.x += kq_ext_dot32(l0, l1, sc, x0 + o);
      acc.y += kq_ext_dot32(l0, l1, sc, x1 + o);
    }
    return acc;
  }
  if (KqExtStream<Codec>::ok) {
    for (int ich = tx; 16 * ich < K; ich += nx) {
      const int o = ich * 16;
      const array<const device T*, 4> xa = {x0 + o, x1 + o, x0 + o, x0 + o};
      acc += KqExtStream<Codec>::template dot_chunk16s<T, 2>(
                 w_row + (int64_t)(ich / chpb) * Codec::block_bytes,
                 short(ich % chpb),
                 xa)
                 .xy;
    }
    return acc;
  }
  int ich0 = tx;
  if (Step && KqExtStep<Codec>::down && kq_ext_step) {
    const array<const device T*, 4> xa = {x0, x1, x0, x0};
    float4 a4 = float4(0.0f);
    ich0 = kq_ext_rows_chunks<T, Codec, NX, 2>(w_row, xa, ich0, K, a4, luts);
    acc = a4.xy;
  }
  for (int ich = ich0; 16 * ich < K; ich += nx) {
    const device uint8_t* block =
        w_row + (int64_t)(ich / chpb) * Codec::block_bytes;
    float4x4 lw;
    float sc;
    KqTgLuts<Codec>::deq_chunk16s(block, short(ich % chpb), lw, luts, sc);
    const device T* xp = x0 + ich * 16;
    acc.x += sc *
        (dot(lw[0], kq_ld4(xp + 0)) + dot(lw[1], kq_ld4(xp + 4)) +
         dot(lw[2], kq_ld4(xp + 8)) + dot(lw[3], kq_ld4(xp + 12)));
    xp = x1 + ich * 16;
    acc.y += sc *
        (dot(lw[0], kq_ld4(xp + 0)) + dot(lw[1], kq_ld4(xp + 4)) +
         dot(lw[2], kq_ld4(xp + 8)) + dot(lw[3], kq_ld4(xp + 12)));
  }
  return acc;
}

template <
    typename T,
    typename Codec,
    int NX,
    bool Step = false,
    bool C32 = false>
METAL_FUNC float2 kq_ext_row_partial_pair(
    const device uint8_t* w,
    const device T* x0,
    const device T* x1,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  const int nb = K / Codec::superblock;
  return kq_ext_span_partial_pair<T, Codec, NX, Step, C32>(
      w + row * (int64_t)nb * Codec::block_bytes, x0, x1, K, tx, luts);
}

// kq_ext_piece_partial for two activation rows.
template <typename T, typename Codec, int NX>
METAL_FUNC float2 kq_ext_piece_partial_pair(
    const device uint8_t* w,
    const device T* x0,
    const device T* x1,
    int64_t row,
    int K,
    int q,
    int SP,
    short tx,
    const threadgroup uint8_t* luts) {
  const int nb = K / Codec::superblock;
  const int b0 = q * nb / SP;
  const int b1 = (q + 1) * nb / SP;
  return kq_ext_span_partial_pair<T, Codec, NX>(
      w + (row * nb + b0) * Codec::block_bytes,
      x0 + b0 * Codec::superblock,
      x1 + b0 * Codec::superblock,
      (b1 - b0) * Codec::superblock,
      tx,
      luts);
}

// GLU pair form: (gate, up) for row x0 in .xy and for row x1 in .zw.
template <
    typename T,
    typename Codec,
    int NX,
    bool Step = false,
    bool C32 = false>
METAL_FUNC float4 kq_ext_glu_row_partial_pair(
    const device uint8_t* gw,
    const device uint8_t* uw,
    const device T* x0,
    const device T* x1,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  typedef typename KqGluTraits<Codec>::gate G;
  typedef typename KqGluTraits<Codec>::up U;
  constexpr short gch = G::superblock / 16;
  constexpr short uch = U::superblock / 16;
  const device uint8_t* g_row =
      gw + row * (int64_t)(K / G::superblock) * G::block_bytes;
  const device uint8_t* u_row =
      uw + row * (int64_t)(K / U::superblock) * U::block_bytes;
  const threadgroup uint8_t* uluts = luts + KqGluTraits<Codec>::up_luts;
  const int nx = kq_ext_nx_of<NX>();
  float4 acc = float4(0.0f);
  if (KqExtC64<G>::ok || KqExtC64<U>::ok) {
    for (int ic = tx; 64 * ic < K; ic += nx) {
      const int o = ic * 64;
      const float4 g = kq_ext_dot64_rows<T, G, 2>(
          g_row, ic, x0 + o, x1 + o, x0 + o, x0 + o, luts);
      const float4 u = kq_ext_dot64_rows<T, U, 2>(
          u_row, ic, x0 + o, x1 + o, x0 + o, x0 + o, uluts);
      acc += float4(g.x, u.x, g.y, u.y);
    }
    return acc;
  }
  if constexpr (KqExtAffine<G>::ok && KqExtAffine<U>::ok) {
    for (int ich = tx; 16 * ich < K; ich += nx) {
      const device T* xp = x0 + ich * 16;
      const float4 a0 = kq_ld4(xp + 0);
      const float4 a1 = kq_ld4(xp + 4);
      const float4 a2 = kq_ld4(xp + 8);
      const float4 a3 = kq_ld4(xp + 12);
      const float4 as = a0 + a1 + a2 + a3;
      const float xsum0 = as.x + as.y + as.z + as.w;
      const device T* yp = x1 + ich * 16;
      const float4 b0 = kq_ld4(yp + 0);
      const float4 b1 = kq_ld4(yp + 4);
      const float4 b2 = kq_ld4(yp + 8);
      const float4 b3 = kq_ld4(yp + 12);
      const float4 bs = b0 + b1 + b2 + b3;
      const float xsum1 = bs.x + bs.y + bs.z + bs.w;
      float4x4 lw;
      float dl, ml;
      KqExtAffine<G>::deq_chunk16a(
          g_row + (int64_t)(ich / gch) * G::block_bytes,
          short(ich % gch),
          lw,
          dl,
          ml);
      acc.x += dl *
              (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) +
               dot(lw[3], a3)) -
          ml * xsum0;
      acc.z += dl *
              (dot(lw[0], b0) + dot(lw[1], b1) + dot(lw[2], b2) +
               dot(lw[3], b3)) -
          ml * xsum1;
      KqExtAffine<U>::deq_chunk16a(
          u_row + (int64_t)(ich / uch) * U::block_bytes,
          short(ich % uch),
          lw,
          dl,
          ml);
      acc.y += dl *
              (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) +
               dot(lw[3], a3)) -
          ml * xsum0;
      acc.w += dl *
              (dot(lw[0], b0) + dot(lw[1], b1) + dot(lw[2], b2) +
               dot(lw[3], b3)) -
          ml * xsum1;
    }
    return acc;
  }
  if constexpr (C32 && metal::is_same_v<G, U> && KqExtStream<G>::ok) {
    constexpr short gpb = G::superblock / 32;
    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    for (int ig = tx; 32 * ig < K; ig += nx) {
      const int64_t boff = (int64_t)(ig / gpb) * G::block_bytes;
      const int o = ig * 32;
      const array<const device T*, 4> xa = {x0 + o, x1 + o, x0 + o, x0 + o};
      KqExtStream<G>::template dot_glu32s<T, 2>(
          g_row + boff, u_row + boff, short(ig % gpb), xa, ag, au);
    }
    return float4(ag.x, au.x, ag.y, au.y);
  }
  if (C32 && (KqExtC32<G>::ok || KqExtC32<U>::ok)) {
    for (int ig = tx; 32 * ig < K; ig += nx) {
      float4x4 l0, l1;
      const int o = ig * 32;
      const float2 sg = kq_ext_deq32<G>(g_row, ig, l0, l1, luts);
      acc.x += kq_ext_dot32(l0, l1, sg, x0 + o);
      acc.z += kq_ext_dot32(l0, l1, sg, x1 + o);
      const float2 su = kq_ext_deq32<U>(u_row, ig, l0, l1, uluts);
      acc.y += kq_ext_dot32(l0, l1, su, x0 + o);
      acc.w += kq_ext_dot32(l0, l1, su, x1 + o);
    }
    return acc;
  }
  if constexpr (metal::is_same_v<G, U> && KqExtStream<G>::ok) {
    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    for (int ich = tx; 16 * ich < K; ich += nx) {
      const int64_t boff = (int64_t)(ich / gch) * G::block_bytes;
      const int o = ich * 16;
      const array<const device T*, 4> xa = {x0 + o, x1 + o, x0 + o, x0 + o};
      KqExtStream<G>::template dot_glu16s<T, 2>(
          g_row + boff, u_row + boff, short(ich % gch), xa, ag, au);
    }
    return float4(ag.x, au.x, ag.y, au.y);
  }
  int ich0 = tx;
  if (Step && KqExtStep<Codec>::glu && kq_ext_step) {
    const array<const device T*, 4> xa = {x0, x1, x0, x0};
    float4 ag = float4(0.0f), au = float4(0.0f);
    ich0 = kq_ext_glu_chunks<T, Codec, NX, 2>(
        g_row, u_row, xa, ich0, K, ag, au, luts, uluts);
    acc = float4(ag.x, au.x, ag.y, au.y);
  }
  for (int ich = ich0; 16 * ich < K; ich += nx) {
    const device T* xp = x0 + ich * 16;
    const float4 a0 = kq_ld4(xp + 0);
    const float4 a1 = kq_ld4(xp + 4);
    const float4 a2 = kq_ld4(xp + 8);
    const float4 a3 = kq_ld4(xp + 12);
    const device T* yp = x1 + ich * 16;
    float4x4 lw;
    float sc;
    KqTgLuts<G>::deq_chunk16s(
        g_row + (int64_t)(ich / gch) * G::block_bytes,
        short(ich % gch),
        lw,
        luts,
        sc);
    acc.x += sc *
        (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) + dot(lw[3], a3));
    acc.z += sc *
        (dot(lw[0], kq_ld4(yp + 0)) + dot(lw[1], kq_ld4(yp + 4)) +
         dot(lw[2], kq_ld4(yp + 8)) + dot(lw[3], kq_ld4(yp + 12)));
    KqTgLuts<U>::deq_chunk16s(
        u_row + (int64_t)(ich / uch) * U::block_bytes,
        short(ich % uch),
        lw,
        uluts,
        sc);
    acc.y += sc *
        (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) + dot(lw[3], a3));
    acc.w += sc *
        (dot(lw[0], kq_ld4(yp + 0)) + dot(lw[1], kq_ld4(yp + 4)) +
         dot(lw[2], kq_ld4(yp + 8)) + dot(lw[3], kq_ld4(yp + 12)));
  }
  return acc;
}

template <typename T, typename Codec, int ACT, int NX = KQ_EXT_NXPSG>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_moe_glu_gather_dd)(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device T* x [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant float& limit [[buffer(7)]],
    KQ_GLU_ALPHA_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_GLU) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int R = tpg.y;
  const int p = int(tid.z) * R + int(tid.y);
  const uint32_t expert = indices[p];
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  if (expert & KQ_MOE_ABSENT_ID) {
    if (tx == 0) {
      out[(int64_t)p * N + out_row] = static_cast<T>(0.0f);
    }
    return;
  }
  const int q = kq_dd_partner(indices, p, R * int(tpg.z), expert);
  if (q == -2) {
    return;
  }
  const int64_t wrow = (int64_t)expert * N + out_row;
  KQ_MOE_DO(const float2 kq_s = float2(
                kq_moe_row_scale(out_scale, expert, N, out_row),
                kq_moe_row_scale(up_scale, expert, N, out_row));)
  x += (int64_t)tid.z * K;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  if (q < 0) {
    const float2 gu = kq_ext_glu_row_partial<T, Codec, NX, false, true>(
        gw, uw, x, wrow, K, tx, kq_luts);
    const float g = kq_ext_reduce<NX>(gu.x);
    const float u = kq_ext_reduce<NX>(gu.y);
    if (tx == 0) {
      out[(int64_t)p * N + out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
          KQ_MOE_MUL(g, kq_s.x), KQ_MOE_MUL(u, kq_s.y), limit, KQ_GLU_ALPHA));
    }
    return;
  }
  const device T* x1 = x + (int64_t)(q / R - int(tid.z)) * K;
  const float4 gu = kq_ext_glu_row_partial_pair<T, Codec, NX, true>(
      gw, uw, x, x1, wrow, K, tx, kq_luts);
  const float g0 = kq_ext_reduce<NX>(gu.x);
  const float u0 = kq_ext_reduce<NX>(gu.y);
  const float g1 = kq_ext_reduce<NX>(gu.z);
  const float u1 = kq_ext_reduce<NX>(gu.w);
  if (tx == 0) {
    out[(int64_t)p * N + out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
        KQ_MOE_MUL(g0, kq_s.x), KQ_MOE_MUL(u0, kq_s.y), limit, KQ_GLU_ALPHA));
    out[(int64_t)q * N + out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
        KQ_MOE_MUL(g1, kq_s.x), KQ_MOE_MUL(u1, kq_s.y), limit, KQ_GLU_ALPHA));
  }
}

template <
    typename T,
    typename Codec,
    typename SCodec,
    int ACT,
    int NX = KQ_EXT_NXPSG>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp_dd)(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_SHEXP_GLU) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int n_route = kq_shexp_pre ? int(tpg.y) : int(tpg.y) - NS;
  const int slots = n_route + NS;
  const int T_ = int(tpg.z);
  const bool shared_slot = !kq_shexp_pre && int(tid.y) >= n_route;
  // Output rows are (row, slot) over `slots` slots. Partner q is the other
  // output row served by this threadgroup (-1: none, -2: served elsewhere).
  const int p = int(tid.z) * slots + int(tid.y);
  int q = -1;
  int q_row = 0;
  uint32_t expert = 0;
  if (shared_slot) {
    if (int(tid.z) & 1) {
      return;
    }
    if (int(tid.z) + 1 < T_) {
      q_row = int(tid.z) + 1;
      q = q_row * slots + int(tid.y);
    }
  } else {
    const int pr = int(tid.z) * n_route + int(tid.y);
    expert = indices[pr];
    const int qr = kq_dd_partner(indices, pr, n_route * T_, expert);
    if (qr == -2) {
      return;
    }
    if (qr >= 0) {
      q_row = qr / n_route;
      q = q_row * slots + (qr % n_route);
    }
  }
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  x += (int64_t)tid.z * K;

  const device T* x1 = q < 0 ? x : x + (int64_t)(q_row - int(tid.z)) * K;
  float4 gu = float4(0.0f);
  KQ_EXT_DECL_LUTS2(Codec, SCodec, kq_luts)
  KQ_MOE_DO(float2 kq_s;)
  if (shared_slot) {
    KQ_EXT_STAGE_INTO(SCodec, kq_luts)
    KQ_MOE_DO(kq_s = float2(
                  kq_moe_shexp_scale(shexp_scale),
                  kq_moe_shexp_scale(shexp_up_scale));)
    const int64_t srow = (int64_t)(int(tid.y) - n_route) * N + out_row;
    if (q < 0) {
      gu.xy = kq_ext_glu_row_partial<T, SCodec, NX>(
          sgw, suw, x, srow, K, tx, kq_luts);
    } else {
      gu = kq_ext_glu_row_partial_pair<T, SCodec, NX>(
          sgw, suw, x, x1, srow, K, tx, kq_luts);
    }
  } else {
    KQ_EXT_STAGE_INTO(Codec, kq_luts)
    const int64_t wrow = (int64_t)expert * N + out_row;
    KQ_MOE_DO(kq_s = float2(
                  kq_moe_row_scale(out_scale, expert, N, out_row),
                  kq_moe_row_scale(up_scale, expert, N, out_row));)
    if (q < 0) {
      gu.xy = kq_ext_glu_row_partial<
          T,
          Codec,
          NX,
          false,
          metal::is_same_v<SCodec, KqF16xExt>>(gw, uw, x, wrow, K, tx, kq_luts);
    } else {
      gu = kq_ext_glu_row_partial_pair<
          T,
          Codec,
          NX,
          metal::is_same_v<SCodec, KqF16xExt>>(
          gw, uw, x, x1, wrow, K, tx, kq_luts);
    }
  }
  const float g0 = kq_ext_reduce<NX>(gu.x);
  const float u0 = kq_ext_reduce<NX>(gu.y);
  const float g1 = kq_ext_reduce<NX>(gu.z);
  const float u1 = kq_ext_reduce<NX>(gu.w);
  if (tx == 0) {
    out[(int64_t)p * N + out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
        KQ_MOE_MUL(g0, kq_s.x), KQ_MOE_MUL(u0, kq_s.y), limit, KQ_GLU_ALPHA));
    if (q >= 0) {
      out[(int64_t)q * N + out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
          KQ_MOE_MUL(g1, kq_s.x), KQ_MOE_MUL(u1, kq_s.y), limit, KQ_GLU_ALPHA));
    }
  }
}

// Row-pair mix (mix_ns and the shexp-slot mix): the loop kernel's launch
// with each simdgroup serving rows (2z, 2z+1). Row 2z's slots run in slot
// order; a slot whose expert row 2z+1 also routes dots both activation
// rows against one dequantized weight chunk and parks the second row's
// lane partial by its slot. Row 2z+1's unshared slots follow, and its
// chain then runs in its own slot order, so both rows are bit-identical
// to the loop kernel. A row that routes one expert twice pairs its k-th
// copy with the other row's k-th copy. With SHEXP the last slot reads
// `sw` and pairs the two rows unconditionally.
// Dispatch: the loop kernel's group and grid with z = ceil(T / 2); host
// gates S <= KQ_MOE_SP_MAX_S.
template <typename T, typename Codec, typename SCodec, bool SHEXP, int NX>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_pair)(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* sw [[buffer(1)]],
    const device T* h [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant int& K [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& S [[buffer(8)]],
    const constant int& SC [[buffer(9)]],
    const constant int& T_ [[buffer(10)]],
    const constant int& NS [[buffer(11)]],
    const constant int& SP [[buffer(12)]],
    KQ_SHEXP_PRE_ARG,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_MIX) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  const int ra = 2 * int(tid.z);
  const int rb = ra + 1;
  const bool has_b = rb < T_;
  const int n_route = SHEXP ? S - NS : S;

  KQ_EXT_STAGE_LUTS(Codec, kq_luts)
  threadgroup uint4
      kq_sluts_v[(SHEXP ? (KqTgLuts<SCodec>::bytes + 15) / 16 : 0) + 1];
  threadgroup uint8_t* kq_sluts =
      reinterpret_cast<threadgroup uint8_t*>(kq_sluts_v);
  if (SHEXP && KqTgLuts<SCodec>::bytes > 0) {
    KqTgLuts<SCodec>::stage(
        kq_sluts, ushort(simd_gid * 32 + simd_lid), ushort(32 * tptg.y));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float pb[KQ_MOE_SP_MAX_S + 1];
  uint claimed = 0;
  float result = 0.0f;
  for (int slot = 0; slot < n_route; slot++) {
    const uint ea = indices[ra * n_route + slot];
    if (ea & KQ_MOE_ABSENT_ID) {
      continue;
    }
    const int expert = int(ea);
    const device T* xa = h + ((int64_t)ra * S + slot) * K;
    const int64_t wrow = (int64_t)expert * N + out_row;
    int sb = -1;
    if (has_b) {
      int k = 0;
      for (int u = 0; u < slot; ++u) {
        k += int(int(indices[ra * n_route + u]) == expert);
      }
      for (int u = 0; u < n_route; ++u) {
        if (int(indices[rb * n_route + u]) == expert) {
          if (k == 0) {
            sb = u;
            break;
          }
          --k;
        }
      }
    }
    if (sb >= 0) {
      const device T* xb = h + ((int64_t)rb * S + sb) * K;
      const float2 p = kq_ext_row_partial_pair<T, Codec, NX>(
          w, xa, xb, wrow, K, tx, kq_luts);
      result += KQ_MOE_MUL(
                    scores[ra * SC + slot],
                    kq_moe_row_scale(out_scale, expert, N, out_row)) *
          p.x;
      pb[sb] = p.y;
      claimed |= 1u << sb;
    } else {
      result += KQ_MOE_MUL(
                    scores[ra * SC + slot],
                    kq_moe_row_scale(out_scale, expert, N, out_row)) *
          kq_ext_row_partial<T, Codec, NX>(w, xa, wrow, K, tx, kq_luts);
    }
  }
  for (int slot = n_route; SHEXP && !kq_shexp_pre && slot < S; slot++) {
    // SC == S - NS: the shared slots' weight is an implicit 1
    const device T* xa = h + ((int64_t)ra * S + slot) * K;
    const float wa = KQ_MOE_MUL(
        SC == S ? scores[ra * SC + slot] : 1.0f,
        kq_moe_shexp_scale(shexp_scale));
    const int64_t srow = (int64_t)out_row * NS + (slot - n_route);
    // The shared row in SP pieces, summed in piece order as the loop
    // kernel sums them.
    if (has_b) {
      const device T* xb = h + ((int64_t)rb * S + slot) * K;
      float2 p = kq_ext_piece_partial_pair<T, SCodec, NX>(
          sw, xa, xb, srow, K, 0, SP, tx, kq_sluts);
      for (int q = 1; q < SP; q++) {
        p += kq_ext_piece_partial_pair<T, SCodec, NX>(
            sw, xa, xb, srow, K, q, SP, tx, kq_sluts);
      }
      result += wa * p.x;
      pb[slot] = p.y;
    } else {
      float p = kq_ext_piece_partial<T, SCodec, NX>(
          sw, xa, srow, K, 0, SP, tx, kq_sluts);
      for (int q = 1; q < SP; q++) {
        p += kq_ext_piece_partial<T, SCodec, NX>(
            sw, xa, srow, K, q, SP, tx, kq_sluts);
      }
      result += wa * p;
    }
  }
  result = kq_ext_reduce<NX>(result);
  if (tx == 0) {
    if (SHEXP && kq_shexp_pre) {
      result += KQ_MOE_MUL(
                    (SC == S ? scores[ra * SC + n_route] : 1.0f),
                    kq_moe_shexp_scale(shexp_scale)) *
          float(shexp_pre[(int64_t)ra * N + out_row]);
    }
    out[(int64_t)ra * N + out_row] = static_cast<T>(result);
  }
  if (!has_b) {
    return;
  }
  for (int slot = 0; slot < n_route; slot++) {
    const uint eb = indices[rb * n_route + slot];
    if (((claimed >> slot) & 1u) || (eb & KQ_MOE_ABSENT_ID)) {
      continue;
    }
    const int expert = int(eb);
    const device T* xb = h + ((int64_t)rb * S + slot) * K;
    pb[slot] = kq_ext_row_partial<T, Codec, NX>(
        w, xb, (int64_t)expert * N + out_row, K, tx, kq_luts);
  }
  result = 0.0f;
  for (int slot = 0; slot < n_route; slot++) {
    const uint eb = indices[rb * n_route + slot];
    if (eb & KQ_MOE_ABSENT_ID) {
      continue;
    }
    result += KQ_MOE_MUL(
                  scores[rb * SC + slot],
                  kq_moe_row_scale(out_scale, eb, N, out_row)) *
        pb[slot];
  }
  // the dense route leaves the shared pb unwritten
  for (int slot = n_route; SHEXP && !kq_shexp_pre && slot < S; slot++) {
    result += KQ_MOE_MUL(
                  (SC == S ? scores[rb * SC + slot] : 1.0f),
                  kq_moe_shexp_scale(shexp_scale)) *
        pb[slot];
  }
  result = kq_ext_reduce<NX>(result);
  if (tx == 0) {
    if (SHEXP && kq_shexp_pre) {
      result += KQ_MOE_MUL(
                    (SC == S ? scores[rb * SC + n_route] : 1.0f),
                    kq_moe_shexp_scale(shexp_scale)) *
          float(shexp_pre[(int64_t)rb * N + out_row]);
    }
    out[(int64_t)rb * N + out_row] = static_cast<T>(result);
  }
}

// ---------------------------------------------------------------------------
// Grouped gathers for the verify widths (T = 2..16 rows per step). The pair
// kernels above read an expert once per two (row, slot) pairs that route
// to it; these read it once per KQ_GRP_MAX. The pairs on one expert, in
// row-major order, form runs of KQ_GRP_MAX, and the threadgroup of a run's
// first pair (kq_grp_run) dequantizes each weight chunk once a pass and
// dots it with up to four members' activation rows a pass; the other
// pairs' threadgroups return before staging. The one, two and four row
// forms keep their sums in registers, and each member's chunk accumulation
// and reduce keep the single-row order. The shared expert runs as groups
// of consecutive rows.
//   moe_glu_gather_shexp_grp: grid (N-tiles, slots, T).
//   gather_qmv_mix_grp: the same grid on the down projection; it writes each
//     pair's row sums to a float32 [T, S, N] store, and kq_moe_mix_grp_sum
//     adds a row's slots under their scores.
// ---------------------------------------------------------------------------
#define KQ_GRP_MAX 8

// The run pair p of the P pairs of indices leads: its size, or 0 when p is
// not the first pair of its run, and its pairs in m (unused entries p).
// Each simdgroup reads the indices 32 at a time and gets the same answer,
// so a threadgroup returns as one.
METAL_FUNC int kq_grp_run(
    const device uint32_t* indices,
    int P,
    int p,
    uint lane,
    thread int* m) {
  const uint e = indices[p];
  int rank = 0;
  for (int q0 = 0; q0 < p; q0 += 32) {
    const int q = q0 + int(lane);
    rank += int(
        popcount(static_cast<ulong>(simd_ballot(q < p && indices[q] == e))));
  }
  if (rank % KQ_GRP_MAX != 0) {
    return 0;
  }
  for (int i = 0; i < KQ_GRP_MAX; ++i) {
    m[i] = p;
  }
  int n = 1;
  for (int q0 = p + 1; q0 < P && n < KQ_GRP_MAX; q0 += 32) {
    const int q = q0 + int(lane);
    ulong b = static_cast<ulong>(simd_ballot(q < P && indices[q] == e));
    for (; b != 0 && n < KQ_GRP_MAX; ++n) {
      m[n] = q0 + int(ctz(b));
      b &= b - 1;
    }
  }
  return n;
}

#define KQ_GRP_DOT16(lw, xp)                                 \
  (dot(lw[0], kq_ld4(xp + 0)) + dot(lw[1], kq_ld4(xp + 4)) + \
   dot(lw[2], kq_ld4(xp + 8)) + dot(lw[3], kq_ld4(xp + 12)))

template <typename T>
METAL_FUNC float kq_grp_affine16(
    const thread float4x4& lw,
    const device T* xp,
    float dl,
    float ml) {
  const float4 a0 = kq_ld4(xp + 0);
  const float4 a1 = kq_ld4(xp + 4);
  const float4 a2 = kq_ld4(xp + 8);
  const float4 a3 = kq_ld4(xp + 12);
  const float4 as = a0 + a1 + a2 + a3;
  return dl *
      (dot(lw[0], a0) + dot(lw[1], a1) + dot(lw[2], a2) + dot(lw[3], a3)) -
      ml * (as.x + as.y + as.z + as.w);
}

// kq_ext_row_partial for four activation rows, one sum per component.
template <typename T, typename Codec, int NX, bool Step = false>
METAL_FUNC float4 kq_ext_row_partial_quad(
    const device uint8_t* w,
    const device T* x0,
    const device T* x1,
    const device T* x2,
    const device T* x3,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  constexpr short chpb = Codec::superblock / 16;
  const int nb = K / Codec::superblock;
  const device uint8_t* w_row = w + row * (int64_t)nb * Codec::block_bytes;
  const int nx = kq_ext_nx_of<NX>();
  float4 acc = float4(0.0f);
  if (KqExtC64<Codec>::ok) {
    for (int ic = tx; 64 * ic < K; ic += nx) {
      const int o = ic * 64;
      acc += kq_ext_dot64_rows<T, Codec, 4>(
          w_row, ic, x0 + o, x1 + o, x2 + o, x3 + o, luts);
    }
    return acc;
  }
  if (KqExtStream<Codec>::ok) {
    constexpr short gpb = Codec::superblock / 32;
    for (int ig = tx; 32 * ig < K; ig += nx) {
      const int o = ig * 32;
      const array<const device T*, 4> xa = {x0 + o, x1 + o, x2 + o, x3 + o};
      acc += KqExtStream<Codec>::template dot_group32s<T, 4>(
          w_row + (int64_t)(ig / gpb) * Codec::block_bytes,
          short(ig % gpb),
          xa);
    }
    return acc;
  }
  if (KqExtC32<Codec>::ok) {
    constexpr short gpb = Codec::superblock / 32;
    for (int ig = tx; 32 * ig < K; ig += nx) {
      float4x4 l0, l1;
      const float2 sc = KqExtC32<Codec>::deq_group32s(
          w_row + (int64_t)(ig / gpb) * Codec::block_bytes,
          short(ig % gpb),
          l0,
          l1,
          luts);
      const int o = ig * 32;
      acc.x += kq_ext_dot32(l0, l1, sc, x0 + o);
      acc.y += kq_ext_dot32(l0, l1, sc, x1 + o);
      acc.z += kq_ext_dot32(l0, l1, sc, x2 + o);
      acc.w += kq_ext_dot32(l0, l1, sc, x3 + o);
    }
    return acc;
  }
  int ich0 = tx;
  if (Step && KqExtStep<Codec>::down && kq_ext_step) {
    const array<const device T*, 4> xa = {x0, x1, x2, x3};
    ich0 = kq_ext_rows_chunks<T, Codec, NX, 4>(w_row, xa, ich0, K, acc, luts);
  }
  for (int ich = ich0; 16 * ich < K; ich += nx) {
    float4x4 lw;
    float sc;
    KqTgLuts<Codec>::deq_chunk16s(
        w_row + (int64_t)(ich / chpb) * Codec::block_bytes,
        short(ich % chpb),
        lw,
        luts,
        sc);
    const int o = ich * 16;
    acc.x += sc * KQ_GRP_DOT16(lw, (x0 + o));
    acc.y += sc * KQ_GRP_DOT16(lw, (x1 + o));
    acc.z += sc * KQ_GRP_DOT16(lw, (x2 + o));
    acc.w += sc * KQ_GRP_DOT16(lw, (x3 + o));
  }
  return acc;
}

// kq_ext_glu_row_partial for four activation rows: gate sums in ag, up in au.
template <typename T, typename Codec, int NX>
METAL_FUNC void kq_ext_glu_row_partial_quad(
    const device uint8_t* gw,
    const device uint8_t* uw,
    const device T* x0,
    const device T* x1,
    const device T* x2,
    const device T* x3,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts,
    thread float4& ag,
    thread float4& au) {
  typedef typename KqGluTraits<Codec>::gate G;
  typedef typename KqGluTraits<Codec>::up U;
  constexpr short gch = G::superblock / 16;
  constexpr short uch = U::superblock / 16;
  const device uint8_t* g_row =
      gw + row * (int64_t)(K / G::superblock) * G::block_bytes;
  const device uint8_t* u_row =
      uw + row * (int64_t)(K / U::superblock) * U::block_bytes;
  const threadgroup uint8_t* uluts = luts + KqGluTraits<Codec>::up_luts;
  const int nx = kq_ext_nx_of<NX>();
  ag = float4(0.0f);
  au = float4(0.0f);
  if (KqExtC64<G>::ok || KqExtC64<U>::ok) {
    for (int ic = tx; 64 * ic < K; ic += nx) {
      const int o = ic * 64;
      ag += kq_ext_dot64_rows<T, G, 4>(
          g_row, ic, x0 + o, x1 + o, x2 + o, x3 + o, luts);
      au += kq_ext_dot64_rows<T, U, 4>(
          u_row, ic, x0 + o, x1 + o, x2 + o, x3 + o, uluts);
    }
    return;
  }
  if constexpr (KqExtAffine<G>::ok && KqExtAffine<U>::ok) {
    for (int ich = tx; 16 * ich < K; ich += nx) {
      const int o = ich * 16;
      float4x4 lw;
      float dl, ml;
      KqExtAffine<G>::deq_chunk16a(
          g_row + (int64_t)(ich / gch) * G::block_bytes,
          short(ich % gch),
          lw,
          dl,
          ml);
      ag.x += kq_grp_affine16(lw, x0 + o, dl, ml);
      ag.y += kq_grp_affine16(lw, x1 + o, dl, ml);
      ag.z += kq_grp_affine16(lw, x2 + o, dl, ml);
      ag.w += kq_grp_affine16(lw, x3 + o, dl, ml);
      KqExtAffine<U>::deq_chunk16a(
          u_row + (int64_t)(ich / uch) * U::block_bytes,
          short(ich % uch),
          lw,
          dl,
          ml);
      au.x += kq_grp_affine16(lw, x0 + o, dl, ml);
      au.y += kq_grp_affine16(lw, x1 + o, dl, ml);
      au.z += kq_grp_affine16(lw, x2 + o, dl, ml);
      au.w += kq_grp_affine16(lw, x3 + o, dl, ml);
    }
    return;
  }
  if constexpr (metal::is_same_v<G, U> && KqExtStream<G>::ok) {
    constexpr short gpb = G::superblock / 32;
    for (int ig = tx; 32 * ig < K; ig += nx) {
      const int64_t boff = (int64_t)(ig / gpb) * G::block_bytes;
      const int o = ig * 32;
      const array<const device T*, 4> xa = {x0 + o, x1 + o, x2 + o, x3 + o};
      KqExtStream<G>::template dot_glu32s<T, 4>(
          g_row + boff, u_row + boff, short(ig % gpb), xa, ag, au);
    }
    return;
  }
  if (KqExtC32<G>::ok || KqExtC32<U>::ok) {
    for (int ig = tx; 32 * ig < K; ig += nx) {
      float4x4 l0, l1;
      const int o = ig * 32;
      const float2 sg = kq_ext_deq32<G>(g_row, ig, l0, l1, luts);
      ag.x += kq_ext_dot32(l0, l1, sg, x0 + o);
      ag.y += kq_ext_dot32(l0, l1, sg, x1 + o);
      ag.z += kq_ext_dot32(l0, l1, sg, x2 + o);
      ag.w += kq_ext_dot32(l0, l1, sg, x3 + o);
      const float2 su = kq_ext_deq32<U>(u_row, ig, l0, l1, uluts);
      au.x += kq_ext_dot32(l0, l1, su, x0 + o);
      au.y += kq_ext_dot32(l0, l1, su, x1 + o);
      au.z += kq_ext_dot32(l0, l1, su, x2 + o);
      au.w += kq_ext_dot32(l0, l1, su, x3 + o);
    }
    return;
  }
  for (int ich = tx; 16 * ich < K; ich += nx) {
    const int o = ich * 16;
    float4x4 lw;
    float sc;
    KqTgLuts<G>::deq_chunk16s(
        g_row + (int64_t)(ich / gch) * G::block_bytes,
        short(ich % gch),
        lw,
        luts,
        sc);
    ag.x += sc * KQ_GRP_DOT16(lw, (x0 + o));
    ag.y += sc * KQ_GRP_DOT16(lw, (x1 + o));
    ag.z += sc * KQ_GRP_DOT16(lw, (x2 + o));
    ag.w += sc * KQ_GRP_DOT16(lw, (x3 + o));
    KqTgLuts<U>::deq_chunk16s(
        u_row + (int64_t)(ich / uch) * U::block_bytes,
        short(ich % uch),
        lw,
        uluts,
        sc);
    au.x += sc * KQ_GRP_DOT16(lw, (x0 + o));
    au.y += sc * KQ_GRP_DOT16(lw, (x1 + o));
    au.z += sc * KQ_GRP_DOT16(lw, (x2 + o));
    au.w += sc * KQ_GRP_DOT16(lw, (x3 + o));
  }
}

// One, two or four activation rows against one gate and up weight row,
// each by the form with that many sums. Rows past cnt repeat row 0.
template <typename T, typename Codec, int NX>
METAL_FUNC void kq_ext_glu_row_partial_grp(
    const device uint8_t* gw,
    const device uint8_t* uw,
    const device T* x,
    int4 xo,
    int cnt,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts,
    thread float4& ag,
    thread float4& au) {
  if (cnt == 1) {
    const float2 gu = kq_ext_glu_row_partial<T, Codec, NX, true>(
        gw, uw, x + xo.x, row, K, tx, luts);
    ag = float4(gu.x);
    au = float4(gu.y);
  } else if (cnt == 2) {
    const float4 gu = kq_ext_glu_row_partial_pair<T, Codec, NX, false, true>(
        gw, uw, x + xo.x, x + xo.y, row, K, tx, luts);
    ag = gu.xzxx;
    au = gu.ywyy;
  } else {
    kq_ext_glu_row_partial_quad<T, Codec, NX>(
        gw,
        uw,
        x + xo.x,
        x + xo.y,
        x + xo.z,
        x + xo.w,
        row,
        K,
        tx,
        luts,
        ag,
        au);
  }
}

template <typename T, typename Codec, int NX, bool Step = false>
METAL_FUNC float4 kq_ext_row_partial_grp(
    const device uint8_t* w,
    const device T* x,
    int4 xo,
    int cnt,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  if (cnt == 1) {
    return float4(kq_ext_row_partial<T, Codec, NX, true, Step>(
        w, x + xo.x, row, K, tx, luts));
  }
  if (cnt == 2) {
    return kq_ext_row_partial_pair<T, Codec, NX, Step, true>(
               w, x + xo.x, x + xo.y, row, K, tx, luts)
        .xyxx;
  }
  return kq_ext_row_partial_quad<T, Codec, NX, Step>(
      w, x + xo.x, x + xo.y, x + xo.z, x + xo.w, row, K, tx, luts);
}

template <
    typename T,
    typename Codec,
    typename SCodec,
    int ACT,
    int NX = KQ_EXT_NXPSG>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp_grp)(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]] KQ_MOE_ARGS_SHEXP_GLU) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int n_route = kq_shexp_pre ? int(tpg.y) : int(tpg.y) - NS;
  const int slots = n_route + NS;
  const int T_ = int(tpg.z);
  const bool shared_slot = !kq_shexp_pre && int(tid.y) >= n_route;
  // The group: rows tid.z on of the shared slot, or the pairs of the run
  // this pair leads.
  int cnt;
  int mem[KQ_GRP_MAX];
  if (shared_slot) {
    if (int(tid.z) % KQ_GRP_MAX != 0) {
      return;
    }
    cnt = min(KQ_GRP_MAX, T_ - int(tid.z));
  } else {
    cnt = kq_grp_run(
        indices,
        T_ * n_route,
        int(tid.z) * n_route + int(tid.y),
        simd_lid,
        mem);
    if (cnt == 0) {
      return;
    }
  }
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  KQ_MOE_DO(float2 kq_s;)
  KQ_EXT_DECL_LUTS2(Codec, SCodec, kq_luts)
  int expert = 0;
  if (shared_slot) {
    KQ_MOE_DO(kq_s = float2(
                  kq_moe_shexp_scale(shexp_scale),
                  kq_moe_shexp_scale(shexp_up_scale));)
    KQ_EXT_STAGE_INTO(SCodec, kq_luts)
  } else {
    KQ_EXT_STAGE_INTO(Codec, kq_luts)
    expert = int(indices[int(tid.z) * n_route + int(tid.y)]);
    KQ_MOE_DO(kq_s = float2(
                  kq_moe_row_scale(out_scale, expert, N, out_row),
                  kq_moe_row_scale(up_scale, expert, N, out_row));)
  }
  // Four members a pass: member i reads activation row mr[i] and writes
  // output pair mo[i] of the (row, slot) grid.
  for (int q0 = 0; q0 < cnt; q0 += 4) {
    const int qc = min(4, cnt - q0);
    int4 mr;
    int4 mo;
    float4 ag;
    float4 au;
    if (shared_slot) {
      mr = min(int4(int(tid.z) + q0) + int4(0, 1, 2, 3), int4(T_ - 1));
      mo = mr * slots + int(tid.y);
      kq_ext_glu_row_partial_grp<T, SCodec, NX>(
          sgw,
          suw,
          x,
          mr * K,
          qc,
          (int64_t)(int(tid.y) - n_route) * N + out_row,
          K,
          tx,
          kq_luts,
          ag,
          au);
    } else {
      const int4 m = int4(mem[q0], mem[q0 + 1], mem[q0 + 2], mem[q0 + 3]);
      mr = m / n_route;
      mo = mr * slots + (m - mr * n_route);
      kq_ext_glu_row_partial_grp<T, Codec, NX>(
          gw,
          uw,
          x,
          mr * K,
          qc,
          (int64_t)expert * N + out_row,
          K,
          tx,
          kq_luts,
          ag,
          au);
    }
    for (int i = 0; i < qc; ++i) {
      const float g = kq_ext_reduce<NX>(ag[i]);
      const float u = kq_ext_reduce<NX>(au[i]);
      if (tx == 0) {
        out[(int64_t)mo[i] * N + out_row] = static_cast<T>(kq_glu_epilogue<ACT>(
            KQ_MOE_MUL(g, kq_s.x), KQ_MOE_MUL(u, kq_s.y), limit, KQ_GLU_ALPHA));
      }
    }
  }
}

#if !KQ_MOE_OS
// kq_ext_moe_glu_gather_shexp_grp with the shared expert's gate and up
// tensors each in its own codec (kq_ext_moe_glu_gather_shexp2).
template <
    typename T,
    typename Codec,
    typename SGCodec,
    typename SUCodec,
    int ACT,
    int NX = KQ_EXT_NXPSG>
[[kernel]] void kq_ext_moe_glu_gather_shexp2_grp(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int slots = int(tpg.y);
  const int n_route = slots - NS;
  const int T_ = int(tpg.z);
  const bool shared_slot = int(tid.y) >= n_route;
  int cnt;
  int mem[KQ_GRP_MAX];
  if (shared_slot) {
    if (int(tid.z) % KQ_GRP_MAX != 0) {
      return;
    }
    cnt = min(KQ_GRP_MAX, T_ - int(tid.z));
  } else {
    cnt = kq_grp_run(
        indices,
        T_ * n_route,
        int(tid.z) * n_route + int(tid.y),
        simd_lid,
        mem);
    if (cnt == 0) {
      return;
    }
  }
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;

  KQ_EXT_DECL_LUTS2(Codec, SGCodec, kq_luts)
  KQ_EXT_DECL_LUTS2(SUCodec, SUCodec, kq_suluts)
  int expert = 0;
  if (shared_slot) {
    KQ_EXT_STAGE_INTO(SGCodec, kq_luts)
    KQ_EXT_STAGE_INTO(SUCodec, kq_suluts)
  } else {
    KQ_EXT_STAGE_INTO(Codec, kq_luts)
    expert = int(indices[int(tid.z) * n_route + int(tid.y)]);
  }
  for (int q0 = 0; q0 < cnt; q0 += 4) {
    const int qc = min(4, cnt - q0);
    int4 mr;
    int4 mo;
    float4 ag;
    float4 au;
    if (shared_slot) {
      mr = min(int4(int(tid.z) + q0) + int4(0, 1, 2, 3), int4(T_ - 1));
      mo = mr * slots + int(tid.y);
      const int64_t srow = (int64_t)(int(tid.y) - n_route) * N + out_row;
      ag = kq_ext_row_partial_grp<T, SGCodec, NX>(
          sgw, x, mr * K, qc, srow, K, tx, kq_luts);
      au = kq_ext_row_partial_grp<T, SUCodec, NX>(
          suw, x, mr * K, qc, srow, K, tx, kq_suluts);
    } else {
      const int4 m = int4(mem[q0], mem[q0 + 1], mem[q0 + 2], mem[q0 + 3]);
      mr = m / n_route;
      mo = mr * slots + (m - mr * n_route);
      kq_ext_glu_row_partial_grp<T, Codec, NX>(
          gw,
          uw,
          x,
          mr * K,
          qc,
          (int64_t)expert * N + out_row,
          K,
          tx,
          kq_luts,
          ag,
          au);
    }
    for (int i = 0; i < qc; ++i) {
      const float g = kq_ext_reduce<NX>(ag[i]);
      const float u = kq_ext_reduce<NX>(au[i]);
      if (tx == 0) {
        out[(int64_t)mo[i] * N + out_row] =
            static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
      }
    }
  }
}
#endif

// Row sums of every (row, slot) pair of a score-mixed down, to part
// [T, S, N] float32. h is [T, S, K]; the shared slots are the last NS and
// read sw as the mix kernels do. Grid (N-tiles, S, T), or (N-tiles, S - NS,
// T) when the dense route computed the shared slots.
template <typename T, typename Codec, typename SCodec, int NX = KQ_EXT_NXPSG>
[[kernel]] void KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_grp)(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* sw [[buffer(1)]],
    const device T* h [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device float* part [[buffer(5)]],
    const constant int& K [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& S [[buffer(8)]],
    const constant int& NS [[buffer(9)]],
    const constant int& NT [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int n_route = S - NS;
  const int T_ = int(tpg.z);
  const bool shared_slot = int(tid.y) >= n_route;
  int cnt;
  int mem[KQ_GRP_MAX];
  if (shared_slot) {
    if (int(tid.z) % KQ_GRP_MAX != 0) {
      return;
    }
    cnt = min(KQ_GRP_MAX, T_ - int(tid.z));
  } else {
    // An id that names no expert leaves its part rows unwritten
    // (kq_moe_mix_grp_sum skips its slot) and joins no run.
    if (indices[int(tid.z) * n_route + int(tid.y)] & KQ_MOE_ABSENT_ID) {
      return;
    }
    cnt = kq_grp_run(
        indices,
        T_ * n_route,
        int(tid.z) * n_route + int(tid.y),
        simd_lid,
        mem);
    if (cnt == 0) {
      return;
    }
  }
  KQ_EXT_DECL_LUTS2(Codec, SCodec, kq_luts)
  int expert = 0;
  if (shared_slot) {
    KQ_EXT_STAGE_INTO(SCodec, kq_luts)
  } else {
    KQ_EXT_STAGE_INTO(Codec, kq_luts)
    expert = int(indices[int(tid.z) * n_route + int(tid.y)]);
  }
  // NT tiles a threadgroup, so one run search and LUT stage serve them.
  const int tile_rows = int(tptg.y) * RPS;
  const int tile_end = min(N / tile_rows, (int(tid.x) + 1) * NT);
  for (int tile = int(tid.x) * NT; tile < tile_end; ++tile) {
    const int out_row = tile * tile_rows + int(simd_gid) * RPS + ty;
    // Four members a pass: member i is pair mp[i] of the [T, S] grid of h
    // and part.
    for (int q0 = 0; q0 < cnt; q0 += 4) {
      const int qc = min(4, cnt - q0);
      int4 mp;
      float4 acc;
      if (shared_slot) {
        mp = min(int4(int(tid.z) + q0) + int4(0, 1, 2, 3), int4(T_ - 1)) * S +
            int(tid.y);
        acc = kq_ext_row_partial_grp<T, SCodec, NX>(
            sw,
            h,
            mp * K,
            qc,
            (int64_t)out_row * NS + (int(tid.y) - n_route),
            K,
            tx,
            kq_luts);
      } else {
        const int4 m = int4(mem[q0], mem[q0 + 1], mem[q0 + 2], mem[q0 + 3]);
        const int4 r = m / n_route;
        mp = r * S + (m - r * n_route);
        acc = kq_ext_row_partial_grp<
            T,
            Codec,
            NX,
            metal::is_same_v<Codec, SCodec>>(
            w, h, mp * K, qc, (int64_t)expert * N + out_row, K, tx, kq_luts);
      }
      for (int i = 0; i < qc; ++i) {
        const float r = kq_ext_reduce<NX>(acc[i]);
        if (tx == 0) {
          part[(int64_t)mp[i] * N + out_row] = r;
        }
      }
    }
  }
}

// out[t, n] = sum over slots of score * part[t, slot, n], the shared slots
// under their score or an implicit 1 (SC == S - NS), or from shexp_pre
// [T, N] with kq_shexp_pre. With output scales a slot's weight carries the
// scale of its expert's row. A routed slot whose id names no expert
// (KQ_MOE_ABSENT_ID) adds nothing. Grid (N, 1, T) threads.
template <typename T>
[[kernel]] void KQ_MOE_KERNEL(kq_moe_mix_grp_sum)(
    const device float* part [[buffer(0)]],
    const device float* scores [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& N [[buffer(3)]],
    const constant int& S [[buffer(4)]],
    const constant int& SC [[buffer(5)]],
    const constant int& NS [[buffer(6)]],
    const device uint32_t* indices [[buffer(7)]],
    KQ_SHEXP_PRE_ARG,
    uint3 gid [[thread_position_in_grid]] KQ_MOE_ARGS_MIX) {
  const int n = int(gid.x);
  const int t = int(gid.z);
  const int n_route = S - NS;
  const device float* p = part + (int64_t)t * S * N + n;
  float result = 0.0f;
  for (int s = 0; s < n_route; ++s) {
    const uint e = indices[t * n_route + s];
    if (e & KQ_MOE_ABSENT_ID) {
      continue;
    }
    result +=
        KQ_MOE_MUL(scores[t * SC + s], kq_moe_row_scale(out_scale, e, N, n)) *
        p[(int64_t)s * N];
  }
  if (kq_shexp_pre) {
    result += KQ_MOE_MUL(
                  (SC == S ? scores[t * SC + n_route] : 1.0f),
                  kq_moe_shexp_scale(shexp_scale)) *
        float(shexp_pre[(int64_t)t * N + n]);
  } else {
    for (int s = n_route; s < S; ++s) {
      result += KQ_MOE_MUL(
                    (SC == S ? scores[t * SC + s] : 1.0f),
                    kq_moe_shexp_scale(shexp_scale)) *
          p[(int64_t)s * N];
    }
  }
  out[(int64_t)t * N + n] = static_cast<T>(result);
}

// clang-format off
#define instantiate_kq_ext_grp_nx(stem, traits, straits, type, nx, sfx)       \
  instantiate_kernel(                                                         \
      "kq_" stem "_moe_glu_gather_shexp_grp_act" sfx "_" #type,              \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp_grp), type, traits, straits, KQ_GLU_ACT_FC, nx) \
  instantiate_kq_ext_grp_mix_nx(stem, traits, straits, type, nx, sfx)

#define instantiate_kq_ext_grp_mix_nx(stem, traits, straits, type, nx, sfx)   \
  instantiate_kernel(                                                         \
      "kq_" stem "_gather_qmv_mix_grp" sfx "_" #type,                         \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_grp), type, traits, straits, nx)

// Kernel names "kq_<codec>_sx_<shared codec>_<op>_grp...", the shared codec
// named also when it is the routed one.
#define instantiate_kq_ext_grp(stem, traits, straits, type)                   \
  instantiate_kq_ext_grp_nx(stem, traits, straits, type, KQ_EXT_NX_FC, "")

#if KQ_MOE_OS
#define instantiate_kq_moe_grp_common()                                       \
  instantiate_kernel("kq_moe_mix_grp_sum_os_kq_x16", KQ_MOE_KERNEL(kq_moe_mix_grp_sum), kq_x16)
#else
#define instantiate_kq_moe_grp_common()                                       \
  instantiate_kernel("kq_moe_mix_grp_sum_kq_x16", KQ_MOE_KERNEL(kq_moe_mix_grp_sum), kq_x16)
#endif
// clang-format on

// ---------------------------------------------------------------------------
// Router top-k (codec-independent float kernel): score E logits, pick the
// top R (min-index tie-break), emit gather-ready indices [T, R] uint32 and
// mix scores [T, R + SHARED] float32 in one dispatch. SCORING == 0 is f32
// softmax; SCORING == 1 is sqrt(softplus(x)) (deepseek-v4), which has no
// global normalizer and requires NORM (renorm adds the model's 1e-20 guard
// since scores may be exactly 0); SCORING == 2 is sigmoid (deepseek-v3 /
// glm5 noaux-tc routing), also per-expert, renorm with the same guard when
// NORM. HAS_BIAS ranks selection by
// score + bias[expert] (e_score_correction_bias) while emitted scores stay
// unbiased. When SHARED == 1, column E of each logits row is the
// shared-expert gate logit and its sigmoid lands in scores slot R
// (qwen3-next); SHARED == 0 is the plain-MoE form (gemma). NORM selects
// renormalizing the picked scores to sum to 1 (norm_topk_prob; for softmax
// also exactly softmax-over-the-selected-logits, the gemma router
// semantics). HAS_PES scales each picked score by pes[expert] (gemma's
// learned per_expert_scale); SCALE is a uniform multiplier on emitted
// routed scores (deepseek-v4 routed_scaling_factor). pes/bias may be any
// bound buffer when HAS_PES/HAS_BIAS == 0. One threadgroup of 256 threads
// per token; E <= 1024, R <= 16 (host-checked).
// ---------------------------------------------------------------------------
#define KQ_ROUTER_MAX_E 1024
#define KQ_ROUTER_MAX_R 16
// Up to this R each simdgroup lists its own top R; past it a row lists
// the entries over a bound.
#define KQ_ROUTER_LIST_R 4
// Largest J (see the kernel) a row bounds its list at; past it every
// candidate is listed.
#define KQ_ROUTER_BOUND_J 2
// Longest list a row ranks as it is; a longer one is bounded again.
#define KQ_ROUTER_LIST_CAP 128

// Ranks entry i of the router's list of n (ranking values and experts)
// and, when it is in the top R, puts it in its slot.
METAL_FUNC void kq_router_rank(
    const threadgroup float4* dv,
    const threadgroup uint4* di,
    const threadgroup float* dp,
    int n,
    int i,
    int R,
    uint tid,
    device uint32_t* indices,
    threadgroup float* win_v,
    threadgroup uint* win_i) {
  const float4 cv4 = float4(reinterpret_cast<const threadgroup float*>(dv)[i]);
  const uint ci = reinterpret_cast<const threadgroup uint*>(di)[i];
  const uint4 ci4 = uint4(ci);
  uint4 acc = uint4(0);
  const int nb = n / 4;
  for (int b = 0; b < nb; b++) {
    const uint4 gt = select(uint4(0), uint4(1), dv[b] > cv4);
    const uint4 eq = select(uint4(0), uint4(1), dv[b] == cv4);
    const uint4 lo = select(uint4(0), uint4(1), di[b] < ci4);
    acc += gt | (eq & lo);
  }
  if (n % 4) {
    // The slots past the list's end hold stale entries.
    const uint4 in =
        select(uint4(0), uint4(1), int4(4 * nb) + int4(0, 1, 2, 3) < int4(n));
    const uint4 gt = select(uint4(0), uint4(1), dv[nb] > cv4);
    const uint4 eq = select(uint4(0), uint4(1), dv[nb] == cv4);
    const uint4 lo = select(uint4(0), uint4(1), di[nb] < ci4);
    acc += in & (gt | (eq & lo));
  }
  const uint rank = acc.x + acc.y + acc.z + acc.w;
  if (rank < uint(R)) {
    indices[(int64_t)tid * R + rank] = ci;
    // Emitted score is the unbiased one.
    win_v[rank] = dp[i];
    win_i[rank] = ci;
  }
}

// The J-th best of a simdgroup's values v[k] (of entries lid + k * NT under
// n), counted with repeats: the largest value under the last, until J
// entries are at or above it. Each step adds an entry or finds none under
// the last and gives -inf, so a simdgroup of fewer than J gives -inf.
template <int NT>
METAL_FUNC float kq_router_jth(const thread float* v, int n, int J, uint lid) {
  float cur = 0.0f;
  int c = 0;
  for (int j = 0; j < J && c < J; j++) {
    float lm = -INFINITY;
    for (int k = 0, x = lid; x < n; k++, x += NT) {
      if (j == 0 || v[k] < cur) {
        lm = metal::max(lm, v[k]);
      }
    }
    cur = simd_max(lm);
    int m = 0;
    for (int k = 0, x = lid; x < n; k++, x += NT) {
      m += v[k] >= cur ? 1 : 0;
    }
    c = simd_sum(m);
  }
  return cur;
}

template <typename T, int SPACE>
struct kq_router_ptr {
  typedef const device T* ctype;
};
template <typename T>
struct kq_router_ptr<T, 1> {
  typedef const device coherent(device) T* ctype;
};
template <typename T>
struct kq_router_ptr<T, 2> {
  typedef const threadgroup T* ctype;
};

template <typename T, int SPACE>
inline void kq_moe_router_topk_row(
    typename kq_router_ptr<T, SPACE>::ctype lrow,
    device uint32_t* indices,
    device float* scores,
    const int E,
    const int R,
    const int NORM,
    const int SHARED,
    const device float* pes,
    const int HAS_PES,
    const device float* bias,
    const int HAS_BIAS,
    const int SCORING,
    const float SCALE,
    const uint tid,
    const uint lid,
    const uint simd_gid,
    const uint simd_lid,
    threadgroup float* red_m,
    threadgroup float* red_s,
    threadgroup float* sg_t,
    threadgroup float4* mem_v4,
    threadgroup uint4* mem_i4,
    threadgroup float* mem_p,
    threadgroup atomic_uint* n_mem,
    threadgroup atomic_uint* eqm,
    threadgroup float* win_v,
    threadgroup uint* win_i) {
  constexpr int NT = 256;
  constexpr int NSG = NT / 32;
  constexpr int OWN = KQ_ROUTER_MAX_E / NT;
  constexpr uint NEG_INF = 0xff800000u;
  constexpr uint NONE = 0xffffffffu;

  // This thread's experts are lid, lid + NT, ...: their scores stay in
  // registers. SCORING is threadgroup-uniform, so the barrier inside the
  // softmax arm is safe.
  float pl[OWN];
  if (SCORING == 1) {
    for (int k = 0, e = lid; e < E; k++, e += NT) {
      const float x = float(lrow[e]);
      // Stable softplus: max(x, 0) + log1p(exp(-|x|)); series for tiny z
      // where log(1 + z) loses bits.
      const float z = metal::exp(-metal::abs(x));
      const float l1p =
          (z < 1e-4f) ? metal::fma(-0.5f * z, z, z) : metal::log(1.0f + z);
      pl[k] = metal::sqrt(metal::max(x, 0.0f) + l1p);
    }
  } else if (SCORING == 2) {
    for (int k = 0, e = lid; e < E; k++, e += NT) {
      pl[k] = 1.0f / (1.0f + metal::exp(-float(lrow[e])));
    }
  } else {
    float m = -INFINITY;
    for (int e = lid; e < E; e += NT) {
      m = metal::max(m, float(lrow[e]));
    }
    m = simd_max(m);
    if (simd_lid == 0) {
      red_m[simd_gid] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = red_m[0];
    for (int i = 1; i < NSG; i++) {
      gmax = metal::max(gmax, red_m[i]);
    }

    float s = 0;
    for (int k = 0, e = lid; e < E; k++, e += NT) {
      const float v = metal::exp(float(lrow[e]) - gmax);
      pl[k] = v;
      s += v;
    }
    s = simd_sum(s);
    if (simd_lid == 0) {
      red_s[simd_gid] = s;
    }
  }

  // Ranking values. A NaN entry and a -inf entry are not candidates; -inf
  // marks both. Tested on the bits: under fast-math a float NaN test may
  // fold away and a compare against NaN may come out either way, which is
  // how a NaN row once produced 0xffffffff.
  float kv[OWN];
  for (int k = 0, e = lid; e < E; k++, e += NT) {
    float v = pl[k];
    if (HAS_BIAS) {
      v += bias[e];
    }
    const uint vb = as_type<uint>(v);
    const bool skip =
        ((vb & 0x7f800000u) == 0x7f800000u && (vb & 0x007fffffu) != 0u) ||
        vb == NEG_INF;
    kv[k] = skip ? as_type<float>(NEG_INF) : v;
  }

  // The order is: candidates by value, the lower expert first on a tie,
  // then the entries that are not candidates by expert. The slot of a
  // listed entry is how many listed entries come before it.
  threadgroup float* mem_v = reinterpret_cast<threadgroup float*>(mem_v4);
  threadgroup uint* mem_i = reinterpret_cast<threadgroup uint*>(mem_i4);
  if (R <= KQ_ROUTER_LIST_R) {
    // An expert in the row's top R is in its simdgroup's top R, so each
    // simdgroup lists its own top R with simd reductions and no barrier.
    uint taken = 0;
    for (int r = 0; r < R; r++) {
      float bv = -INFINITY;
      uint bi = NONE;
      uint fi = NONE;
      for (int k = 0, e = lid; e < E; k++, e += NT) {
        if ((taken >> k) & 1u) {
          continue;
        }
        const float v = kv[k];
        if (as_type<uint>(v) == NEG_INF) {
          fi = metal::min(fi, uint(e));
        } else if (bi == NONE || v > bv || (v == bv && uint(e) < bi)) {
          bv = v;
          bi = uint(e);
        }
      }
      const float sv = simd_max(bv);
      uint wi = simd_min((bi != NONE && bv == sv) ? bi : NONE);
      float wv = sv;
      if (wi == NONE) {
        wi = simd_min(fi);
        wv = as_type<float>(NEG_INF);
      }
      const int c = int(simd_gid) * R + r;
      if (wi == NONE) {
        if (simd_lid == 0) {
          mem_v[c] = wv;
          mem_i[c] = NONE;
          mem_p[c] = 0.0f;
        }
      } else if (wi % uint(NT) == lid) {
        const uint k = wi / uint(NT);
        taken |= 1u << k;
        mem_v[c] = wv;
        mem_i[c] = wi;
        mem_p[c] = pl[k];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One thread per list entry, one barrier for any R.
    const int NC = NSG * R;
    if (int(lid) < NC && mem_i[lid] != NONE) {
      kq_router_rank(
          mem_v4, mem_i4, mem_p, NC, lid, R, tid, indices, win_v, win_i);
    }
  } else {
    // A bound t with at least R entries at or above it holds the row's top
    // R: each of the S simdgroups with experts finds the J-th best ranking
    // value of its own (J = ceil(R / S)) and t is the least of those.
    // Entries over t are listed and each ranks itself among them; the
    // entries at t follow by expert. Rows of all one value or of no
    // candidates have nothing over t.
    constexpr uint WORD = 32;
    const int S = metal::min(NSG, (E + int(WORD) - 1) / int(WORD));
    const int J = (R + S - 1) / S;
    if (lid < 2) {
      atomic_store_explicit(&n_mem[lid], 0u, memory_order_relaxed);
    }
    if (J <= KQ_ROUTER_BOUND_J && int(simd_gid) < S) {
      const float cur = kq_router_jth<NT>(kv, E, J, lid);
      if (simd_lid == 0) {
        sg_t[simd_gid] = cur;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float t = as_type<float>(NEG_INF);
    if (J <= KQ_ROUTER_BOUND_J) {
      t = sg_t[0];
      for (int i = 1; i < S; i++) {
        t = metal::min(t, sg_t[i]);
      }
    }
    uint mine = 0;
    for (int k = 0, e = lid; e < E; k++, e += NT) {
      mine += kv[k] > t ? 1u : 0u;
    }
    uint at = simd_sum(mine);
    if (simd_lid == 0 && at > 0) {
      at = atomic_fetch_add_explicit(&n_mem[0], at, memory_order_relaxed);
    }
    at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(mine);
    // A simdgroup's k-th experts are one word of the bits at t.
    for (int k = 0, e0 = int(lid - simd_lid); e0 < E; k++, e0 += NT) {
      const int e = e0 + int(simd_lid);
      const bool in = e < E;
      const uint w = uint(uint64_t(simd_ballot(in && kv[k] == t)));
      if (simd_lid == 0) {
        atomic_store_explicit(&eqm[e0 / int(WORD)], w, memory_order_relaxed);
      }
      if (in && kv[k] > t) {
        mem_v[at] = kv[k];
        mem_i[at] = uint(e);
        mem_p[at] = pl[k];
        at++;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int g = int(atomic_load_explicit(&n_mem[0], memory_order_relaxed));
    if (g > KQ_ROUTER_LIST_CAP) {
      // A long list (most of the row over t, as when a simdgroup's experts
      // all score far under the rest) is bounded again over its own slots:
      // entry i to thread i % NT.
      float rv[OWN];
      uint ri[OWN];
      float rp[OWN];
      for (int k = 0, i = lid; i < g; k++, i += NT) {
        rv[k] = mem_v[i];
        ri[k] = mem_i[i];
        rp[k] = mem_p[i];
      }
      const int S2 = metal::min(NSG, g / int(WORD));
      const int J2 = (R + S2 - 1) / S2;
      if (int(simd_gid) < S2) {
        const float cur = kq_router_jth<NT>(rv, g, J2, lid);
        if (simd_lid == 0) {
          sg_t[simd_gid] = cur;
        }
      }
      if (lid < KQ_ROUTER_MAX_E / WORD) {
        atomic_store_explicit(&eqm[lid], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // The new bound is never under t: the list is all over it.
      float t2 = sg_t[0];
      for (int i = 1; i < S2; i++) {
        t2 = metal::min(t2, sg_t[i]);
      }
      t = metal::max(t, t2);
      mine = 0;
      for (int k = 0, i = lid; i < g; k++, i += NT) {
        mine += rv[k] > t ? 1u : 0u;
      }
      at = simd_sum(mine);
      if (simd_lid == 0 && at > 0) {
        at = atomic_fetch_add_explicit(&n_mem[1], at, memory_order_relaxed);
      }
      at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(mine);
      for (int k = 0, i = lid; i < g; k++, i += NT) {
        if (rv[k] > t) {
          mem_v[at] = rv[k];
          mem_i[at] = ri[k];
          mem_p[at] = rp[k];
          at++;
        }
      }
      for (int k = 0, e = lid; e < E; k++, e += NT) {
        if (kv[k] == t) {
          atomic_fetch_or_explicit(
              &eqm[uint(e) / WORD],
              1u << (uint(e) % WORD),
              memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      g = int(atomic_load_explicit(&n_mem[1], memory_order_relaxed));
    }

    for (int i = lid; i < g; i += NT) {
      kq_router_rank(
          mem_v4, mem_i4, mem_p, g, i, R, tid, indices, win_v, win_i);
    }
    if (g < R) {
      // The entries at t follow, the lower expert first: lane l holds word
      // l of the bits and the count of the words before it.
      const uint wl =
          atomic_load_explicit(&eqm[simd_lid], memory_order_relaxed);
      const uint before = simd_prefix_exclusive_sum(uint(metal::popcount(wl)));
      for (int k = 0, e0 = int(lid - simd_lid); e0 < E; k++, e0 += NT) {
        const ushort wd = ushort(e0 / int(WORD));
        const uint w = simd_shuffle(wl, wd);
        const uint rank = uint(g) + simd_shuffle(before, wd) +
            metal::popcount(w & ((1u << simd_lid) - 1u));
        if (e0 + int(simd_lid) < E && ((w >> simd_lid) & 1u) &&
            rank < uint(R)) {
          indices[(int64_t)tid * R + rank] = uint(e0) + simd_lid;
          win_v[rank] = pl[k];
          win_i[rank] = uint(e0) + simd_lid;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // One thread a slot. Each sums the picked scores in slot order, as one
  // thread did before.
  device float* srow = scores + (int64_t)tid * (R + SHARED);
  if (int(lid) < R) {
    float gsum = 1.0f;
    if (SCORING == 0) {
      gsum = 0;
      for (int i = 0; i < NSG; i++) {
        gsum += red_s[i];
      }
    }
    float ps = 0;
    for (int r = 0; r < R; r++) {
      ps += win_v[r];
    }
    const float denom = NORM ? (SCORING != 0 ? ps + 1e-20f : ps) : gsum;
    float sv = win_v[lid] / denom;
    if (HAS_PES) {
      sv *= pes[win_i[lid]];
    }
    srow[lid] = sv * SCALE;
  } else if (SHARED && int(lid) == R) {
    srow[R] = 1.0f / (1.0f + metal::exp(-float(lrow[E])));
  }
}

template <typename T>
[[kernel]] void kq_moe_router_topk(
    const device T* logits [[buffer(0)]],
    device uint32_t* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    const constant int& E_rt [[buffer(3)]],
    const constant int& R_rt [[buffer(4)]],
    const constant int& NORM_rt [[buffer(5)]],
    const constant int& SHARED_rt [[buffer(6)]],
    const device float* pes [[buffer(7)]],
    const constant int& HAS_PES_rt [[buffer(8)]],
    const device float* bias [[buffer(9)]],
    const constant int& HAS_BIAS_rt [[buffer(10)]],
    const constant int& SCORING_rt [[buffer(11)]],
    const constant float& SCALE [[buffer(12)]],
    uint tid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int NT = 256;
  constexpr int NSG = NT / 32;
  const int E = KQ_SHAPE(0, E_rt);
  const int R = KQ_SHAPE(1, R_rt);
  const int NORM = KQ_SHAPE(2, NORM_rt);
  const int SHARED = KQ_SHAPE(3, SHARED_rt);
  const int HAS_PES = KQ_SHAPE(4, HAS_PES_rt);
  const int HAS_BIAS = KQ_SHAPE(5, HAS_BIAS_rt);
  const int SCORING = KQ_SHAPE(6, SCORING_rt);
  threadgroup float red_m[NSG];
  threadgroup float red_s[NSG];
  threadgroup float sg_t[NSG];
  threadgroup float4 mem_v4[KQ_ROUTER_MAX_E / 4];
  threadgroup uint4 mem_i4[KQ_ROUTER_MAX_E / 4];
  threadgroup float mem_p[KQ_ROUTER_MAX_E];
  threadgroup atomic_uint n_mem[2];
  threadgroup atomic_uint eqm[KQ_ROUTER_MAX_E / 32];
  threadgroup float win_v[KQ_ROUTER_MAX_R];
  threadgroup uint win_i[KQ_ROUTER_MAX_R];

  const device T* lrow = logits + (int64_t)tid * (E + SHARED);
  kq_moe_router_topk_row<T, 0>(
      lrow,
      indices,
      scores,
      E,
      R,
      NORM,
      SHARED,
      pes,
      HAS_PES,
      bias,
      HAS_BIAS,
      SCORING,
      SCALE,
      tid,
      lid,
      simd_gid,
      simd_lid,
      red_m,
      red_s,
      sg_t,
      mem_v4,
      mem_i4,
      mem_p,
      n_mem,
      eqm,
      win_v,
      win_i);
}

template <typename U>
struct KqRouterRun8 {
  float4 lo;
  float4 hi;
  static METAL_FUNC KqRouterRun8 load(const device U* p, bool inside) {
    if (!inside) {
      return {float4(0.0f), float4(0.0f)};
    }
    return {kq_ld4(p), kq_ld4(p + 4)};
  }
  METAL_FUNC float operator[](int i) const thread {
    return i < 4 ? lo[i] : hi[i - 4];
  }
};

// Single-dispatch fused router MMA matmul + top-k for T <= 8 * F rows and
// float32 weight [E + SHARED, K] with K % 8 == 0. Phase 1 runs the exact
// kq_skinny_mma 8x8 simdgroup MMA matmul (8 output columns per threadgroup,
// 8 simdgroups splitting K), writing device-coherent float logits. The last
// arriving threadgroup resets arrive[0] to zero (direct replay) and runs
// kq_moe_router_topk_row for each token row using dynamic threadgroup memory.
template <typename XT, int F>
[[kernel]] void kq_moe_router_matmul_topk(
    const device XT* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device coherent(device) float* logits [[buffer(2)]],
    device atomic_uint* arrive [[buffer(3)]],
    device uint32_t* indices [[buffer(4)]],
    device float* scores [[buffer(5)]],
    const constant int& T [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& E_rt [[buffer(8)]],
    const constant int& R_rt [[buffer(9)]],
    const constant int& NORM_rt [[buffer(10)]],
    const constant int& SHARED_rt [[buffer(11)]],
    const device float* pes [[buffer(12)]],
    const constant int& HAS_PES_rt [[buffer(13)]],
    const device float* bias [[buffer(14)]],
    const constant int& HAS_BIAS_rt [[buffer(15)]],
    const constant int& SCORING_rt [[buffer(16)]],
    const constant float& SCALE [[buffer(17)]],
    const constant int& list_cap [[buffer(18)]],
    threadgroup uint* scratch [[threadgroup(0)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  const int E = KQ_SHAPE(0, E_rt);
  const int R = KQ_SHAPE(1, R_rt);
  const int NORM = KQ_SHAPE(2, NORM_rt);
  const int SHARED = KQ_SHAPE(3, SHARED_rt);
  const int HAS_PES = KQ_SHAPE(4, HAS_PES_rt);
  const int HAS_BIAS = KQ_SHAPE(5, HAS_BIAS_rt);
  const int SCORING = KQ_SHAPE(6, SCORING_rt);
  const int N = E + SHARED;
  const int n_tgs = (N + 7) / 8;

  threadgroup float2* parts = reinterpret_cast<threadgroup float2*>(scratch);
  const short qid = short(simd_lid / 4);
  const short fm = (qid & 4) + short((simd_lid / 2) % 4);
  const short fn = (qid & 2) * 2 + short(simd_lid % 2) * 2;
  const int runs = K / 8;
  const int steps = (K + 63) / 64;
  const int first = int(simd_gid) * steps / NSG;
  const int last_step = (int(simd_gid) + 1) * steps / NSG;
  const int col = int(tg) * 8 + fn;
  const device float* w0 = w + (int64_t)min(col, N - 1) * K;
  const device float* w1 = w + (int64_t)min(col + 1, N - 1) * K;

  simdgroup_float8x8 acc[F][2];
#pragma unroll
  for (int f = 0; f < F; ++f) {
    acc[f][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[f][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  KqRouterRun8<float> nb0;
  KqRouterRun8<float> nb1;
  {
    const int run = first * 8 + fm;
    nb0 = KqRouterRun8<float>::load(
        w0 + run * 8, first < last_step && run < runs);
    nb1 = KqRouterRun8<float>::load(
        w1 + run * 8, first < last_step && run < runs);
  }
  for (int step = first; step < last_step; ++step) {
    const KqRouterRun8<float> b0 = nb0;
    const KqRouterRun8<float> b1 = nb1;
    if (step + 1 < last_step) {
      const int run = (step + 1) * 8 + fm;
      nb0 = KqRouterRun8<float>::load(w0 + run * 8, run < runs);
      nb1 = KqRouterRun8<float>::load(w1 + run * 8, run < runs);
    }
    const int run = step * 8 + fn;
#pragma unroll
    for (int f = 0; f < F; ++f) {
      if (f * 8 >= T) {
        continue;
      }
      const int row = f * 8 + fm;
      const device XT* xr = x + (int64_t)min(row, T - 1) * K + run * 8;
      const KqRouterRun8<XT> a0 =
          KqRouterRun8<XT>::load(xr, row < T && run < runs);
      const KqRouterRun8<XT> a1 =
          KqRouterRun8<XT>::load(xr + 8, row < T && run + 1 < runs);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        simdgroup_float8x8 a;
        simdgroup_float8x8 b;
        a.thread_elements()[0] = a0[j];
        a.thread_elements()[1] = a1[j];
        b.thread_elements()[0] = b0[j];
        b.thread_elements()[1] = b1[j];
        simdgroup_multiply_accumulate(acc[f][j % 2], a, b, acc[f][j % 2]);
      }
    }
  }
#pragma unroll
  for (int f = 0; f < F; ++f) {
    const float2 e0 =
        float2(acc[f][0].thread_elements()[0], acc[f][0].thread_elements()[1]);
    const float2 e1 =
        float2(acc[f][1].thread_elements()[0], acc[f][1].thread_elements()[1]);
    parts[(simd_gid * F + f) * 32 + simd_lid] = e0 + e1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const int f = int(simd_gid);
    const int row = f * 8 + fm;
    if (f < F && row < T) {
      float2 total = float2(0.0f);
      for (int s = 0; s < NSG; ++s) {
        total += parts[(s * F + f) * 32 + simd_lid];
      }
      device coherent(device) float* orow = logits + (int64_t)row * N;
      if (col < N) {
        orow[col] = total.x;
      }
      if (col + 1 < N) {
        orow[col + 1] = total.y;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  threadgroup uint last_flag[1];
  if (lid == 0u) {
    atomic_thread_fence(
        mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(arrive, 1u, memory_order_relaxed);
    const uint last = (prev == uint(n_tgs - 1)) ? 1u : 0u;
    if (last != 0u) {
      atomic_thread_fence(
          mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      // Every column tile has landed. Reset counter for direct Metal replay.
      atomic_store_explicit(arrive, 0u, memory_order_relaxed);
    }
    last_flag[0] = last;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (last_flag[0] == 0u) {
    return;
  }

  threadgroup float red_m[NSG];
  threadgroup float red_s[NSG];
  threadgroup float sg_t[NSG];
  threadgroup atomic_uint n_mem[2];
  threadgroup atomic_uint eqm[KQ_ROUTER_MAX_E / 32];
  threadgroup float win_v[KQ_ROUTER_MAX_R];
  threadgroup uint win_i[KQ_ROUTER_MAX_R];
  threadgroup float4* mem_v4 = reinterpret_cast<threadgroup float4*>(scratch);
  threadgroup uint4* mem_i4 =
      reinterpret_cast<threadgroup uint4*>(scratch + list_cap);
  threadgroup float* mem_p =
      reinterpret_cast<threadgroup float*>(scratch + 2 * list_cap);

  for (int t = 0; t < T; ++t) {
    if (t > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    kq_moe_router_topk_row<float, 1>(
        logits + (int64_t)t * N,
        indices,
        scores,
        E,
        R,
        NORM,
        SHARED,
        pes,
        HAS_PES,
        bias,
        HAS_BIAS,
        SCORING,
        SCALE,
        uint(t),
        lid,
        simd_gid,
        simd_lid,
        red_m,
        red_s,
        sg_t,
        mem_v4,
        mem_i4,
        mem_p,
        n_mem,
        eqm,
        win_v,
        win_i);
  }
}

// Function constant 475: half-float weight dtype for the lane router kernels
// (true = bfloat16, false = float16).
constant bool kq_router_w_bf16_fc [[function_constant(475)]];
constant bool kq_router_w_bf16 =
    is_function_constant_defined(kq_router_w_bf16_fc) && kq_router_w_bf16_fc;

METAL_FUNC float4 kq_router_ld4_half(const device uint16_t* p) {
  if (kq_router_w_bf16) {
    const vec<bfloat16_t, 4> v =
        *reinterpret_cast<const device vec<bfloat16_t, 4>*>(p);
    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
  }
  const vec<half, 4> v = *reinterpret_cast<const device vec<half, 4>*>(p);
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}

// Single-dispatch fused half-weight lane router for T == 1 and K % 128 == 0.
// Each simdgroup computes one expert logit in float32 (lane l over columns
// l * 4 + 128 * i, shuffle-down reduction). The last arriving threadgroup
// resets arrive[0] to zero (direct Metal replay) and runs top-k in dynamic
// threadgroup memory.
template <typename XT>
[[kernel]] void kq_moe_router_lane_matmul_topk(
    const device XT* x [[buffer(0)]],
    const device uint16_t* w [[buffer(1)]],
    device float* logits [[buffer(2)]],
    device atomic_uint* arrive [[buffer(3)]],
    device uint32_t* indices [[buffer(4)]],
    device float* scores [[buffer(5)]],
    const constant int& K_rt [[buffer(6)]],
    const constant int& E_rt [[buffer(7)]],
    const constant int& R_rt [[buffer(8)]],
    const constant int& NORM_rt [[buffer(9)]],
    const constant int& SHARED_rt [[buffer(10)]],
    const device float* pes [[buffer(11)]],
    const constant int& HAS_PES_rt [[buffer(12)]],
    const device float* bias [[buffer(13)]],
    const constant int& HAS_BIAS_rt [[buffer(14)]],
    const constant int& SCORING_rt [[buffer(15)]],
    const constant float& SCALE [[buffer(16)]],
    const constant int& list_cap [[buffer(17)]],
    threadgroup uint* scratch [[threadgroup(0)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int NT = 256;
  constexpr int NSG = 8;
  const int E = KQ_SHAPE(0, E_rt);
  const int R = KQ_SHAPE(1, R_rt);
  const int NORM = KQ_SHAPE(2, NORM_rt);
  const int SHARED = KQ_SHAPE(3, SHARED_rt);
  const int HAS_PES = KQ_SHAPE(4, HAS_PES_rt);
  const int HAS_BIAS = KQ_SHAPE(5, HAS_BIAS_rt);
  const int SCORING = KQ_SHAPE(6, SCORING_rt);
  const int K = KQ_SHAPE(7, K_rt);
  const int N = E + SHARED;
  const int n_tgs = (N + 7) / 8;

  const int sg = int(tg) * NSG + int(simd_gid);
  if (sg < N) {
    const device uint16_t* wr = w + (int64_t)sg * K;
    float r = 0.0f;
    for (int i = 0; i < K / 128; ++i) {
      const int bn = int(simd_lid) * 4 + i * 128;
      const float4 wv = kq_router_ld4_half(wr + bn);
      const float4 xv = kq_ld4(x + bn);
      r += wv.x * xv.x;
      r += wv.y * xv.y;
      r += wv.z * xv.z;
      r += wv.w * xv.w;
    }
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      r += simd_shuffle_down(r, sn);
    }
    if (simd_lid == 0) {
      atomic_store_explicit(
          (device atomic_float*)logits + sg, r, memory_order_relaxed);
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  threadgroup uint last_flag[1];
  if (lid == 0u) {
    atomic_thread_fence(
        mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(arrive, 1u, memory_order_relaxed);
    const uint last = (prev == uint(n_tgs - 1)) ? 1u : 0u;
    if (last != 0u) {
      atomic_store_explicit(arrive, 0u, memory_order_relaxed);
    }
    last_flag[0] = last;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (last_flag[0] == 0u) {
    return;
  }
  atomic_thread_fence(
      mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

  threadgroup float red_m[NSG];
  threadgroup float red_s[NSG];
  threadgroup float sg_t[NSG];
  threadgroup atomic_uint n_mem[2];
  threadgroup atomic_uint eqm[KQ_ROUTER_MAX_E / 32];
  threadgroup float win_v[KQ_ROUTER_MAX_R];
  threadgroup uint win_i[KQ_ROUTER_MAX_R];
  threadgroup float4* mem_v4 = reinterpret_cast<threadgroup float4*>(scratch);
  threadgroup uint4* mem_i4 =
      reinterpret_cast<threadgroup uint4*>(scratch + list_cap);
  threadgroup float* mem_p =
      reinterpret_cast<threadgroup float*>(scratch + 2 * list_cap);
  threadgroup float* lrow =
      reinterpret_cast<threadgroup float*>(scratch + 3 * list_cap);
  for (int e = int(lid); e < N; e += NT) {
    lrow[e] = atomic_load_explicit(
        (device atomic_float*)logits + e, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  kq_moe_router_topk_row<float, 2>(
      lrow,
      indices,
      scores,
      E,
      R,
      NORM,
      SHARED,
      pes,
      HAS_PES,
      bias,
      HAS_BIAS,
      SCORING,
      SCALE,
      0u,
      lid,
      simd_gid,
      simd_lid,
      red_m,
      red_s,
      sg_t,
      mem_v4,
      mem_i4,
      mem_p,
      n_mem,
      eqm,
      win_v,
      win_i);
}

// Multi-row half-weight lane logits for T > 1 (fed into kq_moe_router_topk):
// each simdgroup computes one (row, expert) logit in the exact same reduction
// order as kq_moe_router_lane_matmul_topk.
template <typename XT>
[[kernel]] void kq_moe_router_lane_logits(
    const device XT* x [[buffer(0)]],
    const device uint16_t* w [[buffer(1)]],
    device float* logits [[buffer(2)]],
    const constant int& T [[buffer(3)]],
    const constant int& N_rt [[buffer(4)]],
    const constant int& K_rt [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int N = KQ_SHAPE(0, N_rt);
  const int K = KQ_SHAPE(1, K_rt);
  const int sg = int(tg) * 8 + int(simd_gid);
  if (sg >= N * T) {
    return;
  }
  const device uint16_t* wr = w + (int64_t)(sg % N) * K;
  const device XT* xr = x + (int64_t)(sg / N) * K;
  float r = 0.0f;
  for (int i = 0; i < K / 128; ++i) {
    const int bn = int(simd_lid) * 4 + i * 128;
    const float4 wv = kq_router_ld4_half(wr + bn);
    const float4 xv = kq_ld4(xr + bn);
    r += wv.x * xv.x;
    r += wv.y * xv.y;
    r += wv.z * xv.z;
    r += wv.w * xv.w;
  }
  for (ushort sn = 16; sn >= 1; sn >>= 1) {
    r += simd_shuffle_down(r, sn);
  }
  if (simd_lid == 0) {
    logits[sg] = r;
  }
}

// ---------------------------------------------------------------------------
// Half-dot Ext gathers (KQ_MOE_HALF=1, grid codecs only; see KqTgLutsH).
// Same thread mapping and launch shape as the Ext kernels above. Three
// changes per chunk: the grid entry comes back as half4 pairs (no u64 byte
// unpack), the activation row is read from a half copy staged once per
// threadgroup in dynamic threadgroup memory (buffer threadgroup(0), K halves,
// host-sized), and the four 4-wide dots widen both halves to float, so
// each product and the chunk sum run in float before the chunk scale: a
// grid code (up to 62) times any half activation stays in range, and only
// an activation past 65504 turns to inf in the staged row. Expert rows
// only: the shared-expert slot in the shexp / mix kernels keeps the float
// path over the device activation row, so the shexp numerics are
// unchanged. Outputs differ from the float kernels at the half rounding
// level of the staged activations.
// ---------------------------------------------------------------------------

#define KQ_EXT_STAGE_LUTS_H(CodecT, name)                               \
  threadgroup uint4 name##_v[(KqTgLutsH<CodecT>::bytes + 15) / 16 + 1]; \
  threadgroup uint8_t* name =                                           \
      reinterpret_cast<threadgroup uint8_t*>(name##_v);                 \
  if (KqTgLutsH<CodecT>::bytes > 0) {                                   \
    KqTgLutsH<CodecT>::stage(                                           \
        name, ushort(simd_gid * 32 + simd_lid), ushort(32 * tptg.y));   \
  }

// Stages one K-wide activation row as half4 (caller barriers).
template <typename T>
METAL_FUNC void kq_ext_stage_xh(
    threadgroup half4* xs,
    const device T* x,
    int K,
    ushort lin,
    ushort n_threads) {
  for (int i = lin; i < K / 4; i += n_threads) {
    xs[i] = half4(kq_ld4(x + 4 * i));
  }
}

template <typename Codec, int NX>
METAL_FUNC float kq_ext_row_partial_h(
    const device uint8_t* w,
    const threadgroup half4* xs,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  constexpr short chpb = Codec::superblock / 16;
  const int nb = K / Codec::superblock;
  const device uint8_t* w_row = w + row * (int64_t)nb * Codec::block_bytes;
  const int nx = kq_ext_nx_of<NX>();
  float acc = 0.0f;
  for (int ich = tx; 16 * ich < K; ich += nx) {
    const device uint8_t* block =
        w_row + (int64_t)(ich / chpb) * Codec::block_bytes;
    half4x4 lw;
    float sc;
    KqTgLutsH<Codec>::deq_chunk16h(block, short(ich % chpb), lw, luts, sc);
    const threadgroup half4* xp = xs + ich * 4;
    acc += sc *
        (dot(float4(lw[0]), float4(xp[0])) + dot(float4(lw[1]), float4(xp[1])) +
         dot(float4(lw[2]), float4(xp[2])) + dot(float4(lw[3]), float4(xp[3])));
  }
  return acc;
}

template <typename Codec, int NX>
METAL_FUNC float2 kq_ext_glu_row_partial_h(
    const device uint8_t* gw,
    const device uint8_t* uw,
    const threadgroup half4* xs,
    int64_t row,
    int K,
    short tx,
    const threadgroup uint8_t* luts) {
  constexpr short chpb = Codec::superblock / 16;
  const int nb = K / Codec::superblock;
  const int64_t row_off = row * (int64_t)nb * Codec::block_bytes;
  const device uint8_t* g_row = gw + row_off;
  const device uint8_t* u_row = uw + row_off;
  const int nx = kq_ext_nx_of<NX>();
  float2 acc = float2(0.0f);
  for (int ich = tx; 16 * ich < K; ich += nx) {
    const int64_t boff = (int64_t)(ich / chpb) * Codec::block_bytes;
    const short cch = short(ich % chpb);
    const threadgroup half4* xp = xs + ich * 4;
    const float4 a0 = float4(xp[0]);
    const float4 a1 = float4(xp[1]);
    const float4 a2 = float4(xp[2]);
    const float4 a3 = float4(xp[3]);
    half4x4 lw;
    float sc;
    KqTgLutsH<Codec>::deq_chunk16h(g_row + boff, cch, lw, luts, sc);
    acc.x += sc *
        (dot(float4(lw[0]), a0) + dot(float4(lw[1]), a1) +
         dot(float4(lw[2]), a2) + dot(float4(lw[3]), a3));
    KqTgLutsH<Codec>::deq_chunk16h(u_row + boff, cch, lw, luts, sc);
    acc.y += sc *
        (dot(float4(lw[0]), a0) + dot(float4(lw[1]), a1) +
         dot(float4(lw[2]), a2) + dot(float4(lw[3]), a3));
  }
  return acc;
}

template <typename T, typename Codec, int ACT, int NX = KQ_EXT_NXPSG>
[[kernel]] void kq_ext_moe_glu_gather_h(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device T* x [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant float& limit [[buffer(7)]],
    KQ_GLU_ALPHA_ARG,
    threadgroup half4* xs [[threadgroup(0)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int R = tpg.y;
  const int expert = indices[tid.z * R + tid.y];
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  const ushort lin = ushort(simd_gid * 32 + simd_lid);
  const ushort nth = ushort(32 * tptg.y);

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * R + tid.y) * N;

  KQ_EXT_STAGE_LUTS_H(Codec, kq_luts)
  kq_ext_stage_xh<T>(xs, x, K, lin, nth);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float2 gu = kq_ext_glu_row_partial_h<Codec, NX>(
      gw, uw, xs, (int64_t)expert * N + out_row, K, tx, kq_luts);
  const float g = kq_ext_reduce<NX>(gu.x);
  const float u = kq_ext_reduce<NX>(gu.y);
  if (tx == 0) {
    out[out_row] =
        static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
  }
}

template <typename T, typename Codec, int NX = KQ_EXT_NXPSG>
[[kernel]] void kq_ext_gather_qmv_h(
    const device uint8_t* w [[buffer(0)]],
    const device T* x [[buffer(1)]],
    const device uint32_t* indices [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& N [[buffer(5)]],
    threadgroup half4* xs [[threadgroup(0)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int R = tpg.y;
  const int64_t row_idx = (int64_t)tid.z * R + tid.y;
  const int expert = indices[row_idx];
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  const ushort lin = ushort(simd_gid * 32 + simd_lid);
  const ushort nth = ushort(32 * tptg.y);

  x += row_idx * K;
  out += row_idx * N;

  KQ_EXT_STAGE_LUTS_H(Codec, kq_luts)
  kq_ext_stage_xh<T>(xs, x, K, lin, nth);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = kq_ext_reduce<NX>(kq_ext_row_partial_h<Codec, NX>(
      w, xs, (int64_t)expert * N + out_row, K, tx, kq_luts));
  if (tx == 0) {
    out[out_row] = static_cast<T>(r);
  }
}

template <
    typename T,
    typename Codec,
    typename SCodec,
    int ACT,
    int NX = KQ_EXT_NXPSG>
[[kernel]] void kq_ext_moe_glu_gather_shexp_h(
    const device uint8_t* gw [[buffer(0)]],
    const device uint8_t* uw [[buffer(1)]],
    const device uint8_t* sgw [[buffer(2)]],
    const device uint8_t* suw [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant float& limit [[buffer(9)]],
    KQ_GLU_ALPHA_ARG,
    const constant int& NS [[buffer(10)]],
    threadgroup half4* xs [[threadgroup(0)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int n_route = kq_shexp_pre ? int(tpg.y) : int(tpg.y) - NS;
  const int slots = n_route + NS;
  const bool shared_slot = !kq_shexp_pre && int(tid.y) >= n_route;
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  const ushort lin = ushort(simd_gid * 32 + simd_lid);
  const ushort nth = ushort(32 * tptg.y);

  x += (int64_t)tid.z * K;
  out += ((int64_t)tid.z * slots + tid.y) * N;

  KQ_EXT_STAGE_LUTS_H(Codec, kq_luts)
  KQ_EXT_STAGE_LUTS(SCodec, kq_sluts)
  float2 gu;
  if (shared_slot) {
    // Shared expert: float path, device activations (numerics unchanged).
    gu = kq_ext_glu_row_partial<T, SCodec, NX>(
        sgw,
        suw,
        x,
        (int64_t)(int(tid.y) - n_route) * N + out_row,
        K,
        tx,
        kq_sluts);
  } else {
    kq_ext_stage_xh<T>(xs, x, K, lin, nth);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int expert = int(indices[tid.z * n_route + tid.y]);
    gu = kq_ext_glu_row_partial_h<Codec, NX>(
        gw, uw, xs, (int64_t)expert * N + out_row, K, tx, kq_luts);
  }
  const float g = kq_ext_reduce<NX>(gu.x);
  const float u = kq_ext_reduce<NX>(gu.y);
  if (tx == 0) {
    out[out_row] =
        static_cast<T>(kq_glu_epilogue<ACT>(g, u, limit, KQ_GLU_ALPHA));
  }
}

// Score-mixed down gather with the shared-expert slot folded in: the routed
// slots restage their h row as half per slot (two barriers each) and dot
// each chunk in float; the shared slot stays on the float path.
template <typename T, typename Codec, typename SCodec, int NX = KQ_EXT_NXPSG>
[[kernel]] void kq_ext_gather_qmv_mix_h(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* sw [[buffer(1)]],
    const device T* h [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant int& K [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& S [[buffer(8)]],
    const constant int& SC [[buffer(9)]],
    const constant int& NS [[buffer(10)]],
    KQ_SHEXP_PRE_ARG,
    threadgroup half4* xs [[threadgroup(0)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int nx = kq_ext_nx_of<NX>();
  const int RPS = 32 / nx;
  const short tx = short(simd_lid % nx);
  const short ty = short(simd_lid / nx);
  const int out_row = tid.x * int(tptg.y) * RPS + int(simd_gid) * RPS + ty;
  const ushort lin = ushort(simd_gid * 32 + simd_lid);
  const ushort nth = ushort(32 * tptg.y);

  KQ_EXT_STAGE_LUTS_H(Codec, kq_luts)
  KQ_EXT_STAGE_LUTS(SCodec, kq_sluts)
  const int n_route = S - NS;
  float result = 0.0f;
  for (int slot = 0; slot < n_route; slot++) {
    const int expert = int(indices[tid.z * n_route + slot]);
    const device T* hs = h + ((int64_t)tid.z * S + slot) * K;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kq_ext_stage_xh<T>(xs, hs, K, lin, nth);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    result += scores[tid.z * SC + slot] *
        kq_ext_row_partial_h<Codec, NX>(
                  w, xs, (int64_t)expert * N + out_row, K, tx, kq_luts);
  }
  for (int slot = n_route; !kq_shexp_pre && slot < S; slot++) {
    const device T* hs = h + ((int64_t)tid.z * S + slot) * K;
    result +=
        (SC == S ? scores[tid.z * SC + slot] : 1.0f) *
        kq_ext_row_partial<T, SCodec, NX>(
            sw, hs, (int64_t)out_row * NS + (slot - n_route), K, tx, kq_sluts);
  }
  result = kq_ext_reduce<NX>(result);
  if (tx == 0) {
    if (kq_shexp_pre) {
      result += (SC == S ? scores[tid.z * SC + n_route] : 1.0f) *
          float(shexp_pre[(int64_t)tid.z * N + out_row]);
    }
    out[(int64_t)tid.z * N + out_row] = static_cast<T>(result);
  }
}

// clang-format off
// Instantiation macros of the generic Ext-trait kernels, shared by
// kq_moe_glu_kq.metal (the other codecs) and kq_moe_glu_kq_os.metal (nvfp4,
// KQ_MOE_OS 1).
// Codec matrix (generic Ext-trait kernels; q6_k/q8_0 uniform stay on the
// tuned kernels above). Names match the tuned scheme so dispatch is uniform.
// Every op is emitted at NX = 8 (plain name, tuned-equivalent grid), 16
// ("_nx16"), and 32 ("_nx32"); the wide K-lane variants trade rows per
// threadgroup for threadgroup count so decode-scale launches fill the GPU.
#define instantiate_kq_ext_uniform_nx(codec, traits, type, nx, sfx)           \
  instantiate_kernel(                                                         \
      "kq_" #codec "_moe_glu_gather_act" sfx "_" #type,                      \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather), type, traits, KQ_GLU_ACT_FC, nx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_gather_qmv" sfx "_" #type,                               \
      KQ_MOE_KERNEL(kq_ext_gather_qmv), type, traits, nx)                     \
  instantiate_kernel(                                                         \
      "kq_" #codec "_moe_glu_gather_shexp_act" sfx "_" #type,                \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp), type, traits, traits, KQ_GLU_ACT_FC, nx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_gather_qmv_mix" sfx "_" #type,                           \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix), type, traits, traits, nx)         \
  instantiate_kernel(                                                         \
      "kq_" #codec "_moe_glu_gather_dd_act" sfx "_" #type,                   \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather_dd), type, traits, KQ_GLU_ACT_FC, nx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_moe_glu_gather_shexp_dd_act" sfx "_" #type,             \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp_dd), type, traits, traits, KQ_GLU_ACT_FC, nx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_gather_qmv_mix_dd" sfx "_" #type,                        \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_pair), type, traits, traits, true, nx)

// Slot-parallel shared-expert mix, NX = 8 only as for mix_ns.
#define instantiate_kq_ext_mix_sp(stem, traits, straits, type)                \
  instantiate_kernel(                                                         \
      "kq_" stem "_gather_qmv_mix_sp_" #type,                                 \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_sp), type, traits, straits, 8)

#define instantiate_kq_ext_uniform(codec, traits, type)                       \
  instantiate_kq_ext_uniform_nx(codec, traits, type, KQ_EXT_NX_FC, "")        \
  instantiate_kq_ext_mix_sp(#codec, traits, traits, type)                     \
  instantiate_kq_ext_grp(#codec "_sx_" #codec, traits, traits, type)

// Mixed-codec shared expert: shexp tensors in scodec over codec expert
// stacks (UD-style upcast shexp). Dispatch key "kq_<codec>_sx_<scodec>_...".
#define instantiate_kq_ext_sx_nx(codec, traits, scodec, straits, type, nx, sfx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_sx_" #scodec "_moe_glu_gather_shexp_act" sfx "_" #type, \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp), type, traits, straits, KQ_GLU_ACT_FC, nx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_sx_" #scodec "_gather_qmv_mix" sfx "_" #type,            \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix), type, traits, straits, nx)        \
  instantiate_kernel(                                                         \
      "kq_" #codec "_sx_" #scodec "_moe_glu_gather_shexp_dd_act" sfx "_" #type, \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather_shexp_dd), type, traits, straits, KQ_GLU_ACT_FC, nx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_sx_" #scodec "_gather_qmv_mix_dd" sfx "_" #type,         \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_pair), type, traits, straits, true, nx)

#define instantiate_kq_ext_sx(codec, traits, scodec, straits, type)           \
  instantiate_kq_ext_sx_nx(codec, traits, scodec, straits, type, KQ_EXT_NX_FC, "") \
  instantiate_kq_ext_mix_sp(#codec "_sx_" #scodec, traits, straits, type)     \
  instantiate_kq_ext_grp(#codec "_sx_" #scodec, traits, straits, type)

// No-shared-expert mix (gemma-style weighted sum; always the generic kernel,
// q6_k/q8_0 included).
#define instantiate_kq_ext_mix_ns_nx(codec, traits, nx, sfx)                  \
  instantiate_kernel(                                                         \
      "kq_" #codec "_gather_qmv_mix_ns" sfx "_kq_x16",                        \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_ns), kq_x16, traits, nx)            \
  instantiate_kernel(                                                         \
      "kq_" #codec "_gather_qmv_mix_ns_dd" sfx "_kq_x16",                     \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_pair), kq_x16, traits, traits, false, nx)

// The slot-parallel variant is NX = 8 only (wide K-lanes measured
// flat-to-negative; sp multiplies threads without shortening K-chains).
#define instantiate_kq_ext_mix_ns(codec, traits)                              \
  instantiate_kq_ext_mix_ns_nx(codec, traits, KQ_EXT_NX_FC, "")               \
  instantiate_kernel(                                                         \
      "kq_" #codec "_gather_qmv_mix_ns_sp_kq_x16",                            \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_mix_ns_sp), kq_x16, traits, 8)

// Biased experts (gpt-oss): per-(expert, out_dim) f32 biases fused into the
// GLU epilogue / qmv store. Only the clamped-SwiGLU epilogue is emitted --
// biased expert checkpoints all use it.
#define instantiate_kq_ext_bias_nx(codec, traits, type, nx, sfx)              \
  instantiate_kernel(                                                         \
      "kq_" #codec "_moe_glu_gather_bias_swiglu_clamp" sfx "_" #type,         \
      KQ_MOE_KERNEL(kq_ext_moe_glu_gather_bias), type, traits, KQ_GLU_ACT_SWIGLU_CLAMP, nx) \
  instantiate_kernel(                                                         \
      "kq_" #codec "_gather_qmv_bias" sfx "_" #type,                          \
      KQ_MOE_KERNEL(kq_ext_gather_qmv_bias), type, traits, nx)

#define instantiate_kq_ext_bias(codec, traits, type)                          \
  instantiate_kq_ext_bias_nx(codec, traits, type, KQ_EXT_NX_FC, "")

// q5_k shexp over any expert codec (UD-style upcast where the shexp lands
// one tier below q6_k): nx 8 and 16 only, the auto pick caps at 16.
#define instantiate_kq_ext_sx_q5k(codec, traits, type)                        \
  instantiate_kq_ext_sx_nx(codec, traits, q5_k, KqQ5_KExt, type, KQ_EXT_NX_FC, "") \
  instantiate_kq_ext_mix_sp(#codec "_sx_q5_k", traits, KqQ5_KExt, type)       \
  instantiate_kq_ext_grp(#codec "_sx_q5_k", traits, KqQ5_KExt, type)

// Half-float (bf16 / f16 via kq_sw_bf16) shared expert over any expert codec:
// nx 8 and 16 only, matching q5_k.
#define instantiate_kq_ext_sx_f16x(codec, traits, type)                       \
  instantiate_kq_ext_sx_nx(codec, traits, f16x, KqF16xExt, type, KQ_EXT_NX_FC, "") \
  instantiate_kq_ext_mix_sp(#codec "_sx_f16x", traits, KqF16xExt, type)       \
  instantiate_kq_ext_grp(#codec "_sx_f16x", traits, KqF16xExt, type)

#define instantiate_kq_ext_all(codec, traits)                                 \
  instantiate_kq_ext_uniform(codec, traits, kq_x16)                       \
  instantiate_kq_ext_mix_ns(codec, traits)                                    \
  instantiate_kq_ext_sx(codec, traits, q6_k, KqQ6_KExt, kq_x16)           \
  instantiate_kq_ext_sx(codec, traits, q8_0, KqQ8_0Ext, kq_x16)           \
  instantiate_kq_ext_sx_q5k(codec, traits, kq_x16)                        \
  instantiate_kq_ext_sx_f16x(codec, traits, kq_x16)
// clang-format on
