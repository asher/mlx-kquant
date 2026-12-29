// Tensor-op (NAX) MQA sparse/dense segmented attention for G = 16, D = 256.
// Cooperative 256-thread (8 SG) uint4 staging into sm_kv[32 * 256] (16 KB)
// feeding Metal 4 matmul2d(16, 32, 256) and matmul2d(16, 256, 32). Every
// gathered K/V row is read once per threadgroup with 16-byte coalesced loads
// and zero cross-SG partial reduction buffers.
//
// Structure adapted from TensorFold (Apache-2.0): see mlx_kquant/licenses/.

#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>

#include "mlx/backend/metal/kernels/kq_sdpa_pool_meta.h"
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

struct KqQsaMqaArgs {
  int B_chunk;
  int b0;
  int H;
  int Hkv;
  int G;
  int L;
  int D;
  float scale;
  int causal;
  int n_pages;
  int page_rows;
  int tail_page;
  int pages_u32;
  int bl[4];
  int len[4];
  int kb_cap[4];
  int kt_cap[4];
  int max_kv_len;
};

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void kq_qsa_sparse_mqa_nax(
    const device T* q [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant KqQsaMqaArgs& a [[buffer(2)]],
    const device T* kb0 [[buffer(3)]],
    const device T* kb1 [[buffer(4)]],
    const device T* kb2 [[buffer(5)]],
    const device T* kb3 [[buffer(6)]],
    const device T* kt0 [[buffer(7)]],
    const device T* kt1 [[buffer(8)]],
    const device T* kt2 [[buffer(9)]],
    const device T* kt3 [[buffer(10)]],
    const device T* vb0 [[buffer(11)]],
    const device T* vb1 [[buffer(12)]],
    const device T* vb2 [[buffer(13)]],
    const device T* vb3 [[buffer(14)]],
    const device T* vt0 [[buffer(15)]],
    const device T* vt1 [[buffer(16)]],
    const device T* vt2 [[buffer(17)]],
    const device T* vt3 [[buffer(18)]],
    const device int32_t* pages [[buffer(19)]],
    const device int32_t* table [[buffer(20), function_constant(pool_mode)]],
    const device int32_t* params [[buffer(21), function_constant(pool_mode)]],
    const constant KQPoolSDPAMeta& pm
    [[buffer(22), function_constant(pool_mode)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr uint G = 16u;
  constexpr uint D = 256u;
  constexpr uint BK = 32u;

  const int h0 = int(tg.x) * int(G);
  const int kvh = h0 / a.G;
  const int bi = int(tg.y);
  const int l = int(tg.z);
  const int b = a.b0 + bi;
  const uint sg = simd_gid;
  const uint lane = simd_lid;
  const uint tid = sg * 32u + lane;

  int32_t trow = 0;
  int32_t max_pages = 0;
  bool row_len_oob = false;
  int bl = 0;
  int len = 0;
  if (pool_mode) {
    trow = params[pm.row_slot + b];
    const int raw_len = params[pm.len_slot + b];
    const int64_t cap = int64_t(pm.table_cols) * int64_t(pm.pool_page_rows);
    if (trow < 0 || trow >= pm.table_rows || raw_len < 0 ||
        int64_t(raw_len) > cap || raw_len > a.max_kv_len) {
      row_len_oob = true;
      len = 0;
    } else {
      len = raw_len;
    }
    max_pages = len > 0 ? ((len - 1) / pm.pool_page_rows + 1) : 0;
  } else {
    bl = a.bl[bi];
    len = a.len[bi];
  }
  const int key_end = row_len_oob ? 0 : (a.causal ? (len - a.L + l + 1) : len);

  const device T* kb = nullptr;
  const device T* kt = nullptr;
  const device T* vb = nullptr;
  const device T* vt = nullptr;
  if (!pool_mode) {
    const device T* kbs[4] = {kb0, kb1, kb2, kb3};
    const device T* kts[4] = {kt0, kt1, kt2, kt3};
    const device T* vbs[4] = {vb0, vb1, vb2, vb3};
    const device T* vts[4] = {vt0, vt1, vt2, vt3};
    kb = kbs[bi] + int64_t(kvh) * a.kb_cap[bi] * D;
    kt = kts[bi] + int64_t(kvh) * a.kt_cap[bi] * D;
    vb = vbs[bi] + int64_t(kvh) * a.kb_cap[bi] * D;
    vt = vts[bi] + int64_t(kvh) * a.kt_cap[bi] * D;
  }

  const int n_pages = a.n_pages;
  const int pr = a.page_rows;
  const bool has_tail =
      (a.tail_page != 0) && (key_end > 0) && (key_end % pr != 0);
  const int tail_pg = key_end / pr;
  const int total_pages = n_pages + (has_tail ? 1 : 0);
  const int eff_pr = (key_end > 0) ? metal::min(pr, key_end) : 0;
  const int64_t total_slots = (key_end > 0 && !row_len_oob)
      ? int64_t(total_pages) * int64_t(eff_pr)
      : 0;

  // Stage Q [16 heads, 256] (8 KB) into sm_q so matmul2d reads contiguous rows.
  // Total TGSM: 16 KB (sm_kv) + 8 KB (sm_q) + 2 KB (sm_s) + 1 KB (sm_p) + 64 B.
  alignas(16) threadgroup T sm_kv[BK * D];
  alignas(16) threadgroup T sm_q[G * D];
  threadgroup float sm_s[G * BK];
  threadgroup T sm_p[G * BK];
  threadgroup float sm_a[G];
  threadgroup int64_t sm_row[BK];

  const size_t q_ld = size_t(a.L) * D;
  const size_t q_base = ((size_t(b) * a.H + h0) * a.L + l) * D;
  const uint d0_ld = lane << 3; // 8 elems = 16 bytes
  if (total_slots <= 0) {
    if (pool_mode && row_len_oob) {
      for (uint h = sg; h < G; h += 8u) {
        device T* op = out + q_base + size_t(h) * q_ld + d0_ld;
        for (uint j = 0u; j < 8u; ++j) {
          op[j] = T(NAN);
        }
      }
    } else {
      for (uint h = sg; h < G; h += 8u) {
        device T* op = out + q_base + size_t(h) * q_ld + d0_ld;
        *reinterpret_cast<device uint4*>(op) = uint4(0u);
      }
    }
    return;
  }

#pragma clang loop unroll(full)
  for (uint iter = 0u; iter < 2u; ++iter) {
    const uint h = sg + iter * 8u;
    const device T* src = q + q_base + size_t(h) * q_ld + d0_ld;
    threadgroup T* dst = sm_q + h * D + d0_ld;
    *reinterpret_cast<threadgroup uint4*>(dst) =
        *reinterpret_cast<const device uint4*>(src);
  }

  const device int32_t* prow = pages + (size_t(b) * a.L + l) * n_pages;
  auto resolve_row = [&](int64_t slot) -> int64_t {
    if (slot >= total_slots) {
      return -1;
    }
    const int64_t p_idx = (eff_pr == 1) ? slot : (slot / eff_pr);
    const int64_t r_in_p = (eff_pr == 1) ? 0 : (slot % eff_pr);
    int64_t pg;
    if (p_idx < int64_t(n_pages)) {
      if (a.pages_u32) {
        pg = int64_t(reinterpret_cast<const device uint32_t*>(prow)[p_idx]);
      } else {
        const int32_t pgi = prow[p_idx];
        if (pgi < 0) {
          return -1;
        }
        pg = int64_t(pgi);
      }
    } else {
      pg = int64_t(tail_pg);
    }
    const int64_t row = pg * int64_t(pr) + r_in_p;
    return (row >= 0 && row < key_end) ? row : -1;
  };

  auto load_kv = [&](int64_t blk, bool is_v) {
    const uint k_base = tid >> 5;
#pragma clang loop unroll(full)
    for (uint iter = 0u; iter < 4u; ++iter) {
      const uint ki = k_base + iter * 8u;
      int64_t r = is_v ? sm_row[ki] : resolve_row(blk + int64_t(ki));
      threadgroup T* dst = sm_kv + ki * D + d0_ld;
      if (pool_mode) {
        if (r >= 0) {
          const device T* kp = nullptr;
          const device T* vp = nullptr;
          if (kq_pool_row_ptrs_dyn<T>(
                  table,
                  pm,
                  trow,
                  r,
                  max_pages,
                  kvh,
                  int(D),
                  reinterpret_cast<const device uint8_t*>(kb0),
                  reinterpret_cast<const device uint8_t*>(kb1),
                  reinterpret_cast<const device uint8_t*>(kb2),
                  reinterpret_cast<const device uint8_t*>(kb3),
                  reinterpret_cast<const device uint8_t*>(kt0),
                  reinterpret_cast<const device uint8_t*>(kt1),
                  reinterpret_cast<const device uint8_t*>(kt2),
                  reinterpret_cast<const device uint8_t*>(kt3),
                  reinterpret_cast<const device uint8_t*>(vb0),
                  reinterpret_cast<const device uint8_t*>(vb1),
                  reinterpret_cast<const device uint8_t*>(vb2),
                  reinterpret_cast<const device uint8_t*>(vb3),
                  reinterpret_cast<const device uint8_t*>(vt0),
                  reinterpret_cast<const device uint8_t*>(vt1),
                  reinterpret_cast<const device uint8_t*>(vt2),
                  reinterpret_cast<const device uint8_t*>(vt3),
                  kp,
                  vp)) {
            const device T* src = (is_v ? vp : kp) + d0_ld;
            *reinterpret_cast<threadgroup uint4*>(dst) =
                *reinterpret_cast<const device uint4*>(src);
          } else {
            r = -2;
            *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
          }
        } else {
          *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
        }
        if (!is_v && lane == 0u) {
          sm_row[ki] = r;
        }
      } else {
        if (!is_v && lane == 0u) {
          sm_row[ki] = r;
        }
        if (r >= 0) {
          const device T* src = is_v
              ? (r < bl ? (vb + r * D + d0_ld) : (vt + (r - bl) * D + d0_ld))
              : (r < bl ? (kb + r * D + d0_ld) : (kt + (r - bl) * D + d0_ld));
          *reinterpret_cast<threadgroup uint4*>(dst) =
              *reinterpret_cast<const device uint4*>(src);
        } else {
          *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
        }
      }
    }
  };

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16,
      256,
      32,
      false,
      false,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

  tensor<threadgroup T, extents<int32_t, int32_t(D), int32_t(G)>, tensor_inline>
      tq(sm_q, extents<int32_t, int32_t(D), int32_t(G)>());
  tensor<
      threadgroup T,
      extents<int32_t, int32_t(D), int32_t(BK)>,
      tensor_inline>
      tkv(sm_kv, extents<int32_t, int32_t(D), int32_t(BK)>());
  tensor<
      threadgroup float,
      extents<int32_t, int32_t(BK), int32_t(G)>,
      tensor_inline>
      ts(sm_s, extents<int32_t, int32_t(BK), int32_t(G)>());
  tensor<
      threadgroup T,
      extents<int32_t, int32_t(BK), int32_t(G)>,
      tensor_inline>
      tp(sm_p, extents<int32_t, int32_t(BK), int32_t(G)>());
  auto qs = tq.slice(0, 0);
  auto kvs = tkv.slice(0, 0);
  auto ps = tp.slice(0, 0);

  auto o_acc = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>,
      metal::remove_addrspace_t<decltype(kvs)>,
      float>();
#pragma clang loop unroll(full)
  for (ushort i = 0; i < o_acc.get_capacity(); ++i) {
    o_acc[i] = 0.0f;
  }
  float rm[2] = {-1e30f, -1e30f};
  float rl[2] = {0.0f, 0.0f};
  const float scale2 = a.scale * M_LOG2E_F;
  bool bad_page = false;

  for (int64_t blk = 0; blk < total_slots; blk += int64_t(BK)) {
    load_kv(blk, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pool_mode && simd_any(sm_row[lane] == -2)) {
      bad_page = true;
      break;
    }

    op_qk.run(qs, kvs, ts);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool vk = (sm_row[lane] >= 0);
#pragma clang loop unroll(full)
    for (uint hi = 0u; hi < 2u; ++hi) {
      const uint h = sg * 2u + hi;
      const float raw_s = sm_s[h * BK + lane] * scale2;
      const float bmax = simd_max(vk ? raw_s : -1e30f);
      const float nm = (blk == 0) ? bmax : metal::max(rm[hi], bmax);
      const float al = (blk == 0) ? 0.0f : fast::exp2(rm[hi] - nm);
      const float pv = (vk && nm > -1e29f) ? fast::exp2(raw_s - nm) : 0.0f;
      rl[hi] = fma(rl[hi], al, simd_sum(pv));
      rm[hi] = nm;
      sm_p[h * BK + lane] = T(pv);
      if (lane == 0u) {
        sm_a[h] = al;
      }
    }
    load_kv(blk, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (blk > 0) {
#pragma clang loop unroll(full)
      for (ushort i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
          o_acc[i] *= sm_a[uint(o_acc.get_multidimensional_index(i)[1])];
        }
      }
    }
    op_pv.run(ps, kvs, o_acc);
    if (blk + int64_t(BK) < total_slots) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (pool_mode && bad_page) {
    for (uint h = sg; h < G; h += 8u) {
      device T* op = out + q_base + size_t(h) * q_ld + d0_ld;
      for (uint j = 0u; j < 8u; ++j) {
        op[j] = T(NAN);
      }
    }
    return;
  }

#pragma clang loop unroll(full)
  for (uint hi = 0u; hi < 2u; ++hi) {
    if (lane == 0u) {
      sm_a[sg * 2u + hi] = (rl[hi] > 0.0f) ? (1.0f / rl[hi]) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Store normalized output through sm_q (reuse 8 KB buffer for coalesced
  // uint4 writes along the strided [B, H, L, D] layout).
  auto obf = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>,
      metal::remove_addrspace_t<decltype(kvs)>,
      T>();
#pragma clang loop unroll(full)
  for (ushort i = 0; i < o_acc.get_capacity(); ++i) {
    obf[i] = o_acc.is_valid_element(i)
        ? T(o_acc[i] * sm_a[uint(o_acc.get_multidimensional_index(i)[1])])
        : T(0);
  }
  obf.store(tq);
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (uint iter = 0u; iter < 2u; ++iter) {
    const uint h = sg + iter * 8u;
    const threadgroup T* src = sm_q + h * D + d0_ld;
    device T* dst = out + q_base + size_t(h) * q_ld + d0_ld;
    *reinterpret_cast<device uint4*>(dst) =
        *reinterpret_cast<const threadgroup uint4*>(src);
  }
}
