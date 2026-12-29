#pragma once

// Batched dense segmented attention over independent per-row (kb, kt, vb, vt)
// caches. Supports causal and non-causal queries in one pass with up to 8
// simdgroups per (head, batch_row, query_pos) threadgroup.
// Head dim D must be a multiple of 32 and at most 256.

#include <metal_simdgroup>

#include "mlx/backend/metal/kernels/kq_sdpa_pool_meta.h"

constant bool kq_qsa_gqa_dense_fc [[function_constant(450)]];
constant bool kq_qsa_gqa_dense =
    is_function_constant_defined(kq_qsa_gqa_dense_fc) ? kq_qsa_gqa_dense_fc
                                                      : false;

struct KqQsaBatchArgs {
  int B_chunk;
  int b0;
  int H;
  int Hkv;
  int L;
  int D;
  float scale;
  int causal;
  int bl[4];
  int len[4];
  int kb_cap[4];
  int kt_cap[4];
  int max_kv_len;
};

template <typename QT, typename KVT>
[[kernel]] void kq_qsa_batch_dense(
    const device QT* q [[buffer(0)]],
    device QT* out [[buffer(1)]],
    const constant KqQsaBatchArgs& a [[buffer(2)]],
    const device KVT* kb0 [[buffer(3)]],
    const device KVT* kb1 [[buffer(4)]],
    const device KVT* kb2 [[buffer(5)]],
    const device KVT* kb3 [[buffer(6)]],
    const device KVT* kt0 [[buffer(7)]],
    const device KVT* kt1 [[buffer(8)]],
    const device KVT* kt2 [[buffer(9)]],
    const device KVT* kt3 [[buffer(10)]],
    const device KVT* vb0 [[buffer(11)]],
    const device KVT* vb1 [[buffer(12)]],
    const device KVT* vb2 [[buffer(13)]],
    const device KVT* vb3 [[buffer(14)]],
    const device KVT* vt0 [[buffer(15)]],
    const device KVT* vt1 [[buffer(16)]],
    const device KVT* vt2 [[buffer(17)]],
    const device KVT* vt3 [[buffer(18)]],
    const device int32_t* table [[buffer(19), function_constant(pool_mode)]],
    const device int32_t* params [[buffer(20), function_constant(pool_mode)]],
    const constant KQPoolSDPAMeta& pm
    [[buffer(21), function_constant(pool_mode)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr int MAX_NSG = 8;
  const int h = int(tg.x);
  const int bi = int(tg.y);
  const int l = int(tg.z);
  const int b = a.b0 + bi;
  const int D = a.D;
  const int qk = D / 32;
  const int kvh = h / (a.H / a.Hkv);

  int32_t trow = 0;
  int32_t max_pages = 0;
  bool bad_page = false;
  int len = 0;
  int bl = 0;
  if (pool_mode) {
    trow = params[pm.row_slot + b];
    const int raw_len = params[pm.len_slot + b];
    const int64_t cap = int64_t(pm.table_cols) * int64_t(pm.pool_page_rows);
    if (trow < 0 || trow >= pm.table_rows || raw_len < 0 ||
        int64_t(raw_len) > cap || raw_len > a.max_kv_len) {
      bad_page = true;
      len = 0;
    } else {
      len = raw_len;
    }
    max_pages = len > 0 ? ((len - 1) / pm.pool_page_rows + 1) : 0;
  } else {
    len = a.len[bi];
    bl = a.bl[bi];
  }
  const int key_end = bad_page ? 0 : (a.causal ? (len - a.L + l + 1) : len);

  const device KVT* kb = nullptr;
  const device KVT* kt = nullptr;
  const device KVT* vb = nullptr;
  const device KVT* vt = nullptr;
  if (!pool_mode) {
    const device KVT* kbs[4] = {kb0, kb1, kb2, kb3};
    const device KVT* kts[4] = {kt0, kt1, kt2, kt3};
    const device KVT* vbs[4] = {vb0, vb1, vb2, vb3};
    const device KVT* vts[4] = {vt0, vt1, vt2, vt3};
    const int64_t kb_off = int64_t(kvh) * a.kb_cap[bi] * D + int(simd_lid) * qk;
    const int64_t kt_off = int64_t(kvh) * a.kt_cap[bi] * D + int(simd_lid) * qk;
    kb = kbs[bi] + kb_off;
    kt = kts[bi] + kt_off;
    vb = vbs[bi] + kb_off;
    vt = vts[bi] + kt_off;
  }

  const int64_t q_off =
      ((int64_t(b) * a.H + h) * a.L + l) * D + int(simd_lid) * qk;
  const device QT* qp = q + q_off;

  float qs[8];
  float o[8];
  for (int j = 0; j < qk; j++) {
    qs[j] = a.scale * float(qp[j]);
    o[j] = 0.0f;
  }

  float max_s = -FLT_MAX;
  float sum_e = 0.0f;

  for (int row = int(simd_gid); row < key_end; row += int(nsg)) {
    const device KVT* kp;
    const device KVT* vp;
    if (pool_mode) {
      if (!kq_pool_row_ptrs_dyn<KVT>(
              table,
              pm,
              trow,
              int64_t(row),
              max_pages,
              kvh,
              D,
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
        bad_page = true;
        break;
      }
      kp += int(simd_lid) * qk;
      vp += int(simd_lid) * qk;
    } else if (row < bl) {
      kp = kb + int64_t(row) * D;
      vp = vb + int64_t(row) * D;
    } else {
      kp = kt + int64_t(row - bl) * D;
      vp = vt + int64_t(row - bl) * D;
    }
    float score = 0.0f;
    if (qk == 8) {
      const float4 k0 = float4(*(const device vec<KVT, 4>*)kp);
      const float4 k1 = float4(*(const device vec<KVT, 4>*)(kp + 4));
      score =
          metal::fma(
              qs[0],
              k0.x,
              metal::fma(qs[1], k0.y, metal::fma(qs[2], k0.z, qs[3] * k0.w))) +
          metal::fma(
              qs[4],
              k1.x,
              metal::fma(qs[5], k1.y, metal::fma(qs[6], k1.z, qs[7] * k1.w)));
    } else if (qk == 4) {
      const float4 k0 = float4(*(const device vec<KVT, 4>*)kp);
      score = metal::fma(
          qs[0],
          k0.x,
          metal::fma(qs[1], k0.y, metal::fma(qs[2], k0.z, qs[3] * k0.w)));
    } else {
      for (int j = 0; j < qk; j++) {
        score = metal::fma(qs[j], float(kp[j]), score);
      }
    }
    score = metal::simd_sum(score);
    const float new_max = metal::max(max_s, score);
    const float factor = metal::fast::exp(max_s - new_max);
    const float e = metal::fast::exp(score - new_max);
    max_s = new_max;
    sum_e = sum_e * factor + e;
    if (qk == 8) {
      const float4 v0 = float4(*(const device vec<KVT, 4>*)vp);
      const float4 v1 = float4(*(const device vec<KVT, 4>*)(vp + 4));
      o[0] = metal::fma(o[0], factor, e * v0.x);
      o[1] = metal::fma(o[1], factor, e * v0.y);
      o[2] = metal::fma(o[2], factor, e * v0.z);
      o[3] = metal::fma(o[3], factor, e * v0.w);
      o[4] = metal::fma(o[4], factor, e * v1.x);
      o[5] = metal::fma(o[5], factor, e * v1.y);
      o[6] = metal::fma(o[6], factor, e * v1.z);
      o[7] = metal::fma(o[7], factor, e * v1.w);
    } else if (qk == 4) {
      const float4 v0 = float4(*(const device vec<KVT, 4>*)vp);
      o[0] = metal::fma(o[0], factor, e * v0.x);
      o[1] = metal::fma(o[1], factor, e * v0.y);
      o[2] = metal::fma(o[2], factor, e * v0.z);
      o[3] = metal::fma(o[3], factor, e * v0.w);
    } else {
      for (int j = 0; j < qk; j++) {
        o[j] = metal::fma(o[j], factor, e * float(vp[j]));
      }
    }
  }

  threadgroup float tg_max[MAX_NSG];
  threadgroup float tg_sum[MAX_NSG];
  threadgroup float tg_o[MAX_NSG][256];
  if (simd_lid == 0) {
    tg_max[simd_gid] = (pool_mode && bad_page) ? NAN : max_s;
    tg_sum[simd_gid] = (pool_mode && bad_page) ? NAN : sum_e;
  }
  const int base_d = int(simd_lid) * qk;
  for (int j = 0; j < qk; j++) {
    tg_o[simd_gid][base_d + j] = o[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid != 0) {
    return;
  }
  device QT* op = out + q_off;
  if (pool_mode) {
    bool any_nan = false;
    for (int s = 0; s < int(nsg); s++) {
      if (metal::isnan(tg_sum[s]) || metal::isnan(tg_max[s])) {
        any_nan = true;
      }
    }
    if (any_nan) {
      for (int j = 0; j < qk; j++) {
        op[j] = QT(NAN);
      }
      return;
    }
  }
  float gmax = -FLT_MAX;
  for (int s = 0; s < int(nsg); s++) {
    if (tg_sum[s] > 0.0f) {
      gmax = metal::max(gmax, tg_max[s]);
    }
  }
  float gsum = 0.0f;
  float ws[MAX_NSG];
  for (int s = 0; s < int(nsg); s++) {
    if (tg_sum[s] > 0.0f) {
      ws[s] = metal::fast::exp(tg_max[s] - gmax);
      gsum += ws[s] * tg_sum[s];
    } else {
      ws[s] = 0.0f;
    }
  }
  const float inv = gsum > 0.0f ? (1.0f / gsum) : 0.0f;
  for (int j = 0; j < qk; j++) {
    float acc = 0.0f;
    for (int s = 0; s < int(nsg); s++) {
      acc = metal::fma(ws[s], tg_o[s][base_d + j], acc);
    }
    op[j] = QT(acc * inv);
  }
}

struct KqQsaBatchSparseArgs {
  int B_chunk;
  int b0;
  int H;
  int Hkv;
  int L;
  int D;
  float scale;
  int causal;
  int n_pages;
  int page_rows;
  int tail_page;
  int bl[4];
  int len[4];
  int kb_cap[4];
  int kt_cap[4];
  int max_kv_len;
};

// Batched sparse segmented attention over independent per-row (kb, kt, vb, vt)
// caches with per-(batch, query) selected page lists [B, L, n_pages] and an
// optional partial tail page.
template <typename QT, typename KVT>
[[kernel]] void kq_qsa_batch_sparse(
    const device QT* q [[buffer(0)]],
    device QT* out [[buffer(1)]],
    const constant KqQsaBatchSparseArgs& a [[buffer(2)]],
    const device KVT* kb0 [[buffer(3)]],
    const device KVT* kb1 [[buffer(4)]],
    const device KVT* kb2 [[buffer(5)]],
    const device KVT* kb3 [[buffer(6)]],
    const device KVT* kt0 [[buffer(7)]],
    const device KVT* kt1 [[buffer(8)]],
    const device KVT* kt2 [[buffer(9)]],
    const device KVT* kt3 [[buffer(10)]],
    const device KVT* vb0 [[buffer(11)]],
    const device KVT* vb1 [[buffer(12)]],
    const device KVT* vb2 [[buffer(13)]],
    const device KVT* vb3 [[buffer(14)]],
    const device KVT* vt0 [[buffer(15)]],
    const device KVT* vt1 [[buffer(16)]],
    const device KVT* vt2 [[buffer(17)]],
    const device KVT* vt3 [[buffer(18)]],
    const device int* pages [[buffer(19)]],
    const device int32_t* table [[buffer(20), function_constant(pool_mode)]],
    const device int32_t* params [[buffer(21), function_constant(pool_mode)]],
    const constant KQPoolSDPAMeta& pm
    [[buffer(22), function_constant(pool_mode)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr int MAX_NSG = 8;
  const int h = int(tg.x);
  const int bi = int(tg.y);
  const int l = int(tg.z);
  const int b = a.b0 + bi;
  const int D = a.D;
  const int qk = D / 32;
  const int kvh = h / (a.H / a.Hkv);

  int32_t trow = 0;
  int32_t max_pages = 0;
  bool bad_page = false;
  int len = 0;
  int bl = 0;
  if (pool_mode) {
    trow = params[pm.row_slot + b];
    const int raw_len = params[pm.len_slot + b];
    const int64_t cap = int64_t(pm.table_cols) * int64_t(pm.pool_page_rows);
    if (trow < 0 || trow >= pm.table_rows || raw_len < 0 ||
        int64_t(raw_len) > cap || raw_len > a.max_kv_len) {
      bad_page = true;
      len = 0;
    } else {
      len = raw_len;
    }
    max_pages = len > 0 ? ((len - 1) / pm.pool_page_rows + 1) : 0;
  } else {
    len = a.len[bi];
    bl = a.bl[bi];
  }
  const int key_end = bad_page ? 0 : (a.causal ? (len - a.L + l + 1) : len);

  const device KVT* kb = nullptr;
  const device KVT* kt = nullptr;
  const device KVT* vb = nullptr;
  const device KVT* vt = nullptr;
  if (!pool_mode) {
    const device KVT* kbs[4] = {kb0, kb1, kb2, kb3};
    const device KVT* kts[4] = {kt0, kt1, kt2, kt3};
    const device KVT* vbs[4] = {vb0, vb1, vb2, vb3};
    const device KVT* vts[4] = {vt0, vt1, vt2, vt3};
    const int64_t kb_off = int64_t(kvh) * a.kb_cap[bi] * D + int(simd_lid) * qk;
    const int64_t kt_off = int64_t(kvh) * a.kt_cap[bi] * D + int(simd_lid) * qk;
    kb = kbs[bi] + kb_off;
    kt = kts[bi] + kt_off;
    vb = vbs[bi] + kb_off;
    vt = vts[bi] + kt_off;
  }

  const int64_t q_off =
      ((int64_t(b) * a.H + h) * a.L + l) * D + int(simd_lid) * qk;
  const device QT* qp = q + q_off;

  float qs[8];
  float o[8];
  for (int j = 0; j < qk; j++) {
    qs[j] = a.scale * float(qp[j]);
    o[j] = 0.0f;
  }

  float max_s = -FLT_MAX;
  float sum_e = 0.0f;

  const int n_pages = a.n_pages;
  const int pr = a.page_rows;
  const bool has_tail =
      (a.tail_page != 0) && (key_end > 0) && (key_end % pr != 0);
  const int tail_pg = key_end / pr;
  const int total_pages = bad_page ? 0 : (n_pages + (has_tail ? 1 : 0));
  const device int* prow = pages + (int64_t(b) * a.L + l) * n_pages;

  for (int pi = int(simd_gid); pi < total_pages; pi += int(nsg)) {
    const int pg = pi < n_pages ? prow[pi] : tail_pg;
    if (pg < 0) {
      continue;
    }
    const int64_t row0 = int64_t(pg) * pr;
    for (int r = 0; r < pr; r++) {
      const int64_t row = row0 + r;
      if (row >= key_end) {
        break;
      }
      const device KVT* kp;
      const device KVT* vp;
      if (pool_mode) {
        if (!kq_pool_row_ptrs_dyn<KVT>(
                table,
                pm,
                trow,
                row,
                max_pages,
                kvh,
                D,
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
          bad_page = true;
          break;
        }
        kp += int(simd_lid) * qk;
        vp += int(simd_lid) * qk;
      } else if (row < bl) {
        kp = kb + row * D;
        vp = vb + row * D;
      } else {
        kp = kt + (row - bl) * D;
        vp = vt + (row - bl) * D;
      }
      float score = 0.0f;
      if (qk == 8) {
        const float4 k0 = float4(*(const device vec<KVT, 4>*)kp);
        const float4 k1 = float4(*(const device vec<KVT, 4>*)(kp + 4));
        score =
            metal::fma(
                qs[0],
                k0.x,
                metal::fma(
                    qs[1], k0.y, metal::fma(qs[2], k0.z, qs[3] * k0.w))) +
            metal::fma(
                qs[4],
                k1.x,
                metal::fma(qs[5], k1.y, metal::fma(qs[6], k1.z, qs[7] * k1.w)));
      } else if (qk == 4) {
        const float4 k0 = float4(*(const device vec<KVT, 4>*)kp);
        score = metal::fma(
            qs[0],
            k0.x,
            metal::fma(qs[1], k0.y, metal::fma(qs[2], k0.z, qs[3] * k0.w)));
      } else {
        for (int j = 0; j < qk; j++) {
          score = metal::fma(qs[j], float(kp[j]), score);
        }
      }
      score = metal::simd_sum(score);
      const float new_max = metal::max(max_s, score);
      const float factor = metal::fast::exp(max_s - new_max);
      const float e = metal::fast::exp(score - new_max);
      max_s = new_max;
      sum_e = sum_e * factor + e;
      if (qk == 8) {
        const float4 v0 = float4(*(const device vec<KVT, 4>*)vp);
        const float4 v1 = float4(*(const device vec<KVT, 4>*)(vp + 4));
        o[0] = metal::fma(o[0], factor, e * v0.x);
        o[1] = metal::fma(o[1], factor, e * v0.y);
        o[2] = metal::fma(o[2], factor, e * v0.z);
        o[3] = metal::fma(o[3], factor, e * v0.w);
        o[4] = metal::fma(o[4], factor, e * v1.x);
        o[5] = metal::fma(o[5], factor, e * v1.y);
        o[6] = metal::fma(o[6], factor, e * v1.z);
        o[7] = metal::fma(o[7], factor, e * v1.w);
      } else if (qk == 4) {
        const float4 v0 = float4(*(const device vec<KVT, 4>*)vp);
        o[0] = metal::fma(o[0], factor, e * v0.x);
        o[1] = metal::fma(o[1], factor, e * v0.y);
        o[2] = metal::fma(o[2], factor, e * v0.z);
        o[3] = metal::fma(o[3], factor, e * v0.w);
      } else {
        for (int j = 0; j < qk; j++) {
          o[j] = metal::fma(o[j], factor, e * float(vp[j]));
        }
      }
    }
    if (pool_mode && bad_page) {
      break;
    }
  }

  threadgroup float tg_max[MAX_NSG];
  threadgroup float tg_sum[MAX_NSG];
  threadgroup float tg_o[MAX_NSG][256];
  if (simd_lid == 0) {
    tg_max[simd_gid] = (pool_mode && bad_page) ? NAN : max_s;
    tg_sum[simd_gid] = (pool_mode && bad_page) ? NAN : sum_e;
  }
  const int base_d = int(simd_lid) * qk;
  for (int j = 0; j < qk; j++) {
    tg_o[simd_gid][base_d + j] = o[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid != 0) {
    return;
  }
  device QT* op = out + q_off;
  if (pool_mode) {
    bool any_nan = false;
    for (int s = 0; s < int(nsg); s++) {
      if (metal::isnan(tg_sum[s]) || metal::isnan(tg_max[s])) {
        any_nan = true;
      }
    }
    if (any_nan) {
      for (int j = 0; j < qk; j++) {
        op[j] = QT(NAN);
      }
      return;
    }
  }
  float gmax = -FLT_MAX;
  for (int s = 0; s < int(nsg); s++) {
    if (tg_sum[s] > 0.0f) {
      gmax = metal::max(gmax, tg_max[s]);
    }
  }
  float gsum = 0.0f;
  float ws[MAX_NSG];
  for (int s = 0; s < int(nsg); s++) {
    if (tg_sum[s] > 0.0f) {
      ws[s] = metal::fast::exp(tg_max[s] - gmax);
      gsum += ws[s] * tg_sum[s];
    } else {
      ws[s] = 0.0f;
    }
  }
  const float inv = gsum > 0.0f ? (1.0f / gsum) : 0.0f;
  for (int j = 0; j < qk; j++) {
    float acc = 0.0f;
    for (int s = 0; s < int(nsg); s++) {
      acc = metal::fma(ws[s], tg_o[s][base_d + j], acc);
    }
    op[j] = QT(acc * inv);
  }
}

struct KqQsaBatchSparseGqaArgs {
  int B_chunk;
  int b0;
  int H;
  int Hkv;
  int G;
  int g_tile;
  int g_blocks;
  int L;
  int D;
  float scale;
  int causal;
  int n_pages;
  int page_rows;
  int tail_page;
  int splits;
  int bl[4];
  int len[4];
  int kb_cap[4];
  int kt_cap[4];
  int max_kv_len;
};

// GQA-shared batched sparse segmented attention: one threadgroup serves
// g_tile Q heads of one KV head, staging 8 KV rows at a time in 8 KB
// threadgroup memory so each K/V row is read once from DRAM across all
// g_tile heads. When splits > 1, writes float32 partials merged by
// kq_qsa_batch_sparse_merge.
template <typename QT, typename KVT>
[[kernel]] void kq_qsa_batch_sparse_gqa(
    const device QT* q [[buffer(0)]],
    device QT* out [[buffer(1)]],
    const constant KqQsaBatchSparseGqaArgs& a [[buffer(2)]],
    const device KVT* kb0 [[buffer(3)]],
    const device KVT* kb1 [[buffer(4)]],
    const device KVT* kb2 [[buffer(5)]],
    const device KVT* kb3 [[buffer(6)]],
    const device KVT* kt0 [[buffer(7)]],
    const device KVT* kt1 [[buffer(8)]],
    const device KVT* kt2 [[buffer(9)]],
    const device KVT* kt3 [[buffer(10)]],
    const device KVT* vb0 [[buffer(11)]],
    const device KVT* vb1 [[buffer(12)]],
    const device KVT* vb2 [[buffer(13)]],
    const device KVT* vb3 [[buffer(14)]],
    const device KVT* vt0 [[buffer(15)]],
    const device KVT* vt1 [[buffer(16)]],
    const device KVT* vt2 [[buffer(17)]],
    const device KVT* vt3 [[buffer(18)]],
    const device int* pages [[buffer(19)]],
    device float* part_o [[buffer(20)]],
    device float* part_max [[buffer(21)]],
    device float* part_sum [[buffer(22)]],
    const device int32_t* table [[buffer(23), function_constant(pool_mode)]],
    const device int32_t* params [[buffer(24), function_constant(pool_mode)]],
    const constant KQPoolSDPAMeta& pm
    [[buffer(25), function_constant(pool_mode)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr int BLK = 8;
  const int kvh = int(tg.x) / a.g_blocks;
  const int gb = int(tg.x) % a.g_blocks;
  const int bi = int(tg.y);
  const int l = int(tg.z) / a.splits;
  const int sp = int(tg.z) % a.splits;
  const int b = a.b0 + bi;
  const int h = kvh * a.G + gb * a.g_tile + int(simd_gid);
  const int D = a.D;
  const int qk = D / 32;
  const int lane_d = int(simd_lid) * qk;
  const int64_t q_off = ((int64_t(b) * a.H + h) * a.L + l) * D + lane_d;

  int32_t trow = 0;
  int32_t max_pages = 0;
  bool bad_page = false;
  int len = 0;
  int bl = 0;
  if (pool_mode) {
    trow = params[pm.row_slot + b];
    const int raw_len = params[pm.len_slot + b];
    const int64_t cap = int64_t(pm.table_cols) * int64_t(pm.pool_page_rows);
    if (trow < 0 || trow >= pm.table_rows || raw_len < 0 ||
        int64_t(raw_len) > cap || raw_len > a.max_kv_len) {
      bad_page = true;
      len = 0;
    } else {
      len = raw_len;
    }
    max_pages = len > 0 ? ((len - 1) / pm.pool_page_rows + 1) : 0;
    if (bad_page) {
      if (a.splits == 1) {
        device QT* op = out + q_off;
        for (int j = 0; j < qk; j++) {
          op[j] = QT(NAN);
        }
      } else if (simd_lid == 0) {
        const int64_t p_idx_base =
            ((int64_t(b) * a.H + h) * a.L + l) * a.splits + sp;
        part_max[p_idx_base] = NAN;
        part_sum[p_idx_base] = NAN;
      }
      return;
    }
  } else {
    len = a.len[bi];
    bl = a.bl[bi];
  }
  const int key_end = a.causal ? (len - a.L + l + 1) : len;

  const device KVT* kb = nullptr;
  const device KVT* kt = nullptr;
  const device KVT* vb = nullptr;
  const device KVT* vt = nullptr;
  if (!pool_mode) {
    const device KVT* kbs[4] = {kb0, kb1, kb2, kb3};
    const device KVT* kts[4] = {kt0, kt1, kt2, kt3};
    const device KVT* vbs[4] = {vb0, vb1, vb2, vb3};
    const device KVT* vts[4] = {vt0, vt1, vt2, vt3};
    const int64_t kb_off = int64_t(kvh) * a.kb_cap[bi] * D + lane_d;
    const int64_t kt_off = int64_t(kvh) * a.kt_cap[bi] * D + lane_d;
    kb = kbs[bi] + kb_off;
    kt = kts[bi] + kt_off;
    vb = vbs[bi] + kb_off;
    vt = vts[bi] + kt_off;
  }

  const device QT* qp = q + q_off;

  float qs[8];
  float o[8];
  for (int j = 0; j < qk; j++) {
    qs[j] = a.scale * float(qp[j]);
    o[j] = 0.0f;
  }

  float max_s = -FLT_MAX;
  float sum_e = 0.0f;

  const int n_pages = a.n_pages;
  const int pr = a.page_rows;
  const bool has_tail = !kq_qsa_gqa_dense && (a.tail_page != 0) &&
      (key_end > 0) && (key_end % pr != 0);
  const int tail_pg = kq_qsa_gqa_dense ? 0 : (key_end / pr);
  const int total_pages = kq_qsa_gqa_dense ? 0 : (n_pages + (has_tail ? 1 : 0));
  const int p0 =
      kq_qsa_gqa_dense ? 0 : int((int64_t(total_pages) * sp) / a.splits);
  const int p1 =
      kq_qsa_gqa_dense ? 0 : int((int64_t(total_pages) * (sp + 1)) / a.splits);
  const int64_t d_r0 =
      kq_qsa_gqa_dense ? ((int64_t(key_end) * sp) / a.splits) : 0;
  const int64_t d_r1 =
      kq_qsa_gqa_dense ? ((int64_t(key_end) * (sp + 1)) / a.splits) : 0;
  const device int* prow =
      kq_qsa_gqa_dense ? nullptr : (pages + (int64_t(b) * a.L + l) * n_pages);
  const int eff_pr = (key_end > 0) ? metal::min(pr, key_end) : 0;
  const int64_t total_slots =
      kq_qsa_gqa_dense ? (d_r1 - d_r0) : (int64_t(p1 - p0) * int64_t(eff_pr));

  alignas(16) threadgroup KVT K_smem[BLK * 256];
  alignas(16) threadgroup KVT V_smem[BLK * 256];
  threadgroup uchar valid_slot[BLK];

  for (int64_t slot0 = 0; slot0 < total_slots; slot0 += BLK) {
    for (int r_slot = int(simd_gid); r_slot < BLK; r_slot += int(nsg)) {
      const int64_t sl = slot0 + r_slot;
      bool ok = false;
      int64_t row = -1;
      if (sl < total_slots) {
        if (kq_qsa_gqa_dense) {
          row = d_r0 + sl;
          ok = row < key_end;
        } else {
          const int p_idx = p0 + int(sl / eff_pr);
          const int r_in_p = int(sl % eff_pr);
          const int pg = p_idx < n_pages ? prow[p_idx] : tail_pg;
          if (pg >= 0) {
            row = int64_t(pg) * pr + r_in_p;
            ok = row < key_end;
          }
        }
      }
      uchar st = 0;
      if (ok) {
        const device KVT* kp = nullptr;
        const device KVT* vp = nullptr;
        if (pool_mode) {
          if (kq_pool_row_ptrs_dyn<KVT>(
                  table,
                  pm,
                  trow,
                  row,
                  max_pages,
                  kvh,
                  D,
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
            kp += lane_d;
            vp += lane_d;
            st = 1;
          } else {
            st = 2;
          }
        } else {
          kp = row < bl ? (kb + row * D) : (kt + (row - bl) * D);
          vp = row < bl ? (vb + row * D) : (vt + (row - bl) * D);
          st = 1;
        }
        if (st == 1) {
          threadgroup KVT* ks = K_smem + r_slot * D + lane_d;
          threadgroup KVT* vs = V_smem + r_slot * D + lane_d;
          if (qk == 8) {
            *(threadgroup uint4*)ks = *(const device uint4*)kp;
            *(threadgroup uint4*)vs = *(const device uint4*)vp;
          } else if (qk == 4) {
            *(threadgroup uint2*)ks = *(const device uint2*)kp;
            *(threadgroup uint2*)vs = *(const device uint2*)vp;
          } else {
            for (int j = 0; j < qk; j++) {
              ks[j] = kp[j];
              vs[j] = vp[j];
            }
          }
        }
      }
      if (simd_lid == 0) {
        valid_slot[r_slot] = st;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pool_mode) {
      bool blk_bad = false;
      for (int r = 0; r < BLK; r++) {
        if (valid_slot[r] == 2) {
          blk_bad = true;
        }
      }
      if (blk_bad) {
        bad_page = true;
        break;
      }
    }

    for (int r = 0; r < BLK; r++) {
      if (valid_slot[r] != 1) {
        continue;
      }
      const threadgroup KVT* ks = K_smem + r * D + lane_d;
      const threadgroup KVT* vs = V_smem + r * D + lane_d;
      float score = 0.0f;
      if (qk == 8) {
        const uint4 ku = *(const threadgroup uint4*)ks;
        const float4 k0 = float4(as_type<vec<KVT, 4>>(ku.xy));
        const float4 k1 = float4(as_type<vec<KVT, 4>>(ku.zw));
        score =
            metal::fma(
                qs[0],
                k0.x,
                metal::fma(
                    qs[1], k0.y, metal::fma(qs[2], k0.z, qs[3] * k0.w))) +
            metal::fma(
                qs[4],
                k1.x,
                metal::fma(qs[5], k1.y, metal::fma(qs[6], k1.z, qs[7] * k1.w)));
      } else if (qk == 4) {
        const float4 k0 = float4(*(const threadgroup vec<KVT, 4>*)ks);
        score = metal::fma(
            qs[0],
            k0.x,
            metal::fma(qs[1], k0.y, metal::fma(qs[2], k0.z, qs[3] * k0.w)));
      } else {
        for (int j = 0; j < qk; j++) {
          score = metal::fma(qs[j], float(ks[j]), score);
        }
      }
      score = metal::simd_sum(score);
      const float new_max = metal::max(max_s, score);
      const float factor = metal::fast::exp(max_s - new_max);
      const float e = metal::fast::exp(score - new_max);
      max_s = new_max;
      sum_e = sum_e * factor + e;
      if (qk == 8) {
        const uint4 vu = *(const threadgroup uint4*)vs;
        const float4 v0 = float4(as_type<vec<KVT, 4>>(vu.xy));
        const float4 v1 = float4(as_type<vec<KVT, 4>>(vu.zw));
        o[0] = metal::fma(o[0], factor, e * v0.x);
        o[1] = metal::fma(o[1], factor, e * v0.y);
        o[2] = metal::fma(o[2], factor, e * v0.z);
        o[3] = metal::fma(o[3], factor, e * v0.w);
        o[4] = metal::fma(o[4], factor, e * v1.x);
        o[5] = metal::fma(o[5], factor, e * v1.y);
        o[6] = metal::fma(o[6], factor, e * v1.z);
        o[7] = metal::fma(o[7], factor, e * v1.w);
      } else if (qk == 4) {
        const float4 v0 = float4(*(const threadgroup vec<KVT, 4>*)vs);
        o[0] = metal::fma(o[0], factor, e * v0.x);
        o[1] = metal::fma(o[1], factor, e * v0.y);
        o[2] = metal::fma(o[2], factor, e * v0.z);
        o[3] = metal::fma(o[3], factor, e * v0.w);
      } else {
        for (int j = 0; j < qk; j++) {
          o[j] = metal::fma(o[j], factor, e * float(vs[j]));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (a.splits == 1) {
    device QT* op = out + q_off;
    if (pool_mode && bad_page) {
      for (int j = 0; j < qk; j++) {
        op[j] = QT(NAN);
      }
      return;
    }
    const float inv = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
    for (int j = 0; j < qk; j++) {
      op[j] = QT(o[j] * inv);
    }
    return;
  }

  const int64_t p_idx_base = ((int64_t(b) * a.H + h) * a.L + l) * a.splits + sp;
  device float* po = part_o + p_idx_base * D + lane_d;
  for (int j = 0; j < qk; j++) {
    po[j] = o[j];
  }
  if (simd_lid == 0) {
    part_max[p_idx_base] = (pool_mode && bad_page) ? NAN : max_s;
    part_sum[p_idx_base] = (pool_mode && bad_page) ? NAN : sum_e;
  }
}

template <typename QT>
[[kernel]] void kq_qsa_batch_sparse_merge(
    const device float* part_o [[buffer(0)]],
    const device float* part_max [[buffer(1)]],
    const device float* part_sum [[buffer(2)]],
    device QT* out [[buffer(3)]],
    const constant int& H [[buffer(4)]],
    const constant int& L [[buffer(5)]],
    const constant int& D [[buffer(6)]],
    const constant int& splits [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int h = int(tg.x);
  const int b = int(tg.y);
  const int l = int(tg.z);
  const int qk = D / 32;
  const int lane_d = int(simd_lid) * qk;
  const int64_t row_idx = (int64_t(b) * H + h) * L + l;
  const int64_t s_base = row_idx * splits;

  float gmax = -FLT_MAX;
  bool any_nan = false;
  for (int sp = 0; sp < splits; sp++) {
    const float pmx = part_max[s_base + sp];
    const float psm = part_sum[s_base + sp];
    if (metal::isnan(pmx) || metal::isnan(psm)) {
      any_nan = true;
    } else if (psm > 0.0f) {
      gmax = metal::max(gmax, pmx);
    }
  }
  device QT* op = out + row_idx * D + lane_d;
  if (any_nan) {
    for (int j = 0; j < qk; j++) {
      op[j] = QT(NAN);
    }
    return;
  }
  float gsum = 0.0f;
  float ws[16];
  for (int sp = 0; sp < splits; sp++) {
    const float ps = part_sum[s_base + sp];
    if (ps > 0.0f) {
      ws[sp] = metal::fast::exp(part_max[s_base + sp] - gmax);
      gsum += ws[sp] * ps;
    } else {
      ws[sp] = 0.0f;
    }
  }
  const float inv = gsum > 0.0f ? (1.0f / gsum) : 0.0f;
  float acc[8];
  for (int j = 0; j < qk; j++) {
    acc[j] = 0.0f;
  }
  for (int sp = 0; sp < splits; sp++) {
    const float w = ws[sp];
    if (w == 0.0f) {
      continue;
    }
    const device float* po = part_o + (s_base + sp) * D + lane_d;
    for (int j = 0; j < qk; j++) {
      acc[j] = metal::fma(w, po[j], acc[j]);
    }
  }
  for (int j = 0; j < qk; j++) {
    op[j] = QT(acc[j] * inv);
  }
}
