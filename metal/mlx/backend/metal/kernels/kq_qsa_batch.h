#pragma once

// Batched dense segmented attention over independent per-row (kb, kt, vb, vt)
// caches. Supports causal and non-causal queries in one pass with up to 8
// simdgroups per (head, batch_row, query_pos) threadgroup.
// Head dim D must be a multiple of 32 and at most 256.

#include <metal_simdgroup>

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
  const int len = a.len[bi];
  const int bl = a.bl[bi];
  const int key_end = a.causal ? (len - a.L + l + 1) : len;

  const device KVT* kbs[4] = {kb0, kb1, kb2, kb3};
  const device KVT* kts[4] = {kt0, kt1, kt2, kt3};
  const device KVT* vbs[4] = {vb0, vb1, vb2, vb3};
  const device KVT* vts[4] = {vt0, vt1, vt2, vt3};

  const int64_t kb_off = int64_t(kvh) * a.kb_cap[bi] * D + int(simd_lid) * qk;
  const int64_t kt_off = int64_t(kvh) * a.kt_cap[bi] * D + int(simd_lid) * qk;
  const device KVT* kb = kbs[bi] + kb_off;
  const device KVT* kt = kts[bi] + kt_off;
  const device KVT* vb = vbs[bi] + kb_off;
  const device KVT* vt = vts[bi] + kt_off;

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
    if (row < bl) {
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
    tg_max[simd_gid] = max_s;
    tg_sum[simd_gid] = sum_e;
  }
  const int base_d = int(simd_lid) * qk;
  for (int j = 0; j < qk; j++) {
    tg_o[simd_gid][base_d + j] = o[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid != 0) {
    return;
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
  device QT* op = out + q_off;
  for (int j = 0; j < qk; j++) {
    float acc = 0.0f;
    for (int s = 0; s < int(nsg); s++) {
      acc = metal::fma(ws[s], tg_o[s][base_d + j], acc);
    }
    op[j] = QT(acc * inv);
  }
}
