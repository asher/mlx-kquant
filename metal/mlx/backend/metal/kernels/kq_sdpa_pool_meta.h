// Shared host/device metadata structs for folded SDPA scalar arguments and
// paged KV pool addressing (kq_sdpa.h, kq_sdpa_nax.h, src/kquant_sdpa.cpp).
// Keep include-free and fixed-width with explicit padding so sizeof and
// offsetof match between C++ and Metal.
#pragma once

struct KQSdpaGqaMeta {
  int32_t N;
  int32_t q_len;
  int32_t n_pages;
  float scale;
  int32_t sink_rows;
  int32_t n_rec_keys;
  int32_t live_row0;
  int32_t full_vis;
  int32_t tail_rows;
  int32_t _pad0;
  uint64_t k_head_stride;
  uint64_t k_seq_stride;
  uint64_t v_head_stride;
  uint64_t v_seq_stride;
  uint64_t k_batch_stride;
  uint64_t v_batch_stride;
  uint64_t ks_head_stride;
  uint64_t ks_seq_stride;
  uint64_t vs_head_stride;
  uint64_t vs_seq_stride;
  uint64_t stage_k_head;
  uint64_t stage_v_head;
};

struct KQSdpaVerifyMeta {
  int32_t N;
  int32_t q_len;
  int32_t n_rows;
  int32_t window;
  float scale;
  int32_t sink_rows;
  int32_t n_rec_keys;
  int32_t live_row0;
  int32_t full_vis;
  int32_t tail_rows;
  uint64_t k_head_stride;
  uint64_t k_seq_stride;
  uint64_t v_head_stride;
  uint64_t v_seq_stride;
  uint64_t k_batch_stride;
  uint64_t v_batch_stride;
  uint64_t ks_head_stride;
  uint64_t ks_seq_stride;
  uint64_t vs_head_stride;
  uint64_t vs_seq_stride;
  uint64_t stage_k_head;
  uint64_t stage_v_head;
};

struct KQSdpaGqaNaxMeta {
  int32_t N;
  int32_t gqa;
  float scale;
  int32_t _pad0;
  uint64_t k_head_stride;
  uint64_t k_seq_stride;
  uint64_t v_head_stride;
  uint64_t v_seq_stride;
  uint64_t k_batch_stride;
  uint64_t v_batch_stride;
};

struct KQSdpaFaIndexedMeta {
  int32_t N;
  int32_t kv_len;
  float scale;
  int32_t n_heads;
  int32_t n_queries;
  int32_t has_ends;
  uint64_t kv_seq_stride;
};

struct KQPoolSDPAMeta {
  uint64_t k_region_offsets[16];
  uint64_t v_region_offsets[16];
  uint64_t ks_region_offsets[16];
  uint64_t kb_region_offsets[16];
  uint64_t vs_region_offsets[16];
  uint64_t vb_region_offsets[16];
  uint64_t extent_rows[16];
  uint64_t extent_pages[16];
  int32_t pool_page_rows;
  int32_t table_rows;
  int32_t table_cols;
  int32_t row_slot;
  int32_t len_slot;
  int32_t n_extents;
  int32_t _pad0;
  int32_t _pad1;
};

#ifdef __METAL_VERSION__

// Extent class for pool-mode SDPA kernels: 0 = contiguous K/V (default),
// 1 / 4 / 16 = paged pool with switch specialized to 1, 4, or 16 slabs.
constant int pool_ext_class_fc [[function_constant(17)]];
constant int pool_ext_class =
    is_function_constant_defined(pool_ext_class_fc) ? pool_ext_class_fc : 0;
constant bool pool_mode = pool_ext_class > 0;

// Bounds-checked page table lookup. Never reads table[trow, p] for
// p >= max_pages (ceil(row_end / P)) so concurrent host reservations above
// live length cannot race.
inline bool kq_pool_resolve_page(
    const device int32_t* table,
    const constant KQPoolSDPAMeta& pm,
    int32_t trow,
    int32_t p,
    int32_t max_pages,
    thread int32_t& out_ext,
    thread int32_t& out_slot) {
  if (trow < 0 || trow >= pm.table_rows || p < 0 || p >= max_pages ||
      p >= pm.table_cols) {
    return false;
  }
  const int32_t pid = table[int64_t(trow) * pm.table_cols + p];
  if (pid < 0) {
    return false;
  }
  const int32_t ext = pid >> 20;
  const int32_t slot = pid & 0xFFFFF;
  if (ext < 0 || ext >= pm.n_extents || slot < 0 ||
      uint64_t(slot) >= pm.extent_pages[ext]) {
    return false;
  }
  out_ext = ext;
  out_slot = slot;
  return true;
}

// Extent-class-specialized slab pointer selector. At class 1 there is no
// switch; at class 4 only s0..s3 are referenced.
inline const device uint8_t* kq_pool_select_slab(
    int32_t ext,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15) {
  if (pool_ext_class == 1) {
    return s0;
  } else if (pool_ext_class == 4) {
    switch (ext & 3) {
      case 0:
        return s0;
      case 1:
        return s1;
      case 2:
        return s2;
      default:
        return s3;
    }
  } else {
    switch (ext & 15) {
      case 0:
        return s0;
      case 1:
        return s1;
      case 2:
        return s2;
      case 3:
        return s3;
      case 4:
        return s4;
      case 5:
        return s5;
      case 6:
        return s6;
      case 7:
        return s7;
      case 8:
        return s8;
      case 9:
        return s9;
      case 10:
        return s10;
      case 11:
        return s11;
      case 12:
        return s12;
      case 13:
        return s13;
      case 14:
        return s14;
      default:
        return s15;
    }
  }
}

template <typename T, int D>
inline bool kq_pool_page_ptrs(
    const device int32_t* table,
    const constant KQPoolSDPAMeta& pm,
    int32_t trow,
    int32_t p,
    int32_t max_pages,
    int kv_head_idx,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15,
    thread const device T*& k_page_base,
    thread const device T*& v_page_base) {
  int32_t ext = 0;
  int32_t slot = 0;
  if (!kq_pool_resolve_page(table, pm, trow, p, max_pages, ext, slot)) {
    k_page_base = nullptr;
    v_page_base = nullptr;
    return false;
  }
  const int32_t ei = (pool_ext_class == 1) ? 0
      : (pool_ext_class == 4)              ? (ext & 3)
                                           : (ext & 15);
  const uint64_t ext_rows = pm.extent_rows[ei];
  const uint64_t phys_row0 = uint64_t(slot) * uint64_t(pm.pool_page_rows);
  const uint64_t elem_base =
      (uint64_t(kv_head_idx) * ext_rows + phys_row0) * uint64_t(D);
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
  k_page_base =
      reinterpret_cast<const device T*>(slab + pm.k_region_offsets[ei]) +
      elem_base;
  v_page_base =
      reinterpret_cast<const device T*>(slab + pm.v_region_offsets[ei]) +
      elem_base;
  return true;
}

template <typename T>
inline bool kq_pool_row_ptrs_dyn(
    const device int32_t* table,
    const constant KQPoolSDPAMeta& pm,
    int32_t trow,
    int64_t logical_row,
    int32_t max_pages,
    int kv_head_idx,
    int D,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15,
    thread const device T*& k_row_ptr,
    thread const device T*& v_row_ptr) {
  if (logical_row < 0) {
    k_row_ptr = nullptr;
    v_row_ptr = nullptr;
    return false;
  }
  const int32_t p = int32_t(logical_row / pm.pool_page_rows);
  const int32_t r_in_p = int32_t(logical_row - int64_t(p) * pm.pool_page_rows);
  int32_t ext = 0;
  int32_t slot = 0;
  if (!kq_pool_resolve_page(table, pm, trow, p, max_pages, ext, slot)) {
    k_row_ptr = nullptr;
    v_row_ptr = nullptr;
    return false;
  }
  const int32_t ei = (pool_ext_class == 1) ? 0
      : (pool_ext_class == 4)              ? (ext & 3)
                                           : (ext & 15);
  const uint64_t ext_rows = pm.extent_rows[ei];
  const uint64_t phys_row =
      uint64_t(slot) * uint64_t(pm.pool_page_rows) + uint64_t(r_in_p);
  const uint64_t elem_base =
      (uint64_t(kv_head_idx) * ext_rows + phys_row) * uint64_t(D);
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
  k_row_ptr =
      reinterpret_cast<const device T*>(slab + pm.k_region_offsets[ei]) +
      elem_base;
  v_row_ptr =
      reinterpret_cast<const device T*>(slab + pm.v_region_offsets[ei]) +
      elem_base;
  return true;
}

template <typename T, int D>
inline bool kq_pool_page_ptrs_q8(
    const device int32_t* table,
    const constant KQPoolSDPAMeta& pm,
    int32_t trow,
    int32_t p,
    int32_t max_pages,
    int kv_head_idx,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15,
    thread const device uint32_t*& kw_page_base,
    thread const device T*& ks_page_base,
    thread const device T*& kb_page_base,
    thread const device uint32_t*& vw_page_base,
    thread const device T*& vs_page_base,
    thread const device T*& vb_page_base) {
  int32_t ext = 0;
  int32_t slot = 0;
  if (!kq_pool_resolve_page(table, pm, trow, p, max_pages, ext, slot)) {
    kw_page_base = nullptr;
    ks_page_base = nullptr;
    kb_page_base = nullptr;
    vw_page_base = nullptr;
    vs_page_base = nullptr;
    vb_page_base = nullptr;
    return false;
  }
  const int32_t ei = (pool_ext_class == 1) ? 0
      : (pool_ext_class == 4)              ? (ext & 3)
                                           : (ext & 15);
  const uint64_t ext_rows = pm.extent_rows[ei];
  const uint64_t phys_row0 = uint64_t(slot) * uint64_t(pm.pool_page_rows);
  const uint64_t row_idx = uint64_t(kv_head_idx) * ext_rows + phys_row0;
  constexpr uint64_t W_WORDS = D < 4 ? 1 : uint64_t(D / 4);
  constexpr uint64_t W_SCALES = D < 64 ? 1 : uint64_t(D / 64);
  const uint64_t word_base = row_idx * W_WORDS;
  const uint64_t sc_base = row_idx * W_SCALES;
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
  kw_page_base =
      reinterpret_cast<const device uint32_t*>(slab + pm.k_region_offsets[ei]) +
      word_base;
  ks_page_base =
      reinterpret_cast<const device T*>(slab + pm.ks_region_offsets[ei]) +
      sc_base;
  kb_page_base =
      reinterpret_cast<const device T*>(slab + pm.kb_region_offsets[ei]) +
      sc_base;
  vw_page_base =
      reinterpret_cast<const device uint32_t*>(slab + pm.v_region_offsets[ei]) +
      word_base;
  vs_page_base =
      reinterpret_cast<const device T*>(slab + pm.vs_region_offsets[ei]) +
      sc_base;
  vb_page_base =
      reinterpret_cast<const device T*>(slab + pm.vb_region_offsets[ei]) +
      sc_base;
  return true;
}

template <int D>
inline bool kq_pool_rec_ptrs_kvarn(
    const device int32_t* table,
    const constant KQPoolSDPAMeta& pm,
    int32_t trow,
    int32_t rec,
    int32_t max_pages,
    int kv_head_idx,
    int k_bits,
    int v_bits,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15,
    thread const device uint32_t*& krec_base,
    thread const device half*& kax_base,
    thread const device uint32_t*& vrec_base,
    thread const device half*& vax_base) {
  const int32_t rec_per_page = pm.pool_page_rows >> 7;
  if (rec < 0 || rec_per_page <= 0) {
    krec_base = nullptr;
    kax_base = nullptr;
    vrec_base = nullptr;
    vax_base = nullptr;
    return false;
  }
  const int32_t p = rec / rec_per_page;
  const int32_t rec_in_page = rec - p * rec_per_page;
  int32_t ext = 0;
  int32_t slot = 0;
  if (!kq_pool_resolve_page(table, pm, trow, p, max_pages, ext, slot)) {
    krec_base = nullptr;
    kax_base = nullptr;
    vrec_base = nullptr;
    vax_base = nullptr;
    return false;
  }
  const int32_t ei = (pool_ext_class == 1) ? 0
      : (pool_ext_class == 4)              ? (ext & 3)
                                           : (ext & 15);
  const uint64_t ext_recs = pm.extent_rows[ei];
  const uint64_t phys_rec =
      uint64_t(slot) * uint64_t(rec_per_page) + uint64_t(rec_in_page);
  const uint64_t rec_idx = uint64_t(kv_head_idx) * ext_recs + phys_rec;
  constexpr uint64_t SL = D < 128 ? 1 : uint64_t(D / 128);
  const uint64_t k_rec_words = SL * 512ULL * uint64_t(k_bits);
  const uint64_t v_rec_words = SL * 512ULL * uint64_t(v_bits);
  constexpr uint64_t AX_ELEMS = SL * 384ULL;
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
  krec_base =
      reinterpret_cast<const device uint32_t*>(slab + pm.k_region_offsets[ei]) +
      rec_idx * k_rec_words;
  kax_base =
      reinterpret_cast<const device half*>(slab + pm.ks_region_offsets[ei]) +
      rec_idx * AX_ELEMS;
  vrec_base =
      reinterpret_cast<const device uint32_t*>(slab + pm.v_region_offsets[ei]) +
      rec_idx * v_rec_words;
  vax_base =
      reinterpret_cast<const device half*>(slab + pm.vs_region_offsets[ei]) +
      rec_idx * AX_ELEMS;
  return true;
}

#endif // __METAL_VERSION__
