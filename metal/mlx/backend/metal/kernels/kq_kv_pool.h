// Paged KV pool primitives: head-strided in-place append, multi-extent gather,
// multi-extent scatter, and multi-extent row copy / 0xFF audit fill.
// Every offset computation uses 64-bit integers so slabs past 2 GiB address
// cleanly without overflow.

struct KqKvAppendStridedArgs {
  int shape[4];
  int64_t x_strides[4];
  int64_t head_stride;
  int64_t offset;
  int64_t size;
};

template <typename T>
[[kernel]] void kq_kv_append_strided(
    const device T* x [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant KqKvAppendStridedArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (int64_t(gid) >= a.size) {
    return;
  }
  const int64_t D = a.shape[3];
  const int64_t n = a.shape[2];
  const int64_t H = a.shape[1];
  int64_t rem = int64_t(gid);
  const int64_t d = rem % D;
  rem /= D;
  const int64_t t = rem % n;
  rem /= n;
  const int64_t h = rem % H;
  const int64_t b = rem / H;
  const int64_t src = b * a.x_strides[0] + h * a.x_strides[1] +
      t * a.x_strides[2] + d * a.x_strides[3];
  const int64_t dst = (b * H + h) * a.head_stride + (a.offset + t) * D + d;
  out[dst] = x[src];
}

struct KqKvPoolGatherArgs {
  int64_t region_offsets[16];
  int64_t extent_rows[16];
  int64_t extent_pages[16];
  int64_t start_row;
  int64_t count_rows;
  int32_t n_extents;
  int32_t table_rows;
  int32_t table_cols;
  int32_t row_slot;
  int32_t heads;
  int32_t width;
  int32_t stream_page_rows;
  int32_t _pad;
};

template <typename T>
[[kernel]] void kq_kv_pool_gather(
    const device uint8_t* s0 [[buffer(0)]],
    const device uint8_t* s1 [[buffer(1)]],
    const device uint8_t* s2 [[buffer(2)]],
    const device uint8_t* s3 [[buffer(3)]],
    const device uint8_t* s4 [[buffer(4)]],
    const device uint8_t* s5 [[buffer(5)]],
    const device uint8_t* s6 [[buffer(6)]],
    const device uint8_t* s7 [[buffer(7)]],
    const device uint8_t* s8 [[buffer(8)]],
    const device uint8_t* s9 [[buffer(9)]],
    const device uint8_t* s10 [[buffer(10)]],
    const device uint8_t* s11 [[buffer(11)]],
    const device uint8_t* s12 [[buffer(12)]],
    const device uint8_t* s13 [[buffer(13)]],
    const device uint8_t* s14 [[buffer(14)]],
    const device uint8_t* s15 [[buffer(15)]],
    const device int32_t* table [[buffer(16)]],
    const device int32_t* params [[buffer(17)]],
    device T* out [[buffer(18)]],
    const constant KqKvPoolGatherArgs& a [[buffer(19)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int64_t d = int64_t(gid.x);
  const int64_t r = int64_t(gid.y);
  const int64_t h = int64_t(gid.z);
  if (d >= a.width || r >= a.count_rows || h >= a.heads) {
    return;
  }
  const int64_t out_idx = (h * a.count_rows + r) * a.width + d;
  const int32_t trow = params[a.row_slot];
  const int64_t logical_row = a.start_row + r;
  const int64_t page_idx = logical_row / a.stream_page_rows;
  const int64_t row_in_page = logical_row - page_idx * a.stream_page_rows;
  if (trow < 0 || trow >= a.table_rows || page_idx < 0 ||
      page_idx >= a.table_cols) {
    out[out_idx] = static_cast<T>(~T(0));
    return;
  }
  const int32_t pid = table[int64_t(trow) * a.table_cols + page_idx];
  if (pid < 0) {
    out[out_idx] = static_cast<T>(~T(0));
    return;
  }
  const int32_t ext = pid >> 20;
  const int32_t slot = pid & 0xFFFFF;
  if (ext < 0 || ext >= a.n_extents || slot < 0 ||
      int64_t(slot) >= a.extent_pages[ext]) {
    out[out_idx] = static_cast<T>(~T(0));
    return;
  }
  const device uint8_t* slabs[16] = {
      s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15};
  const int64_t phys_row = int64_t(slot) * a.stream_page_rows + row_in_page;
  const int64_t elem_off = (h * a.extent_rows[ext] + phys_row) * a.width + d;
  const device T* base =
      reinterpret_cast<const device T*>(slabs[ext] + a.region_offsets[ext]);
  out[out_idx] = base[elem_off];
}

struct KqKvPoolGatherRowsArgs {
  int64_t region_offsets[16];
  int64_t extent_rows[16];
  int64_t extent_pages[16];
  int64_t idx_stride_b;
  int64_t idx_stride_n;
  int64_t count_rows;
  int32_t batch_size;
  int32_t n_extents;
  int32_t table_rows;
  int32_t table_cols;
  int32_t row_slot;
  int32_t len_slot;
  int32_t heads;
  int32_t width;
  int32_t stream_page_rows;
  int32_t tokens_per_row;
  int32_t indices_u32;
  int32_t _pad;
};

template <typename T>
[[kernel]] void kq_kv_pool_gather_rows(
    const device uint8_t* s0 [[buffer(0)]],
    const device uint8_t* s1 [[buffer(1)]],
    const device uint8_t* s2 [[buffer(2)]],
    const device uint8_t* s3 [[buffer(3)]],
    const device uint8_t* s4 [[buffer(4)]],
    const device uint8_t* s5 [[buffer(5)]],
    const device uint8_t* s6 [[buffer(6)]],
    const device uint8_t* s7 [[buffer(7)]],
    const device uint8_t* s8 [[buffer(8)]],
    const device uint8_t* s9 [[buffer(9)]],
    const device uint8_t* s10 [[buffer(10)]],
    const device uint8_t* s11 [[buffer(11)]],
    const device uint8_t* s12 [[buffer(12)]],
    const device uint8_t* s13 [[buffer(13)]],
    const device uint8_t* s14 [[buffer(14)]],
    const device uint8_t* s15 [[buffer(15)]],
    const device int32_t* table [[buffer(16)]],
    const device int32_t* params [[buffer(17)]],
    const device uint32_t* indices [[buffer(18)]],
    device T* out [[buffer(19)]],
    const constant KqKvPoolGatherRowsArgs& a [[buffer(20)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int64_t d = int64_t(gid.x);
  const int64_t r = int64_t(gid.y);
  const int64_t bh = int64_t(gid.z);
  const int64_t b = bh / a.heads;
  const int64_t h = bh - b * a.heads;
  if (d >= a.width || r >= a.count_rows || b >= a.batch_size) {
    return;
  }
  const int64_t out_idx = ((b * a.heads + h) * a.count_rows + r) * a.width + d;
  const uint32_t raw_idx = indices[b * a.idx_stride_b + r * a.idx_stride_n];
  const int64_t logical_row =
      a.indices_u32 ? int64_t(raw_idx) : int64_t(static_cast<int32_t>(raw_idx));
  if (logical_row < 0) {
    out[out_idx] = T(0);
    return;
  }
  const int32_t trow = params[a.row_slot + b];
  int64_t max_pages = int64_t(a.table_cols);
  if (a.len_slot >= 0) {
    const int32_t len_tok = params[a.len_slot + b];
    if (len_tok < 0) {
      out[out_idx] = static_cast<T>(~T(0));
      return;
    }
    const int64_t row_end = int64_t(len_tok) / a.tokens_per_row;
    if (logical_row >= row_end) {
      out[out_idx] = static_cast<T>(~T(0));
      return;
    }
    const int64_t live_pages =
        (row_end + a.stream_page_rows - 1) / a.stream_page_rows;
    if (live_pages < max_pages) {
      max_pages = live_pages;
    }
  }
  const int64_t page_idx = logical_row / a.stream_page_rows;
  const int64_t row_in_page = logical_row - page_idx * a.stream_page_rows;
  if (trow < 0 || trow >= a.table_rows || page_idx < 0 ||
      page_idx >= max_pages) {
    out[out_idx] = static_cast<T>(~T(0));
    return;
  }
  const int32_t pid = table[int64_t(trow) * a.table_cols + page_idx];
  if (pid < 0) {
    out[out_idx] = static_cast<T>(~T(0));
    return;
  }
  const int32_t ext = pid >> 20;
  const int32_t slot = pid & 0xFFFFF;
  if (ext < 0 || ext >= a.n_extents || slot < 0 ||
      int64_t(slot) >= a.extent_pages[ext]) {
    out[out_idx] = static_cast<T>(~T(0));
    return;
  }
  const device uint8_t* slabs[16] = {
      s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15};
  const int64_t phys_row = int64_t(slot) * a.stream_page_rows + row_in_page;
  const int64_t elem_off = (h * a.extent_rows[ext] + phys_row) * a.width + d;
  const device T* base =
      reinterpret_cast<const device T*>(slabs[ext] + a.region_offsets[ext]);
  out[out_idx] = base[elem_off];
}

struct KqKvPoolScatterArgs {
  int64_t region_offsets[16];
  int64_t extent_rows[16];
  int64_t extent_pages[16];
  int64_t x_strides[4];
  int64_t start_row;
  int64_t count_rows;
  int32_t n_extents;
  int32_t table_rows;
  int32_t table_cols;
  int32_t row_slot;
  int32_t heads;
  int32_t width;
  int32_t stream_page_rows;
  int32_t _pad;
};

template <typename T>
[[kernel]] void kq_kv_pool_scatter(
    device uint8_t* s0 [[buffer(0)]],
    device uint8_t* s1 [[buffer(1)]],
    device uint8_t* s2 [[buffer(2)]],
    device uint8_t* s3 [[buffer(3)]],
    device uint8_t* s4 [[buffer(4)]],
    device uint8_t* s5 [[buffer(5)]],
    device uint8_t* s6 [[buffer(6)]],
    device uint8_t* s7 [[buffer(7)]],
    device uint8_t* s8 [[buffer(8)]],
    device uint8_t* s9 [[buffer(9)]],
    device uint8_t* s10 [[buffer(10)]],
    device uint8_t* s11 [[buffer(11)]],
    device uint8_t* s12 [[buffer(12)]],
    device uint8_t* s13 [[buffer(13)]],
    device uint8_t* s14 [[buffer(14)]],
    device uint8_t* s15 [[buffer(15)]],
    const device int32_t* table [[buffer(16)]],
    const device int32_t* params [[buffer(17)]],
    const device T* x [[buffer(18)]],
    const constant KqKvPoolScatterArgs& a [[buffer(19)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int64_t d = int64_t(gid.x);
  const int64_t r = int64_t(gid.y);
  const int64_t h = int64_t(gid.z);
  if (d >= a.width || r >= a.count_rows || h >= a.heads) {
    return;
  }
  const int32_t trow = params[a.row_slot];
  const int64_t logical_row = a.start_row + r;
  const int64_t page_idx = logical_row / a.stream_page_rows;
  const int64_t row_in_page = logical_row - page_idx * a.stream_page_rows;
  if (trow < 0 || trow >= a.table_rows || page_idx < 0 ||
      page_idx >= a.table_cols) {
    return;
  }
  const int32_t pid = table[int64_t(trow) * a.table_cols + page_idx];
  if (pid < 0) {
    return;
  }
  const int32_t ext = pid >> 20;
  const int32_t slot = pid & 0xFFFFF;
  if (ext < 0 || ext >= a.n_extents || slot < 0 ||
      int64_t(slot) >= a.extent_pages[ext]) {
    return;
  }
  device uint8_t* slabs[16] = {
      s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15};
  const int64_t src =
      h * a.x_strides[1] + r * a.x_strides[2] + d * a.x_strides[3];
  const int64_t phys_row = int64_t(slot) * a.stream_page_rows + row_in_page;
  const int64_t elem_off = (h * a.extent_rows[ext] + phys_row) * a.width + d;
  device T* base =
      reinterpret_cast<device T*>(slabs[ext] + a.region_offsets[ext]);
  base[elem_off] = x[src];
}

struct KqKvPoolAppendArgs {
  int64_t region_offsets[16];
  int64_t extent_rows[16];
  int64_t extent_pages[16];
  int64_t x_strides[4];
  int64_t count_rows;
  int32_t batch_size;
  int32_t n_extents;
  int32_t table_rows;
  int32_t table_cols;
  int32_t row_slot;
  int32_t len_slot;
  int32_t heads;
  int32_t width;
  int32_t stream_page_rows;
  int32_t tokens_per_row;
};

template <typename T>
[[kernel]] void kq_kv_pool_append(
    device uint8_t* s0 [[buffer(0)]],
    device uint8_t* s1 [[buffer(1)]],
    device uint8_t* s2 [[buffer(2)]],
    device uint8_t* s3 [[buffer(3)]],
    device uint8_t* s4 [[buffer(4)]],
    device uint8_t* s5 [[buffer(5)]],
    device uint8_t* s6 [[buffer(6)]],
    device uint8_t* s7 [[buffer(7)]],
    device uint8_t* s8 [[buffer(8)]],
    device uint8_t* s9 [[buffer(9)]],
    device uint8_t* s10 [[buffer(10)]],
    device uint8_t* s11 [[buffer(11)]],
    device uint8_t* s12 [[buffer(12)]],
    device uint8_t* s13 [[buffer(13)]],
    device uint8_t* s14 [[buffer(14)]],
    device uint8_t* s15 [[buffer(15)]],
    const device int32_t* table [[buffer(16)]],
    const device int32_t* params [[buffer(17)]],
    const device T* x [[buffer(18)]],
    const constant KqKvPoolAppendArgs& a [[buffer(19)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int64_t d = int64_t(gid.x);
  const int64_t r = int64_t(gid.y);
  const int64_t bh = int64_t(gid.z);
  const int64_t b = bh / a.heads;
  const int64_t h = bh - b * a.heads;
  if (d >= a.width || r >= a.count_rows || b >= a.batch_size) {
    return;
  }
  const int32_t trow = params[a.row_slot + b];
  const int32_t start_tok = params[a.len_slot + b];
  if (trow < 0 || trow >= a.table_rows || start_tok < 0 ||
      (start_tok % a.tokens_per_row) != 0) {
    return;
  }
  const int64_t logical_row = int64_t(start_tok / a.tokens_per_row) + r;
  const int64_t page_idx = logical_row / a.stream_page_rows;
  const int64_t row_in_page = logical_row - page_idx * a.stream_page_rows;
  if (page_idx < 0 || page_idx >= a.table_cols) {
    return;
  }
  const int32_t pid = table[int64_t(trow) * a.table_cols + page_idx];
  if (pid < 0) {
    return;
  }
  const int32_t ext = pid >> 20;
  const int32_t slot = pid & 0xFFFFF;
  if (ext < 0 || ext >= a.n_extents || slot < 0 ||
      int64_t(slot) >= a.extent_pages[ext]) {
    return;
  }
  device uint8_t* slabs[16] = {
      s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15};
  const int64_t src = b * a.x_strides[0] + h * a.x_strides[1] +
      r * a.x_strides[2] + d * a.x_strides[3];
  const int64_t phys_row = int64_t(slot) * a.stream_page_rows + row_in_page;
  const int64_t elem_off = (h * a.extent_rows[ext] + phys_row) * a.width + d;
  device T* base =
      reinterpret_cast<device T*>(slabs[ext] + a.region_offsets[ext]);
  base[elem_off] = x[src];
}

struct KqKvPoolCopyArgs {
  int64_t region_offsets[16];
  int64_t extent_rows[16];
  int64_t extent_pages[16];
  int64_t row_bytes;
  int32_t n_extents;
  int32_t n_ops;
  int32_t heads;
  int32_t unit_bytes;
  int32_t stream_page_rows;
  int32_t tokens_per_row;
  int32_t fill_mode;
  int32_t _pad;
};

[[kernel]] void kq_kv_pool_copy_rows(
    device uint8_t* s0 [[buffer(0)]],
    device uint8_t* s1 [[buffer(1)]],
    device uint8_t* s2 [[buffer(2)]],
    device uint8_t* s3 [[buffer(3)]],
    device uint8_t* s4 [[buffer(4)]],
    device uint8_t* s5 [[buffer(5)]],
    device uint8_t* s6 [[buffer(6)]],
    device uint8_t* s7 [[buffer(7)]],
    device uint8_t* s8 [[buffer(8)]],
    device uint8_t* s9 [[buffer(9)]],
    device uint8_t* s10 [[buffer(10)]],
    device uint8_t* s11 [[buffer(11)]],
    device uint8_t* s12 [[buffer(12)]],
    device uint8_t* s13 [[buffer(13)]],
    device uint8_t* s14 [[buffer(14)]],
    device uint8_t* s15 [[buffer(15)]],
    const device int32_t* ops [[buffer(16)]],
    const constant KqKvPoolCopyArgs& a [[buffer(17)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int64_t unit_idx = int64_t(gid.x);
  const int64_t hr = int64_t(gid.y);
  const int64_t op_idx = int64_t(gid.z);
  const int64_t n_units = a.row_bytes / a.unit_bytes;
  if (unit_idx >= n_units || hr >= int64_t(a.heads) * a.stream_page_rows ||
      op_idx >= a.n_ops) {
    return;
  }
  const int64_t h = hr / a.stream_page_rows;
  const int64_t r_in_page = hr - h * a.stream_page_rows;
  const int64_t byte_in_row = unit_idx * a.unit_bytes;
  device uint8_t* slabs[16] = {
      s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15};

  if (a.fill_mode == 0) {
    const int32_t src_pid = ops[op_idx * 3 + 0];
    const int32_t dst_pid = ops[op_idx * 3 + 1];
    const int32_t tok_rows = ops[op_idx * 3 + 2];
    if (src_pid < 0 || dst_pid < 0 || src_pid == dst_pid || tok_rows <= 0) {
      return;
    }
    int64_t s_rows =
        (int64_t(tok_rows) + a.tokens_per_row - 1) / a.tokens_per_row;
    if (s_rows > a.stream_page_rows) {
      s_rows = a.stream_page_rows;
    }
    if (r_in_page >= s_rows) {
      return;
    }
    const int32_t se = src_pid >> 20;
    const int32_t ss = src_pid & 0xFFFFF;
    const int32_t de = dst_pid >> 20;
    const int32_t ds = dst_pid & 0xFFFFF;
    if (se < 0 || se >= a.n_extents || de < 0 || de >= a.n_extents || ss < 0 ||
        int64_t(ss) >= a.extent_pages[se] || ds < 0 ||
        int64_t(ds) >= a.extent_pages[de]) {
      return;
    }
    const int64_t src_row = int64_t(ss) * a.stream_page_rows + r_in_page;
    const int64_t dst_row = int64_t(ds) * a.stream_page_rows + r_in_page;
    const int64_t src_off = a.region_offsets[se] +
        (h * a.extent_rows[se] + src_row) * a.row_bytes + byte_in_row;
    const int64_t dst_off = a.region_offsets[de] +
        (h * a.extent_rows[de] + dst_row) * a.row_bytes + byte_in_row;
    if (a.unit_bytes == 4) {
      *reinterpret_cast<device uint32_t*>(slabs[de] + dst_off) =
          *reinterpret_cast<const device uint32_t*>(slabs[se] + src_off);
    } else {
      slabs[de][dst_off] = slabs[se][src_off];
    }
  } else {
    const int32_t pid = ops[op_idx * 3 + 0];
    const int32_t first_tok = ops[op_idx * 3 + 1];
    const int32_t tok_rows = ops[op_idx * 3 + 2];
    if (pid < 0 || first_tok < 0 || tok_rows <= 0) {
      return;
    }
    const int64_t r0 =
        (int64_t(first_tok) + a.tokens_per_row - 1) / a.tokens_per_row;
    int64_t r1 = (int64_t(first_tok) + int64_t(tok_rows)) / a.tokens_per_row;
    if (r1 > a.stream_page_rows) {
      r1 = a.stream_page_rows;
    }
    if (r_in_page < r0 || r_in_page >= r1) {
      return;
    }
    const int32_t pe = pid >> 20;
    const int32_t ps = pid & 0xFFFFF;
    if (pe < 0 || pe >= a.n_extents || ps < 0 ||
        int64_t(ps) >= a.extent_pages[pe]) {
      return;
    }
    const int64_t dst_row = int64_t(ps) * a.stream_page_rows + r_in_page;
    const int64_t dst_off = a.region_offsets[pe] +
        (h * a.extent_rows[pe] + dst_row) * a.row_bytes + byte_in_row;
    if (a.unit_bytes == 4) {
      *reinterpret_cast<device uint32_t*>(slabs[pe] + dst_off) = 0xFFFFFFFFu;
    } else {
      slabs[pe][dst_off] = 0xFFu;
    }
  }
}
