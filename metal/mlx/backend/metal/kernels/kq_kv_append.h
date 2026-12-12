// KV cache append: writes x [B, H, n, D] (any strides) into rows
// [offset, offset + n) of axis 2 of a row-major [B, H, cap, D] buffer that
// the output shares with the cache. One thread per element of x.

struct KqKvAppendArgs {
  int shape[4];
  int64_t strides[4];
  int64_t cap;
  int64_t offset;
  int64_t size;
};

template <typename T>
[[kernel]] void kq_kv_append(
    const device T* x [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant KqKvAppendArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.size) {
    return;
  }
  const int64_t D = a.shape[3];
  const int64_t n = a.shape[2];
  const int64_t H = a.shape[1];
  int64_t rem = gid;
  const int64_t d = rem % D;
  rem /= D;
  const int64_t t = rem % n;
  rem /= n;
  const int64_t h = rem % H;
  const int64_t b = rem / H;
  const int64_t src =
      b * a.strides[0] + h * a.strides[1] + t * a.strides[2] + d * a.strides[3];
  out[((b * H + h) * a.cap + a.offset + t) * D + d] = x[src];
}

// Batched KV append: writes up to 16 rows of x [B, H, n, D] starting at b0
// into independent [1, H, cap[j], D] buffers at offset[j] in one dispatch.
struct KqKvAppendBatchArgs {
  int B_chunk;
  int b0;
  int H;
  int n;
  int D;
  int64_t strides[4];
  int64_t cap[16];
  int64_t offset[16];
  int64_t size;
};

template <typename T>
[[kernel]] void kq_kv_append_batch(
    const device T* x [[buffer(0)]],
    const constant KqKvAppendBatchArgs& a [[buffer(1)]],
    device T* o0 [[buffer(2)]],
    device T* o1 [[buffer(3)]],
    device T* o2 [[buffer(4)]],
    device T* o3 [[buffer(5)]],
    device T* o4 [[buffer(6)]],
    device T* o5 [[buffer(7)]],
    device T* o6 [[buffer(8)]],
    device T* o7 [[buffer(9)]],
    device T* o8 [[buffer(10)]],
    device T* o9 [[buffer(11)]],
    device T* o10 [[buffer(12)]],
    device T* o11 [[buffer(13)]],
    device T* o12 [[buffer(14)]],
    device T* o13 [[buffer(15)]],
    device T* o14 [[buffer(16)]],
    device T* o15 [[buffer(17)]],
    uint gid [[thread_position_in_grid]]) {
  if (int64_t(gid) >= a.size) {
    return;
  }
  device T* outs[16] = {
      o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15};
  const int64_t D = a.D;
  const int64_t n = a.n;
  const int64_t H = a.H;
  int64_t rem = gid;
  const int64_t d = rem % D;
  rem /= D;
  const int64_t t = rem % n;
  rem /= n;
  const int64_t h = rem % H;
  const int64_t bi = rem / H;
  const int64_t b = a.b0 + bi;
  const int64_t src =
      b * a.strides[0] + h * a.strides[1] + t * a.strides[2] + d * a.strides[3];
  outs[bi][(h * a.cap[bi] + a.offset[bi] + t) * D + d] = x[src];
}

// In-place slot scatter write: copies row m of row-contiguous x [M, ...] into
// row slots[m] of row-contiguous out [Cap, ...] (shared buffer with pool).
struct KqSlotWriteArgs {
  int64_t M;
  int64_t cap;
  int64_t row_units;
};

template <typename T>
[[kernel]] void kq_slot_write(
    const device T* x [[buffer(0)]],
    const device int32_t* slots [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant KqSlotWriteArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int64_t idx = int64_t(gid);
  const int64_t total = a.M * a.row_units;
  if (idx >= total) {
    return;
  }
  const int64_t m = idx / a.row_units;
  const int64_t u = idx - m * a.row_units;
  const int64_t s = int64_t(slots[m]);
  if (s >= 0 && s < a.cap) {
    out[s * a.row_units + u] = x[idx];
  }
}
