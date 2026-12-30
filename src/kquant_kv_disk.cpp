// Direct host-to-slab POSIX disk I/O for paged KV pools and sidecar snapshots.
// Writes and reads packed PageRecord frames and atomic sidecar files through
// 16 KiB-aligned 4 MiB strip buffers with Castagnoli CRC32C verification.
// Pure C++ host code with no Metal dependency (POSIX + GCD on Apple, threads
// on Linux).

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#include "kquant.h"
#include "kquant_internal.h"
#include "kquant_kv_pool_common.h"

#include "mlx/allocator.h"
#include "mlx/dtype.h"

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

constexpr int64_t kMinAlignBytes = 4096;
constexpr int64_t kDefaultAlignBytes = 16384;
constexpr int64_t kMaxAlignBytes = 64 * 1024 * 1024;
constexpr size_t kStripBytes = 4 * 1024 * 1024;
constexpr int64_t kPageFooterBytes = 64;
constexpr uint64_t kSidecarHeaderBytes = 64;
constexpr uint64_t kSidecarTensorAlign = 64;
constexpr uint64_t kSidecarDescBytes = 96;
constexpr uint64_t kSidecarTrailerBytes = 64;
constexpr int kMaxWorkerThreads = 64;

constexpr int kErrCrcMismatch = -1;
constexpr int kErrShortOrCorrupt = -2;

bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return true;
  }
  out = a + b;
  return false;
}

bool align_up_i64(int64_t val, int64_t align, int64_t& out) {
  if (val < 0 || align <= 0 || (align & (align - 1)) != 0) {
    return true;
  }
  const int64_t mask = align - 1;
  if (val > std::numeric_limits<int64_t>::max() - mask) {
    return true;
  }
  out = (val + mask) & ~mask;
  return false;
}

bool align_up_u64(uint64_t val, uint64_t align, uint64_t& out) {
  if (align == 0 || (align & (align - 1)) != 0) {
    return true;
  }
  const uint64_t mask = align - 1;
  if (val > std::numeric_limits<uint64_t>::max() - mask) {
    return true;
  }
  out = (val + mask) & ~mask;
  return false;
}

void write_le16(uint8_t* dst, uint16_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_le32(uint8_t* dst, uint32_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_le64(uint8_t* dst, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
  }
}

uint32_t read_le32(const uint8_t* src) {
  return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
      (static_cast<uint32_t>(src[2]) << 16) |
      (static_cast<uint32_t>(src[3]) << 24);
}

uint64_t read_le64(const uint8_t* src) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(src[i]) << (i * 8);
  }
  return v;
}

// Slice-by-8 Castagnoli CRC32C fallback for platforms without ARM CRC32.
struct Crc32cTables {
  uint32_t t[8][256];
  Crc32cTables() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
      }
      t[0][i] = c;
    }
    for (int s = 1; s < 8; ++s) {
      for (uint32_t i = 0; i < 256; ++i) {
        const uint32_t prev = t[s - 1][i];
        t[s][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
      }
    }
  }
};

const Crc32cTables& crc32c_tables() {
  static const Crc32cTables tables;
  return tables;
}

uint32_t crc32c_sw_update(uint32_t crc, const uint8_t* p, size_t len) {
  const auto& tab = crc32c_tables();
#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  while (len >= 8) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 4);
    crc ^= lo;
    crc = tab.t[7][crc & 0xFFu] ^ tab.t[6][(crc >> 8) & 0xFFu] ^
        tab.t[5][(crc >> 16) & 0xFFu] ^ tab.t[4][(crc >> 24) & 0xFFu] ^
        tab.t[3][hi & 0xFFu] ^ tab.t[2][(hi >> 8) & 0xFFu] ^
        tab.t[1][(hi >> 16) & 0xFFu] ^ tab.t[0][(hi >> 24) & 0xFFu];
    p += 8;
    len -= 8;
  }
#endif
  while (len > 0) {
    crc = (crc >> 8) ^ tab.t[0][(crc ^ *p++) & 0xFFu];
    --len;
  }
  return crc;
}

uint32_t
crc32c_update(uint32_t crc, const uint8_t* p, size_t len, bool force_sw) {
#if defined(__ARM_FEATURE_CRC32)
  if (!force_sw) {
    while (len >= 8) {
      uint64_t v = 0;
      std::memcpy(&v, p, 8);
      crc = __crc32cd(crc, v);
      p += 8;
      len -= 8;
    }
    if (len >= 4) {
      uint32_t v = 0;
      std::memcpy(&v, p, 4);
      crc = __crc32cw(crc, v);
      p += 4;
      len -= 4;
    }
    if (len >= 2) {
      uint16_t v = 0;
      std::memcpy(&v, p, 2);
      crc = __crc32ch(crc, v);
      p += 2;
      len -= 2;
    }
    if (len >= 1) {
      crc = __crc32cb(crc, *p);
    }
    return crc;
  }
#else
  (void)force_sw;
#endif
  return crc32c_sw_update(crc, p, len);
}

uint32_t crc32c_finish(uint32_t crc) {
  return crc ^ 0xFFFFFFFFu;
}

struct AlignedBuffer {
  uint8_t* data{nullptr};
  size_t size{0};

  AlignedBuffer() = default;
  AlignedBuffer(size_t alignment, size_t nbytes) {
    void* mem = nullptr;
    if (::posix_memalign(&mem, alignment, nbytes) != 0 || mem == nullptr) {
      throw std::runtime_error(
          "[mlx_kquant.kv_disk] failed to allocate " + std::to_string(nbytes) +
          "-byte aligned bounce buffer.");
    }
    data = static_cast<uint8_t*>(mem);
    size = nbytes;
  }
  ~AlignedBuffer() {
    std::free(data);
  }
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;
};

[[maybe_unused]] inline std::string
strerror_result(int rc, const char* buf, int err) {
  return (rc == 0 && buf[0] != '\0') ? std::string(buf)
                                     : ("errno " + std::to_string(err));
}

[[maybe_unused]] inline std::string
strerror_result(const char* msg, const char*, int err) {
  return (msg != nullptr && msg[0] != '\0') ? std::string(msg)
                                            : ("errno " + std::to_string(err));
}

std::string errno_message(int err) {
  if (err == kErrShortOrCorrupt) {
    return "short I/O transfer";
  }
  char buf[128];
  buf[0] = '\0';
  return strerror_result(::strerror_r(err, buf, sizeof(buf)), buf, err);
}

bool pwrite_all(
    int fd,
    const uint8_t* src,
    size_t len,
    int64_t off,
    int& out_err) {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pwrite(
        fd,
        src + done,
        len - done,
        static_cast<off_t>(off + static_cast<int64_t>(done)));
    if (n > 0) {
      done += static_cast<size_t>(n);
    } else if (n == 0) {
      out_err = kErrShortOrCorrupt;
      return false;
    } else {
      if (errno == EINTR) {
        continue;
      }
      out_err = errno;
      return false;
    }
  }
  return true;
}

bool pread_exact(int fd, uint8_t* dst, size_t len, int64_t off, int& out_err) {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(
        fd,
        dst + done,
        len - done,
        static_cast<off_t>(off + static_cast<int64_t>(done)));
    if (n > 0) {
      done += static_cast<size_t>(n);
    } else if (n == 0) {
      out_err = kErrShortOrCorrupt;
      return false;
    } else {
      if (errno == EINTR) {
        continue;
      }
      out_err = errno;
      return false;
    }
  }
  return true;
}

struct StripWriter {
  int fd;
  uint8_t* buf;
  size_t cap;
  uint64_t align;
  size_t pos{0};
  int64_t start_off;
  int64_t file_pos;
  int err{0};
  bool track_crc{false};
  bool sw_crc{false};
  uint32_t crc_state{0xFFFFFFFFu};

  StripWriter(
      int fd_,
      uint8_t* buf_,
      size_t cap_,
      uint64_t align_,
      int64_t start_off_,
      bool track_crc_,
      bool sw_crc_)
      : fd(fd_),
        buf(buf_),
        cap(cap_),
        align(align_),
        start_off(start_off_),
        file_pos(start_off_),
        track_crc(track_crc_),
        sw_crc(sw_crc_) {}

  bool append(
      const uint8_t* src,
      size_t n,
      bool include_in_crc = true,
      uint32_t* extra_crc = nullptr) {
    if (err != 0) {
      return false;
    }
    while (n > 0) {
      const size_t take = std::min(n, cap - pos);
      std::memcpy(buf + pos, src, take);
      if (track_crc && include_in_crc) {
        crc_state = crc32c_update(crc_state, buf + pos, take, sw_crc);
      }
      if (extra_crc != nullptr) {
        *extra_crc = crc32c_update(*extra_crc, buf + pos, take, sw_crc);
      }
      pos += take;
      src += take;
      n -= take;
      if (pos == cap) {
        if (!pwrite_all(fd, buf, cap, file_pos, err)) {
          return false;
        }
        file_pos += static_cast<int64_t>(cap);
        pos = 0;
      }
    }
    return true;
  }

  bool append_zeros(size_t n, bool include_in_crc = true) {
    if (err != 0) {
      return false;
    }
    static constexpr uint8_t kZeros[64] = {};
    while (n > 0) {
      const size_t take = std::min(n, sizeof(kZeros));
      if (!append(kZeros, take, include_in_crc)) {
        return false;
      }
      n -= take;
    }
    return true;
  }

  bool finish_padded() {
    if (err != 0) {
      return false;
    }
    const uint64_t written = static_cast<uint64_t>(file_pos - start_off) + pos;
    const uint64_t rem = written & (align - 1);
    const uint64_t pad_needed = rem == 0 ? 0 : (align - rem);
    if (pos == 0 && pad_needed == 0) {
      return true;
    }
    uint64_t pad_left = pad_needed;
    if (pos > 0) {
      const size_t fill =
          static_cast<size_t>(std::min<uint64_t>(pad_left, cap - pos));
      if (fill > 0) {
        std::memset(buf + pos, 0, fill);
        pos += fill;
        pad_left -= fill;
      }
      if (!pwrite_all(fd, buf, pos, file_pos, err)) {
        return false;
      }
      file_pos += static_cast<int64_t>(pos);
      pos = 0;
    }
    if (pad_left > 0) {
      const size_t zero_chunk =
          static_cast<size_t>(std::min<uint64_t>(pad_left, cap));
      std::memset(buf, 0, zero_chunk);
      while (pad_left > 0) {
        const size_t chunk =
            static_cast<size_t>(std::min<uint64_t>(pad_left, cap));
        if (!pwrite_all(fd, buf, chunk, file_pos, err)) {
          return false;
        }
        file_pos += static_cast<int64_t>(chunk);
        pad_left -= chunk;
      }
    }
    return true;
  }
};

struct StripReader {
  int fd;
  uint8_t* buf;
  size_t cap;
  int64_t file_pos;
  int64_t remaining_disk;
  size_t pos{0};
  size_t avail{0};
  int err{0};
  bool sw_crc{false};

  StripReader(
      int fd_,
      uint8_t* buf_,
      size_t cap_,
      int64_t start_off,
      int64_t disk_bytes,
      bool sw_crc_)
      : fd(fd_),
        buf(buf_),
        cap(cap_),
        file_pos(start_off),
        remaining_disk(disk_bytes),
        sw_crc(sw_crc_) {}

  bool refill() {
    if (err != 0 || remaining_disk <= 0) {
      if (err == 0) {
        err = kErrShortOrCorrupt;
      }
      return false;
    }
    const size_t want = static_cast<size_t>(
        std::min<int64_t>(remaining_disk, static_cast<int64_t>(cap)));
    if (!pread_exact(fd, buf, want, file_pos, err)) {
      return false;
    }
    file_pos += static_cast<int64_t>(want);
    remaining_disk -= static_cast<int64_t>(want);
    pos = 0;
    avail = want;
    return true;
  }

  bool read_into(uint8_t* dst, size_t n, uint32_t* crc_state) {
    while (n > 0) {
      if (pos == avail) {
        if (!refill()) {
          return false;
        }
      }
      const size_t take = std::min(n, avail - pos);
      const uint8_t* src = buf + pos;
      if (crc_state != nullptr) {
        *crc_state = crc32c_update(*crc_state, src, take, sw_crc);
      }
      std::memcpy(dst, src, take);
      dst += take;
      pos += take;
      n -= take;
    }
    return true;
  }

  bool drain_padding() {
    while (remaining_disk > 0) {
      if (!refill()) {
        return false;
      }
    }
    return true;
  }
};

void validate_align_bytes(int64_t align_bytes, const std::string& op) {
  if (align_bytes < kMinAlignBytes || align_bytes > kMaxAlignBytes ||
      (align_bytes & (align_bytes - 1)) != 0) {
    throw std::invalid_argument(
        op + " align_bytes must be a power of 2 in [" +
        std::to_string(kMinAlignBytes) + ", " + std::to_string(kMaxAlignBytes) +
        "], got " + std::to_string(align_bytes) + ".");
  }
}

void validate_num_threads(int num_threads, const std::string& op) {
  if (num_threads <= 0) {
    throw std::invalid_argument(
        op + " num_threads must be positive, got " +
        std::to_string(num_threads) + ".");
  }
}

void validate_evaluated_array(
    const mx::array& arr,
    bool allow_zero_size,
    const std::string& what) {
  if (arr.status() != mx::array::Status::available) {
    throw std::invalid_argument(
        what + " must be evaluated and available (call mx.eval first).");
  }
  if (arr.nbytes() > 0 || !allow_zero_size) {
    if (!arr.flags().row_contiguous) {
      throw std::invalid_argument(what + " must be row-contiguous.");
    }
    if (arr.data_shared_ptr() == nullptr || arr.buffer().ptr() == nullptr ||
        arr.buffer().raw_ptr() == nullptr || arr.data<uint8_t>() == nullptr) {
      throw std::invalid_argument(what + " has a null backing data buffer.");
    }
  }
}

struct ValidatedItem {
  int fd;
  int32_t eid;
  int32_t slot;
  int valid_rows;
  int64_t file_offset;
  int64_t payload_bytes;
  int64_t disk_bytes;
  uint32_t expected_crc;
};

struct ValidatedPool {
  size_t n_layers{0};
  size_t n_extents{0};
  std::vector<std::vector<uint8_t*>> slab_ptrs;
};

ValidatedPool validate_pool_slabs(
    const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<int64_t>>& layer_region_offsets,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    bool check_disjoint_slabs,
    const std::string& op) {
  const size_t n_layers = layer_slabs.size();
  if (n_layers == 0) {
    throw std::invalid_argument(op + " layer_slabs must be non-empty.");
  }
  const size_t n_extents = extent_pages.size();
  if (n_extents == 0 || n_extents > kKVPoolMaxExtents) {
    throw std::invalid_argument(
        op + " extent_pages must contain 1 to 16 extents, got " +
        std::to_string(n_extents) + ".");
  }
  if (layer_region_offsets.size() != n_layers) {
    throw std::invalid_argument(
        op + " layer_region_offsets length must match layer_slabs length.");
  }
  if (layer_streams.size() != n_layers) {
    throw std::invalid_argument(
        op + " layer_streams length must match layer_slabs length.");
  }
  for (size_t e = 0; e < n_extents; ++e) {
    if (extent_pages[e] < 0 || extent_pages[e] > kKVPoolMaxExtentPages) {
      throw std::invalid_argument(
          op + " extent_pages[" + std::to_string(e) +
          "] must be in [0, 1048576].");
    }
  }

  ValidatedPool vp;
  vp.n_layers = n_layers;
  vp.n_extents = n_extents;
  vp.slab_ptrs.resize(n_layers, std::vector<uint8_t*>(n_extents, nullptr));

  struct AddrSpan {
    uintptr_t start;
    uintptr_t end;
  };
  std::vector<AddrSpan> slab_spans;
  if (check_disjoint_slabs) {
    slab_spans.reserve(n_layers * n_extents);
  }

  for (size_t li = 0; li < n_layers; ++li) {
    if (layer_slabs[li].size() != n_extents) {
      throw std::invalid_argument(
          op + " layer_slabs[" + std::to_string(li) +
          "] length must match extent_pages length.");
    }
    const size_t n_streams = layer_streams[li].size();
    if (n_streams == 0) {
      throw std::invalid_argument(
          op + " layer_streams[" + std::to_string(li) + "] must be non-empty.");
    }
    if (layer_region_offsets[li].size() != n_extents * n_streams) {
      throw std::invalid_argument(
          op + " layer_region_offsets[" + std::to_string(li) +
          "] length must equal len(extent_pages) * len(layer_streams[li]).");
    }
    for (size_t si = 0; si < n_streams; ++si) {
      validate_kv_stream(layer_streams[li][si], pool_page_rows, op);
    }
    for (size_t e = 0; e < n_extents; ++e) {
      const bool has_slab = layer_slabs[li][e].has_value();
      if (extent_pages[e] == 0) {
        if (has_slab) {
          throw std::invalid_argument(
              op + " extent " + std::to_string(e) +
              " has 0 pages so layer_slabs must be None.");
        }
        for (size_t si = 0; si < n_streams; ++si) {
          if (layer_region_offsets[li][e * n_streams + si] < 0) {
            throw std::invalid_argument(
                op + " region_offset must be non-negative.");
          }
        }
        continue;
      }
      if (!has_slab) {
        throw std::invalid_argument(
            op + " extent " + std::to_string(e) +
            " has positive extent_pages but layer_slabs[" + std::to_string(li) +
            "][" + std::to_string(e) + "] is None.");
      }
      const auto& sl = *layer_slabs[li][e];
      validate_evaluated_array(sl, /*allow_zero_size=*/false, op + " slab");
      const int64_t slab_bytes = static_cast<int64_t>(sl.nbytes());
      std::vector<std::pair<int64_t, int64_t>> stream_spans;
      stream_spans.reserve(n_streams);
      for (size_t si = 0; si < n_streams; ++si) {
        const auto& st = layer_streams[li][si];
        const int64_t item = static_cast<int64_t>(mx::size_of(st.dtype));
        const int64_t roff = layer_region_offsets[li][e * n_streams + si];
        if (roff < 0) {
          throw std::invalid_argument(
              op + " region_offset must be non-negative.");
        }
        if (roff % item != 0) {
          throw std::invalid_argument(
              op + " region_offset must be aligned to stream itemsize.");
        }
        if (sl.offset() % item != 0) {
          throw std::invalid_argument(
              op + " slab byte offset must be aligned to stream itemsize.");
        }
        const int64_t rbytes =
            stream_region_bytes(extent_pages[e], pool_page_rows, st, op);
        int64_t end_bytes = 0;
        if (add_overflow_i64(roff, rbytes, end_bytes)) {
          throw std::invalid_argument(
              op + " region_offset + stream region overflows int64.");
        }
        if (end_bytes > slab_bytes) {
          throw std::invalid_argument(
              op + " stream region exceeds slab byte length.");
        }
        stream_spans.emplace_back(roff, end_bytes);
      }
      if (stream_spans.size() > 1) {
        std::sort(stream_spans.begin(), stream_spans.end());
        for (size_t si = 1; si < stream_spans.size(); ++si) {
          if (stream_spans[si].first < stream_spans[si - 1].second) {
            throw std::invalid_argument(
                op + " overlapping stream regions within slab.");
          }
        }
      }
      uint8_t* ptr = const_cast<uint8_t*>(sl.data<uint8_t>());
      if (check_disjoint_slabs) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
        const size_t ubytes = sl.nbytes();
        if (base > std::numeric_limits<uintptr_t>::max() - ubytes) {
          throw std::invalid_argument(op + " slab address range overflows.");
        }
        slab_spans.push_back({base, base + ubytes});
      }
      vp.slab_ptrs[li][e] = ptr;
    }
  }

  if (check_disjoint_slabs && slab_spans.size() > 1) {
    std::sort(
        slab_spans.begin(),
        slab_spans.end(),
        [](const AddrSpan& a, const AddrSpan& b) {
          if (a.start != b.start) {
            return a.start < b.start;
          }
          return a.end < b.end;
        });
    for (size_t i = 1; i < slab_spans.size(); ++i) {
      if (slab_spans[i].start < slab_spans[i - 1].end) {
        throw std::invalid_argument(
            op +
            " overlapping destination slab memory across layers or extents.");
      }
    }
  }
  return vp;
}

std::vector<ValidatedItem> validate_page_items(
    const std::vector<KVPageIOItem>& items,
    const std::vector<std::array<uint8_t, 16>>& hashes,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    int64_t align_bytes,
    bool is_write,
    const std::string& op) {
  if (hashes.size() != items.size()) {
    throw std::invalid_argument(
        op + (is_write ? " page_hashes" : " expected_page_hashes") +
        " length must match items length.");
  }

  const size_t n_items = items.size();
  const size_t n_extents = extent_pages.size();
  std::vector<ValidatedItem> out;
  out.reserve(n_items);

  std::unordered_set<int32_t> seen_dst_pids;
  if (!is_write) {
    seen_dst_pids.reserve(n_items);
  }

  struct WriteRange {
    int fd;
    int64_t start;
    int64_t end;
  };
  std::vector<WriteRange> write_ranges;
  if (is_write) {
    write_ranges.reserve(n_items);
  }

  for (size_t i = 0; i < n_items; ++i) {
    const auto& it = items[i];
    if (it.fd < 0) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) + "].fd must be non-negative.");
    }
    if (it.valid_rows < 1 || it.valid_rows > pool_page_rows) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) +
          "].valid_rows must be in [1, pool_page_rows].");
    }
    if (it.page_id < 0 || it.page_id > std::numeric_limits<int32_t>::max()) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) + "].page_id is out of range.");
    }
    const int32_t pid = static_cast<int32_t>(it.page_id);
    const int32_t eid = pid >> kKVPoolSlotBits;
    const int32_t slot = pid & kKVPoolSlotMask;
    if (eid < 0 || static_cast<size_t>(eid) >= n_extents) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) + "] extent " +
          std::to_string(eid) + " is out of bounds.");
    }
    if (extent_pages[eid] == 0) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) + "] references None extent hole " +
          std::to_string(eid) + ".");
    }
    if (slot < 0 || static_cast<int64_t>(slot) >= extent_pages[eid]) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) + "] slot " + std::to_string(slot) +
          " exceeds extent_pages[" + std::to_string(eid) + "].");
    }
    if (!is_write && !seen_dst_pids.insert(pid).second) {
      throw std::invalid_argument(
          op + " duplicate destination page_id " + std::to_string(pid) +
          " across items.");
    }

    int64_t payload_bytes = 0;
    for (const auto& streams : layer_streams) {
      for (const auto& st : streams) {
        if (it.valid_rows % st.tokens_per_row != 0) {
          throw std::invalid_argument(
              op + " item[" + std::to_string(i) +
              "].valid_rows must be divisible by every stream.tokens_per_row.");
        }
        const int64_t srows = it.valid_rows / st.tokens_per_row;
        int64_t rb = 0;
        int64_t hb = 0;
        int64_t sb = 0;
        if (mul_overflow_i64(
                st.width, static_cast<int64_t>(mx::size_of(st.dtype)), rb) ||
            mul_overflow_i64(srows, rb, hb) ||
            mul_overflow_i64(st.heads, hb, sb) ||
            add_overflow_i64(payload_bytes, sb, payload_bytes)) {
          throw std::invalid_argument(
              op + " page payload byte size overflows int64.");
        }
      }
    }
    if (payload_bytes >
        static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument(
          op + " page payload byte size exceeds uint32 footer limit.");
    }

    int64_t raw_total = 0;
    int64_t disk_bytes = 0;
    if (add_overflow_i64(payload_bytes, kPageFooterBytes, raw_total) ||
        align_up_i64(raw_total, align_bytes, disk_bytes)) {
      throw std::invalid_argument(op + " page disk_bytes overflows int64.");
    }

    if (it.file_offset < 0) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) +
          "].file_offset must be non-negative.");
    }
    if ((it.file_offset % align_bytes) != 0) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) +
          "].file_offset must be a multiple of align_bytes.");
    }
    int64_t end_off = 0;
    if (add_overflow_i64(it.file_offset, disk_bytes, end_off) ||
        end_off > static_cast<int64_t>(std::numeric_limits<off_t>::max())) {
      throw std::invalid_argument(
          op + " item[" + std::to_string(i) +
          "] file_offset + disk_bytes overflows offset range.");
    }

    if (is_write) {
      write_ranges.push_back({it.fd, it.file_offset, end_off});
    }
    out.push_back({
        it.fd,
        eid,
        slot,
        it.valid_rows,
        it.file_offset,
        payload_bytes,
        disk_bytes,
        it.expected_crc,
    });
  }

  if (is_write && write_ranges.size() > 1) {
    std::sort(
        write_ranges.begin(),
        write_ranges.end(),
        [](const WriteRange& a, const WriteRange& b) {
          if (a.fd != b.fd) {
            return a.fd < b.fd;
          }
          if (a.start != b.start) {
            return a.start < b.start;
          }
          return a.end < b.end;
        });
    for (size_t i = 1; i < write_ranges.size(); ++i) {
      if (write_ranges[i].fd == write_ranges[i - 1].fd &&
          write_ranges[i].start < write_ranges[i - 1].end) {
        throw std::invalid_argument(
            op +
            " overlapping output (fd, [file_offset, end)) ranges across "
            "items.");
      }
    }
  }

  return out;
}

template <typename WorkerFn>
void run_parallel_workers(size_t n_workers, WorkerFn&& fn) {
  if (n_workers <= 1) {
    fn(0);
    return;
  }
#ifdef __APPLE__
  struct Ctx {
    WorkerFn* fn;
  };
  Ctx ctx{&fn};
  dispatch_apply_f(
      n_workers,
      dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
      &ctx,
      [](void* raw, size_t wid) { (*static_cast<Ctx*>(raw)->fn)(wid); });
#else
  struct ThreadGroup {
    std::vector<std::thread> threads;
    ~ThreadGroup() {
      for (auto& t : threads) {
        if (t.joinable()) {
          t.join();
        }
      }
    }
  };
  ThreadGroup group;
  group.threads.reserve(n_workers - 1);
  for (size_t w = 1; w < n_workers; ++w) {
    try {
      group.threads.emplace_back([&fn, w]() { fn(w); });
    } catch (const std::system_error&) {
      break;
    }
  }
  fn(0);
#endif
}

std::vector<std::unique_ptr<void, decltype(&std::free)>>
allocate_worker_strips(size_t max_workers, size_t alignment, size_t strip_cap) {
  std::vector<std::unique_ptr<void, decltype(&std::free)>> strips;
  strips.reserve(max_workers);
  for (size_t w = 0; w < max_workers; ++w) {
    void* mem = nullptr;
    if (::posix_memalign(&mem, alignment, strip_cap) != 0 || mem == nullptr) {
      break;
    }
    strips.emplace_back(mem, &std::free);
  }
  return strips;
}

} // namespace

uint32_t
crc32c_impl(const uint8_t* data, size_t len, uint32_t init, bool sw_crc) {
  if (len == 0) {
    return init;
  }
  const uint32_t state = init ^ 0xFFFFFFFFu;
  return crc32c_finish(crc32c_update(state, data, len, sw_crc));
}

uint32_t crc32c(const uint8_t* data, size_t len, uint32_t init) {
  const bool sw_crc = (kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
  return crc32c_impl(data, len, init, sw_crc);
}

KVPageIOResult kv_pool_pwrite_pages_impl(
    const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<int64_t>>& layer_region_offsets,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    const std::vector<KVPageIOItem>& items,
    const std::vector<std::array<uint8_t, 16>>& page_hashes,
    const std::array<uint8_t, 16>& layout_sig_hash,
    int64_t align_bytes,
    int num_threads,
    bool sw_crc) {
  const std::string op = "[mlx_kquant.kv_pool_pwrite_pages]";
  validate_align_bytes(align_bytes, op);
  validate_num_threads(num_threads, op);
  const ValidatedPool vp = validate_pool_slabs(
      layer_slabs,
      extent_pages,
      layer_region_offsets,
      layer_streams,
      pool_page_rows,
      /*check_disjoint_slabs=*/false,
      op);
  const std::vector<ValidatedItem> vitems = validate_page_items(
      items,
      page_hashes,
      extent_pages,
      layer_streams,
      pool_page_rows,
      align_bytes,
      /*is_write=*/true,
      op);

  KVPageIOResult res;
  const size_t n_items = vitems.size();
  if (n_items == 0) {
    return res;
  }

  const size_t strip_cap = kStripBytes;
  const size_t buf_align = static_cast<size_t>(kDefaultAlignBytes);
  const size_t max_workers = std::min<size_t>(
      static_cast<size_t>(std::min(num_threads, kMaxWorkerThreads)), n_items);
  auto strips = allocate_worker_strips(max_workers, buf_align, strip_cap);
  if (strips.empty()) {
    res.crc32c.assign(n_items, 0u);
    res.failed_idx.reserve(n_items);
    res.failed_errno.assign(n_items, ENOMEM);
    for (size_t i = 0; i < n_items; ++i) {
      res.failed_idx.push_back(static_cast<int>(i));
    }
    return res;
  }

  std::vector<uint32_t> item_crc(n_items, 0);
  std::vector<int> item_err(n_items, 0);
  std::vector<int64_t> item_bytes(n_items, 0);
  std::atomic<size_t> next_idx{0};

  run_parallel_workers(strips.size(), [&](size_t wid) {
    uint8_t* strip_buf = static_cast<uint8_t*>(strips[wid].get());

    while (true) {
      const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (i >= n_items) {
        break;
      }
      const auto& it = vitems[i];
      StripWriter writer(
          it.fd,
          strip_buf,
          strip_cap,
          static_cast<uint64_t>(align_bytes),
          it.file_offset,
          /*track_crc=*/false,
          sw_crc);
      uint32_t payload_crc_state = 0xFFFFFFFFu;
      bool ok = true;

      for (size_t li = 0; li < vp.n_layers && ok; ++li) {
        const uint8_t* slab_base = vp.slab_ptrs[li][it.eid];
        const size_t n_streams = layer_streams[li].size();
        for (size_t si = 0; si < n_streams && ok; ++si) {
          const auto& st = layer_streams[li][si];
          const int64_t spr = pool_page_rows / st.tokens_per_row;
          const int64_t srows = it.valid_rows / st.tokens_per_row;
          const int64_t row_bytes = static_cast<int64_t>(st.width) *
              static_cast<int64_t>(mx::size_of(st.dtype));
          const int64_t head_chunk = srows * row_bytes;
          const int64_t extent_rows = extent_pages[it.eid] * spr;
          const int64_t roff =
              layer_region_offsets[li]
                                  [static_cast<size_t>(it.eid) * n_streams +
                                   si];
          for (int64_t h = 0; h < st.heads && ok; ++h) {
            const int64_t slab_off = roff +
                (h * extent_rows + static_cast<int64_t>(it.slot) * spr) *
                    row_bytes;
            const uint8_t* src = slab_base + slab_off;
            ok = writer.append(
                src,
                static_cast<size_t>(head_chunk),
                /*include_in_crc=*/false,
                &payload_crc_state);
          }
        }
      }

      if (ok) {
        const uint32_t payload_crc = crc32c_finish(payload_crc_state);
        uint8_t footer[kPageFooterBytes];
        std::memset(footer, 0, sizeof(footer));
        footer[0] = 'P';
        footer[1] = 'G';
        footer[2] = '0';
        footer[3] = '9';
        write_le32(footer + 4, 0u);
        std::memcpy(footer + 8, page_hashes[i].data(), 16);
        std::memcpy(footer + 24, layout_sig_hash.data(), 16);
        write_le32(footer + 40, static_cast<uint32_t>(it.valid_rows));
        write_le32(footer + 44, static_cast<uint32_t>(it.payload_bytes));
        write_le64(footer + 48, 0ull);
        write_le32(footer + 56, payload_crc);
        const uint32_t footer_crc =
            crc32c_finish(crc32c_update(0xFFFFFFFFu, footer, 60, sw_crc));
        write_le32(footer + 60, footer_crc);

        ok = writer.append(footer, sizeof(footer)) && writer.finish_padded();
        if (ok) {
          item_crc[i] = payload_crc;
          item_bytes[i] = it.disk_bytes;
        }
      }

      if (!ok) {
        item_err[i] = writer.err != 0 ? writer.err : kErrShortOrCorrupt;
      }
    }
  });

  res.crc32c = std::move(item_crc);
  for (size_t i = 0; i < n_items; ++i) {
    if (item_err[i] != 0) {
      res.failed_idx.push_back(static_cast<int>(i));
      res.failed_errno.push_back(item_err[i]);
    } else {
      res.bytes_transferred += item_bytes[i];
    }
  }
  return res;
}

KVPageIOResult kv_pool_pwrite_pages(
    const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<int64_t>>& layer_region_offsets,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    const std::vector<KVPageIOItem>& items,
    const std::vector<std::array<uint8_t, 16>>& page_hashes,
    const std::array<uint8_t, 16>& layout_sig_hash,
    int64_t align_bytes,
    int num_threads) {
  const bool sw_crc = (kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
  return kv_pool_pwrite_pages_impl(
      layer_slabs,
      extent_pages,
      layer_region_offsets,
      layer_streams,
      pool_page_rows,
      items,
      page_hashes,
      layout_sig_hash,
      align_bytes,
      num_threads,
      sw_crc);
}

KVPageIOResult kv_pool_pread_pages_impl(
    const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<int64_t>>& layer_region_offsets,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    const std::vector<KVPageIOItem>& items,
    const std::vector<std::array<uint8_t, 16>>& expected_page_hashes,
    const std::array<uint8_t, 16>& layout_sig_hash,
    bool verify_crc,
    int num_threads,
    int64_t align_bytes,
    bool sw_crc) {
  const std::string op = "[mlx_kquant.kv_pool_pread_pages]";
  validate_align_bytes(align_bytes, op);
  validate_num_threads(num_threads, op);
  const ValidatedPool vp = validate_pool_slabs(
      layer_slabs,
      extent_pages,
      layer_region_offsets,
      layer_streams,
      pool_page_rows,
      /*check_disjoint_slabs=*/true,
      op);
  const std::vector<ValidatedItem> vitems = validate_page_items(
      items,
      expected_page_hashes,
      extent_pages,
      layer_streams,
      pool_page_rows,
      align_bytes,
      /*is_write=*/false,
      op);

  KVPageIOResult res;
  const size_t n_items = vitems.size();
  if (n_items == 0) {
    return res;
  }

  const size_t strip_cap = kStripBytes;
  const size_t buf_align = static_cast<size_t>(kDefaultAlignBytes);
  const size_t max_workers = std::min<size_t>(
      static_cast<size_t>(std::min(num_threads, kMaxWorkerThreads)), n_items);
  auto strips = allocate_worker_strips(max_workers, buf_align, strip_cap);
  if (strips.empty()) {
    res.crc32c.assign(n_items, 0u);
    res.failed_idx.reserve(n_items);
    res.failed_errno.assign(n_items, ENOMEM);
    for (size_t i = 0; i < n_items; ++i) {
      res.failed_idx.push_back(static_cast<int>(i));
    }
    return res;
  }

  std::vector<uint32_t> item_crc(n_items, 0);
  std::vector<int> item_err(n_items, 0);
  std::vector<int64_t> item_bytes(n_items, 0);
  std::atomic<size_t> next_idx{0};

  run_parallel_workers(strips.size(), [&](size_t wid) {
    uint8_t* strip_buf = static_cast<uint8_t*>(strips[wid].get());

    while (true) {
      const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (i >= n_items) {
        break;
      }
      const auto& it = vitems[i];
      StripReader reader(
          it.fd, strip_buf, strip_cap, it.file_offset, it.disk_bytes, sw_crc);
      uint32_t payload_crc_state = 0xFFFFFFFFu;
      bool ok = true;

      for (size_t li = 0; li < vp.n_layers && ok; ++li) {
        uint8_t* slab_base = vp.slab_ptrs[li][it.eid];
        const size_t n_streams = layer_streams[li].size();
        for (size_t si = 0; si < n_streams && ok; ++si) {
          const auto& st = layer_streams[li][si];
          const int64_t spr = pool_page_rows / st.tokens_per_row;
          const int64_t srows = it.valid_rows / st.tokens_per_row;
          const int64_t row_bytes = static_cast<int64_t>(st.width) *
              static_cast<int64_t>(mx::size_of(st.dtype));
          const int64_t head_chunk = srows * row_bytes;
          const int64_t extent_rows = extent_pages[it.eid] * spr;
          const int64_t roff =
              layer_region_offsets[li]
                                  [static_cast<size_t>(it.eid) * n_streams +
                                   si];
          for (int64_t h = 0; h < st.heads && ok; ++h) {
            const int64_t slab_off = roff +
                (h * extent_rows + static_cast<int64_t>(it.slot) * spr) *
                    row_bytes;
            ok = reader.read_into(
                slab_base + slab_off,
                static_cast<size_t>(head_chunk),
                verify_crc ? &payload_crc_state : nullptr);
          }
        }
      }

      uint8_t footer[kPageFooterBytes];
      if (ok) {
        ok = reader.read_into(footer, sizeof(footer), nullptr) &&
            reader.drain_padding();
      }

      if (!ok) {
        item_err[i] = reader.err != 0 ? reader.err : kErrShortOrCorrupt;
        continue;
      }

      if (footer[0] != 'P' || footer[1] != 'G' || footer[2] != '0' ||
          footer[3] != '9') {
        item_err[i] = kErrShortOrCorrupt;
        continue;
      }

      if (verify_crc) {
        const uint32_t expected_fcrc = read_le32(footer + 60);
        const uint32_t got_fcrc =
            crc32c_finish(crc32c_update(0xFFFFFFFFu, footer, 60, sw_crc));
        if (got_fcrc != expected_fcrc) {
          item_err[i] = kErrCrcMismatch;
          continue;
        }
      }

      const uint32_t f_flags = read_le32(footer + 4);
      const uint32_t f_valid_rows = read_le32(footer + 40);
      const uint32_t f_payload_bytes = read_le32(footer + 44);
      const uint64_t f_reserved = read_le64(footer + 48);
      const uint32_t f_payload_crc = read_le32(footer + 56);

      if (f_flags != 0u || f_reserved != 0ull ||
          f_valid_rows != static_cast<uint32_t>(it.valid_rows) ||
          f_payload_bytes != static_cast<uint32_t>(it.payload_bytes) ||
          std::memcmp(footer + 8, expected_page_hashes[i].data(), 16) != 0 ||
          std::memcmp(footer + 24, layout_sig_hash.data(), 16) != 0) {
        item_err[i] = kErrShortOrCorrupt;
        continue;
      }

      if (verify_crc) {
        const uint32_t got_payload_crc = crc32c_finish(payload_crc_state);
        if (got_payload_crc != f_payload_crc ||
            got_payload_crc != it.expected_crc) {
          item_err[i] = kErrCrcMismatch;
          continue;
        }
        item_crc[i] = got_payload_crc;
      } else {
        item_crc[i] = f_payload_crc;
      }
      item_bytes[i] = it.disk_bytes;
    }
  });

  res.crc32c = std::move(item_crc);
  for (size_t i = 0; i < n_items; ++i) {
    if (item_err[i] != 0) {
      res.failed_idx.push_back(static_cast<int>(i));
      res.failed_errno.push_back(item_err[i]);
    } else {
      res.bytes_transferred += item_bytes[i];
    }
  }
  return res;
}

KVPageIOResult kv_pool_pread_pages(
    const std::vector<std::vector<std::optional<mx::array>>>& layer_slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<std::vector<int64_t>>& layer_region_offsets,
    const std::vector<std::vector<KVStream>>& layer_streams,
    int pool_page_rows,
    const std::vector<KVPageIOItem>& items,
    const std::vector<std::array<uint8_t, 16>>& expected_page_hashes,
    const std::array<uint8_t, 16>& layout_sig_hash,
    bool verify_crc,
    int num_threads,
    int64_t align_bytes) {
  const bool sw_crc = (kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
  return kv_pool_pread_pages_impl(
      layer_slabs,
      extent_pages,
      layer_region_offsets,
      layer_streams,
      pool_page_rows,
      items,
      expected_page_hashes,
      layout_sig_hash,
      verify_crc,
      num_threads,
      align_bytes,
      sw_crc);
}

std::pair<int64_t, uint32_t> kv_sidecar_pwrite_impl(
    int fd,
    const std::vector<uint8_t>& header_meta_bytes,
    const std::vector<mx::array>& arrays,
    const std::vector<KVSidecarTensorDesc>& tensor_descs,
    const std::array<uint8_t, 16>& cache_hash,
    int64_t align_bytes,
    bool sw_crc) {
  const std::string op = "[mlx_kquant.kv_sidecar_pwrite]";
  if (fd < 0) {
    throw std::invalid_argument(op + " fd must be non-negative.");
  }
  validate_align_bytes(align_bytes, op);
  if (header_meta_bytes.size() < kSidecarHeaderBytes ||
      (header_meta_bytes.size() % kSidecarTensorAlign) != 0) {
    throw std::invalid_argument(
        op +
        " header_meta_bytes length must be at least 64 and a multiple of 64.");
  }
  if (std::memcmp(header_meta_bytes.data(), "SD09", 4) != 0) {
    throw std::invalid_argument(
        op + " header_meta_bytes magic must be \"SD09\".");
  }
  if (arrays.size() != tensor_descs.size()) {
    throw std::invalid_argument(
        op + " arrays length must match tensor_descs length.");
  }
  if (arrays.size() > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument(op + " too many sidecar tensors.");
  }

  const uint32_t hdr_meta_bytes = read_le32(header_meta_bytes.data() + 8);
  uint64_t padded_meta = 0;
  uint64_t expected_hdr_meta = 0;
  if (align_up_u64(hdr_meta_bytes, kSidecarTensorAlign, padded_meta) ||
      add_overflow_u64(kSidecarHeaderBytes, padded_meta, expected_hdr_meta) ||
      expected_hdr_meta != header_meta_bytes.size()) {
    throw std::invalid_argument(
        op + " header meta_bytes does not match header_meta_bytes length.");
  }
  const uint32_t hdr_n_tensors = read_le32(header_meta_bytes.data() + 12);
  if (hdr_n_tensors != static_cast<uint32_t>(arrays.size())) {
    throw std::invalid_argument(
        op + " header n_tensors (" + std::to_string(hdr_n_tensors) +
        ") does not match len(arrays) (" + std::to_string(arrays.size()) +
        ").");
  }
  const uint32_t hdr_version = read_le32(header_meta_bytes.data() + 56);
  if (hdr_version != 1u) {
    throw std::invalid_argument(
        op + " header format_version must be 1, got " +
        std::to_string(hdr_version) + ".");
  }
  if (std::memcmp(header_meta_bytes.data() + 24, cache_hash.data(), 16) != 0) {
    throw std::invalid_argument(
        op + " header cache_hash does not match cache_hash argument.");
  }

  const uint32_t hdr_crc = read_le32(header_meta_bytes.data() + 60);
  const uint32_t expected_hdr_crc = crc32c_finish(
      crc32c_update(0xFFFFFFFFu, header_meta_bytes.data(), 60, sw_crc));
  if (hdr_crc != expected_hdr_crc) {
    throw std::invalid_argument(
        op + " header_crc32c mismatch (expected " +
        std::to_string(expected_hdr_crc) + ", got " + std::to_string(hdr_crc) +
        ").");
  }

  const size_t n_tensors = arrays.size();
  std::vector<uint64_t> data_offsets(n_tensors, 0);
  uint64_t cur_offset = static_cast<uint64_t>(header_meta_bytes.size());

  for (size_t t = 0; t < n_tensors; ++t) {
    const auto& arr = arrays[t];
    const auto& desc = tensor_descs[t];
    if (desc.ndim < 0 || desc.ndim > 8) {
      throw std::invalid_argument(
          op + " tensor_descs[" + std::to_string(t) +
          "].ndim must be in [0, 8].");
    }
    if (desc.shape.size() != static_cast<size_t>(desc.ndim)) {
      throw std::invalid_argument(
          op + " tensor_descs[" + std::to_string(t) +
          "].shape length must equal ndim.");
    }
    if (arr.ndim() != static_cast<size_t>(desc.ndim)) {
      throw std::invalid_argument(
          op + " arrays[" + std::to_string(t) +
          "].ndim does not match tensor_descs.ndim.");
    }
    for (int d = 0; d < desc.ndim; ++d) {
      if (desc.shape[static_cast<size_t>(d)] !=
          static_cast<int64_t>(arr.shape(d))) {
        throw std::invalid_argument(
            op + " arrays[" + std::to_string(t) +
            "].shape does not match tensor_descs.shape.");
      }
    }
    validate_evaluated_array(
        arr,
        /*allow_zero_size=*/true,
        op + " arrays[" + std::to_string(t) + "]");

    data_offsets[t] = cur_offset;
    const uint64_t nb = static_cast<uint64_t>(arr.nbytes());
    if (nb > 0) {
      uint64_t padded_nb = 0;
      if (align_up_u64(nb, kSidecarTensorAlign, padded_nb) ||
          add_overflow_u64(cur_offset, padded_nb, cur_offset)) {
        throw std::invalid_argument(
            op + " sidecar payload byte offset overflows uint64.");
      }
    }
  }

  const uint64_t hdr_desc_offset = read_le64(header_meta_bytes.data() + 16);
  if (hdr_desc_offset != cur_offset) {
    throw std::invalid_argument(
        op + " header desc_table_offset (" + std::to_string(hdr_desc_offset) +
        ") does not match computed offset (" + std::to_string(cur_offset) +
        ").");
  }

  const uint64_t desc_table_bytes =
      static_cast<uint64_t>(n_tensors) * kSidecarDescBytes;
  uint64_t total_payload_bytes = 0;
  uint64_t raw_end = 0;
  uint64_t disk_bytes_u64 = 0;
  if (add_overflow_u64(cur_offset, desc_table_bytes, total_payload_bytes) ||
      add_overflow_u64(total_payload_bytes, kSidecarTrailerBytes, raw_end) ||
      align_up_u64(
          raw_end, static_cast<uint64_t>(align_bytes), disk_bytes_u64) ||
      disk_bytes_u64 >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      disk_bytes_u64 >
          static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
    throw std::invalid_argument(
        op + " sidecar total size overflows offset range.");
  }

  const size_t strip_cap = kStripBytes;
  const size_t buf_align = static_cast<size_t>(kDefaultAlignBytes);
  AlignedBuffer strip(buf_align, strip_cap);
  StripWriter writer(
      fd,
      strip.data,
      strip.size,
      static_cast<uint64_t>(align_bytes),
      /*start_off=*/0,
      /*track_crc=*/true,
      sw_crc);

  if (!writer.append(header_meta_bytes.data(), header_meta_bytes.size())) {
    throw std::runtime_error(
        op + " pwrite failed: " + errno_message(writer.err));
  }

  std::vector<uint32_t> tensor_crcs(n_tensors, 0);
  for (size_t t = 0; t < n_tensors; ++t) {
    const size_t nb = arrays[t].nbytes();
    if (nb == 0) {
      tensor_crcs[t] = 0u;
      continue;
    }
    const uint8_t* ptr = arrays[t].data<uint8_t>();
    uint32_t tcrc_state = 0xFFFFFFFFu;
    if (!writer.append(ptr, nb, /*include_in_crc=*/true, &tcrc_state)) {
      throw std::runtime_error(
          op + " pwrite failed: " + errno_message(writer.err));
    }
    tensor_crcs[t] = crc32c_finish(tcrc_state);
    const size_t pad = (kSidecarTensorAlign - (nb % kSidecarTensorAlign)) %
        kSidecarTensorAlign;
    if (pad > 0 && !writer.append_zeros(pad)) {
      throw std::runtime_error(
          op + " pwrite failed: " + errno_message(writer.err));
    }
  }

  uint8_t desc_buf[kSidecarDescBytes];
  for (size_t t = 0; t < n_tensors; ++t) {
    const auto& desc = tensor_descs[t];
    const uint64_t nb = static_cast<uint64_t>(arrays[t].nbytes());
    std::memset(desc_buf, 0, sizeof(desc_buf));
    write_le32(desc_buf + 0, desc.tensor_tag);
    write_le32(desc_buf + 4, static_cast<uint32_t>(desc.layer_idx));
    write_le16(desc_buf + 8, desc.dtype_code);
    desc_buf[10] = static_cast<uint8_t>(desc.ndim);
    desc_buf[11] = nb == 0 ? 1u : 0u;
    write_le32(desc_buf + 12, tensor_crcs[t]);
    for (int d = 0; d < desc.ndim; ++d) {
      write_le64(
          desc_buf + 16 + d * 8,
          static_cast<uint64_t>(desc.shape[static_cast<size_t>(d)]));
    }
    write_le64(desc_buf + 80, data_offsets[t]);
    write_le64(desc_buf + 88, nb);
    if (!writer.append(desc_buf, sizeof(desc_buf))) {
      throw std::runtime_error(
          op + " pwrite failed: " + errno_message(writer.err));
    }
  }

  const uint32_t payload_crc = crc32c_finish(writer.crc_state);
  uint8_t trailer[kSidecarTrailerBytes];
  std::memset(trailer, 0, sizeof(trailer));
  trailer[0] = 'S';
  trailer[1] = 'T';
  trailer[2] = '0';
  trailer[3] = '9';
  write_le32(trailer + 4, static_cast<uint32_t>(n_tensors));
  write_le64(trailer + 8, cur_offset);
  write_le64(trailer + 16, total_payload_bytes);
  std::memcpy(trailer + 24, cache_hash.data(), 16);
  write_le32(trailer + 56, payload_crc);
  const uint32_t trailer_crc =
      crc32c_finish(crc32c_update(0xFFFFFFFFu, trailer, 60, sw_crc));
  write_le32(trailer + 60, trailer_crc);

  if (!writer.append(trailer, sizeof(trailer), /*include_in_crc=*/false) ||
      !writer.finish_padded()) {
    throw std::runtime_error(
        op + " pwrite failed: " + errno_message(writer.err));
  }

  return {static_cast<int64_t>(disk_bytes_u64), payload_crc};
}

std::pair<int64_t, uint32_t> kv_sidecar_pwrite(
    int fd,
    const std::vector<uint8_t>& header_meta_bytes,
    const std::vector<mx::array>& arrays,
    const std::vector<KVSidecarTensorDesc>& tensor_descs,
    const std::array<uint8_t, 16>& cache_hash,
    int64_t align_bytes) {
  const bool sw_crc = (kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
  return kv_sidecar_pwrite_impl(
      fd,
      header_meta_bytes,
      arrays,
      tensor_descs,
      cache_hash,
      align_bytes,
      sw_crc);
}

mx::array array_pread_new_impl(
    const std::vector<int64_t>& shape,
    mx::Dtype dtype,
    int fd,
    int64_t file_offset,
    uint32_t expected_crc,
    bool verify_crc,
    bool sw_crc) {
  const std::string op = "[mlx_kquant.array_pread_new]";
  if (fd < 0) {
    throw std::invalid_argument(op + " fd must be non-negative.");
  }
  if (file_offset < 0) {
    throw std::invalid_argument(op + " file_offset must be non-negative.");
  }

  mx::Shape mx_shape;
  mx_shape.reserve(shape.size());
  bool has_zero = false;
  for (int64_t d : shape) {
    if (d < 0) {
      throw std::invalid_argument(op + " shape dims must be non-negative.");
    }
    if (d > std::numeric_limits<mx::ShapeElem>::max()) {
      throw std::invalid_argument(op + " shape dim exceeds int32 max.");
    }
    if (d == 0) {
      has_zero = true;
    }
    mx_shape.push_back(static_cast<mx::ShapeElem>(d));
  }

  // Guard MLX int64 stride computation even when a leading dim is zero.
  // When !has_zero, suffix_stride also accumulates exact element count
  // bounded by INT64_MAX.
  int64_t suffix_stride = 1;
  for (size_t idx = shape.size(); idx > 0; --idx) {
    const int64_t d = shape[idx - 1];
    if (d == 0) {
      suffix_stride = 1;
      continue;
    }
    if (mul_overflow_i64(suffix_stride, d, suffix_stride)) {
      throw std::invalid_argument(op + " shape stride overflows int64.");
    }
  }

  const size_t item = mx::size_of(dtype);
  if (item == 0) {
    throw std::invalid_argument(op + " unsupported dtype itemsize 0.");
  }

  size_t nbytes = 0;
  if (!has_zero) {
    const size_t numel = static_cast<size_t>(suffix_stride);
    if (numel > std::numeric_limits<size_t>::max() / item) {
      throw std::invalid_argument(
          op + " requested byte size overflows size_t.");
    }
    nbytes = numel * item;
    if (nbytes > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      throw std::invalid_argument(op + " requested byte size overflows int64.");
    }
  }

  if (nbytes == 0) {
    if (verify_crc && expected_crc != 0u) {
      throw std::invalid_argument(
          op + " CRC32C mismatch for zero-size array (expected " +
          std::to_string(expected_crc) + ", got 0).");
    }
    return mx::array(mx::allocator::malloc(0), std::move(mx_shape), dtype);
  }

  int64_t end_off = 0;
  int64_t aligned_end = 0;
  if (add_overflow_i64(file_offset, static_cast<int64_t>(nbytes), end_off) ||
      align_up_i64(end_off, kDefaultAlignBytes, aligned_end) ||
      aligned_end > static_cast<int64_t>(std::numeric_limits<off_t>::max())) {
    throw std::invalid_argument(
        op + " file_offset + nbytes overflows offset range.");
  }

  auto data = mx::allocator::malloc(nbytes);
  if (data.buffer().ptr() == nullptr || data.buffer().raw_ptr() == nullptr) {
    throw std::runtime_error(
        op + " failed to allocate " + std::to_string(nbytes) + " bytes.");
  }
  mx::array arr(std::move(data), std::move(mx_shape), dtype);
  uint8_t* dst = arr.data<uint8_t>();

  const int64_t aligned_start = file_offset & ~(kDefaultAlignBytes - 1);
  const int64_t total_span = aligned_end - aligned_start;
  const size_t bounce_cap = static_cast<size_t>(
      std::min<int64_t>(total_span, static_cast<int64_t>(kStripBytes)));
  AlignedBuffer bounce(static_cast<size_t>(kDefaultAlignBytes), bounce_cap);

  uint32_t crc_state = 0xFFFFFFFFu;
  size_t copied = 0;
  int64_t win_start = aligned_start;
  while (copied < nbytes) {
    const int64_t win_max = std::min<int64_t>(
        aligned_end - win_start, static_cast<int64_t>(bounce_cap));
    const int64_t need_end = std::min<int64_t>(end_off, win_start + win_max);
    const size_t need_bytes = static_cast<size_t>(need_end - win_start);

    size_t got = 0;
    while (got < need_bytes) {
      const ssize_t n = ::pread(
          fd,
          bounce.data + got,
          static_cast<size_t>(win_max) - got,
          static_cast<off_t>(win_start + static_cast<int64_t>(got)));
      if (n > 0) {
        got += static_cast<size_t>(n);
      } else if (n == 0) {
        break;
      } else {
        if (errno == EINTR) {
          continue;
        }
        throw std::runtime_error(op + " pread failed: " + errno_message(errno));
      }
    }

    if (got < need_bytes) {
      throw std::invalid_argument(
          op + " short read from fd at offset " + std::to_string(win_start) +
          ": needed " + std::to_string(need_bytes) + " bytes, got " +
          std::to_string(got) + ".");
    }

    const size_t slice_lo = static_cast<size_t>(
        std::max<int64_t>(file_offset, win_start) - win_start);
    const size_t slice_hi = static_cast<size_t>(need_end - win_start);
    const size_t copy_len = slice_hi - slice_lo;
    if (verify_crc) {
      crc_state =
          crc32c_update(crc_state, bounce.data + slice_lo, copy_len, sw_crc);
    }
    std::memcpy(dst + copied, bounce.data + slice_lo, copy_len);
    copied += copy_len;
    win_start += win_max;
  }

  if (verify_crc) {
    const uint32_t got_crc = crc32c_finish(crc_state);
    if (got_crc != expected_crc) {
      throw std::invalid_argument(
          op + " CRC32C mismatch (expected " + std::to_string(expected_crc) +
          ", got " + std::to_string(got_crc) + ").");
    }
  }

  mx::allocator::move_to_device_memory(arr.buffer());
  return arr;
}

mx::array array_pread_new(
    const std::vector<int64_t>& shape,
    mx::Dtype dtype,
    int fd,
    int64_t file_offset,
    uint32_t expected_crc,
    bool verify_crc) {
  const bool sw_crc = (kq_env_flag("KQ_KV_DISK_SW_CRC32", 0) == 1);
  return array_pread_new_impl(
      shape, dtype, fd, file_offset, expected_crc, verify_crc, sw_crc);
}

} // namespace mlx_kquant
