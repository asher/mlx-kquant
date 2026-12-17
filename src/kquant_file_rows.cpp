// Rows of a table read straight from a file (see file_rows in kquant.h).
// The read is a node on a CPU stream, so a caller builds its graph before
// the row ids exist and the reads start when they do. Rows are read in
// parallel: a cold row is one SSD read, and a decode step wants tens of them.
// Reads skip the page cache where the OS allows (F_NOCACHE): a prefill
// touches one page per row, and a cache filled at drive speed makes the
// kernel compress other memory. Such a read stays on the direct path when
// the file offset and the destination are both aligned to the filesystem
// block size (4 KB on APFS), so each coalesced run is read in whole blocks
// into an aligned buffer.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <time.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include "kquant.h"
#include "kquant_internal.h"

#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

std::atomic<uint64_t> g_failures{0};

// KQ_FILE_ROWS_STAMPS=<file>: one line a read, "start end rows hits" with
// the times in seconds on the mach clock (the clock of Python's
// perf_counter) and the row cache hits of the process so far.
// Read once; unset, nothing is written.
FILE* stamp_file() {
  static FILE* fh = []() -> FILE* {
    const char* path = std::getenv("KQ_FILE_ROWS_STAMPS");
    return (path != nullptr && path[0] != 0) ? std::fopen(path, "a") : nullptr;
  }();
  return fh;
}

double stamp_now() {
#ifdef __APPLE__
  return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9;
#else
  return 0.0;
#endif
}

// KQ_FILE_ROWS_CACHE=N: each table keeps the last row read in each of N
// slots (slot = id mod N), so a row a decode loop reads again (the rows of
// a common token) is a copy and not a read. The file is taken as fixed for
// the life of the process. A slot's bytes are touched only once a row
// lands in it, so the cache holds at most N rows a table and only the
// rows it has seen. Read once; unset or 0, no cache.
struct RowCache {
  static constexpr size_t kStripes = 64;
  int64_t slots{0};
  int64_t row_bytes{0};
  std::mutex mtx[kStripes];
  std::vector<int64_t> ids;
  uint8_t* data{nullptr};
  ~RowCache() {
    std::free(data);
  }
};

std::atomic<uint64_t> g_cache_hits{0};
std::atomic<uint64_t> g_cache_misses{0};
std::atomic<uint64_t> g_cache_bytes{0};

int64_t cache_slots() {
  static const int64_t n = []() -> int64_t {
    const char* v = std::getenv("KQ_FILE_ROWS_CACHE");
    return (v != nullptr && v[0] != 0) ? std::max(0LL, std::atoll(v)) : 0;
  }();
  return n;
}

// KQ_FILE_ROWS_CACHE_BYTES=B bounds the cache by bytes instead: as many
// slots as fit in B with their ids (8 bytes a slot). It wins over the slot
// count when both are set.
int64_t cache_bytes_bound() {
  static const int64_t n = []() -> int64_t {
    const char* v = std::getenv("KQ_FILE_ROWS_CACHE_BYTES");
    return (v != nullptr && v[0] != 0) ? std::max(0LL, std::atoll(v)) : 0;
  }();
  return n;
}

std::shared_ptr<RowCache> row_cache(
    const struct stat& st,
    int64_t offset,
    int64_t row_bytes,
    int64_t rows) {
  const int64_t bound = cache_bytes_bound();
  int64_t n = bound > 0 ? bound / (row_bytes + 8) : cache_slots();
  if (rows > 0 && n > rows) {
    n = rows;
  }
  if (n <= 0 || rows <= 0) {
    return nullptr;
  }
  static std::mutex mtx;
  static auto* tables = new std::map<
      std::tuple<uint64_t, uint64_t, int64_t, int64_t>,
      std::shared_ptr<RowCache>>();
  std::lock_guard<std::mutex> lock(mtx);
  auto& c = (*tables)[std::make_tuple(
      static_cast<uint64_t>(st.st_dev),
      static_cast<uint64_t>(st.st_ino),
      offset,
      row_bytes)];
  if (!c) {
    c = std::make_shared<RowCache>();
    c->slots = n;
    c->row_bytes = row_bytes;
    c->ids.assign(static_cast<size_t>(n), -1);
    // Untouched pages are not resident: the bytes held are those of the
    // slots a row has landed in.
    c->data = static_cast<uint8_t*>(
        std::malloc(static_cast<size_t>(n) * static_cast<size_t>(row_bytes)));
    if (c->data == nullptr) {
      c.reset();
      return nullptr;
    }
  }
  return c;
}

struct OrderItem {
  int64_t id;
  int64_t idx;
};

struct RowRun {
  int64_t id;
  int64_t first;
  int64_t count;
};

struct RowJob {
  RowCache* cache;
  int fd;
  const int64_t* ids;
  uint8_t* out;
  int64_t n;
  int64_t offset;
  int64_t row_bytes;
  int64_t rows;
  int64_t file_size;
  int64_t page;
  int64_t align;
  int64_t chunk;
  const OrderItem* order;
  const RowRun* runs;
  int64_t n_runs;
};

void scatter_row(const RowJob& j, const RowRun& r, const uint8_t* src) {
  const size_t rb = static_cast<size_t>(j.row_bytes);
  for (int64_t m = 0; m < r.count; m++) {
    std::memcpy(j.out + j.order[r.first + m].idx * j.row_bytes, src, rb);
  }
}

void zero_run(const RowJob& j, const RowRun& r) {
  const size_t rb = static_cast<size_t>(j.row_bytes);
  for (int64_t m = 0; m < r.count; m++) {
    std::memset(j.out + j.order[r.first + m].idx * j.row_bytes, 0, rb);
  }
}

bool pread_full(int fd, uint8_t* dst, int64_t len, int64_t off) {
  int64_t done = 0;
  while (done < len) {
    const ssize_t got = ::pread(
        fd,
        dst + done,
        static_cast<size_t>(len - done),
        static_cast<off_t>(off + done));
    if (got > 0) {
      done += got;
    } else if (got == 0 || errno != EINTR) {
      return false;
    }
  }
  return true;
}

// Direct path for tiny calls (no sort overhead).
void read_rows_direct(const RowJob& j, int64_t lo, int64_t hi) {
  const int64_t mask = ~(j.align - 1);
  const int64_t cap = ((j.row_bytes + j.align - 1) & mask) + j.align;
  void* mem = nullptr;
  if (::posix_memalign(
          &mem, static_cast<size_t>(j.page), static_cast<size_t>(cap)) != 0) {
    mem = nullptr;
  }
  uint8_t* bounce = static_cast<uint8_t*>(mem);
  const size_t rb = static_cast<size_t>(j.row_bytes);
  for (int64_t i = lo; i < hi; i++) {
    uint8_t* dst = j.out + i * j.row_bytes;
    const int64_t id = j.ids[i];
    bool ok = bounce != nullptr && id >= 0 && id < j.rows;
    if (ok && j.cache != nullptr) {
      RowCache& c = *j.cache;
      const size_t k = static_cast<size_t>(id % c.slots);
      uint8_t* slot = c.data + k * rb;
      std::lock_guard<std::mutex> lock(c.mtx[k & (RowCache::kStripes - 1)]);
      if (c.ids[k] == id) {
        std::memcpy(dst, slot, rb);
        g_cache_hits.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
    }
    if (ok) {
      const int64_t off = j.offset + id * j.row_bytes;
      const int64_t a = off & mask;
      const int64_t b =
          std::min((off + j.row_bytes + j.align - 1) & mask, j.file_size);
      ok = pread_full(j.fd, bounce, b - a, a);
      if (ok) {
        std::memcpy(dst, bounce + (off - a), rb);
        if (j.cache != nullptr) {
          RowCache& c = *j.cache;
          const size_t k = static_cast<size_t>(id % c.slots);
          uint8_t* slot = c.data + k * rb;
          std::lock_guard<std::mutex> lock(c.mtx[k & (RowCache::kStripes - 1)]);
          if (c.ids[k] < 0) {
            g_cache_bytes.fetch_add(
                static_cast<uint64_t>(j.row_bytes), std::memory_order_relaxed);
          }
          c.ids[k] = id;
          std::memcpy(slot, dst, rb);
          g_cache_misses.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
    if (!ok) {
      std::memset(dst, 0, rb);
      g_failures.fetch_add(1, std::memory_order_relaxed);
    }
  }
  std::free(mem);
}

// Unique sorted runs [lo, hi): deduplicated rows read once, with overlapping
// or adjacent block-aligned ranges coalesced into one pread.
void read_runs(const RowJob& j, int64_t lo, int64_t hi) {
  if (lo >= hi) {
    return;
  }
  constexpr int64_t kCoalesceMax = 65536;
  const int64_t mask = ~(j.align - 1);
  const int64_t min_cap = ((j.row_bytes + j.align - 1) & mask) + j.align;
  const int64_t cap = std::max<int64_t>(kCoalesceMax, min_cap);
  void* mem = nullptr;
  if (::posix_memalign(
          &mem, static_cast<size_t>(j.page), static_cast<size_t>(cap)) != 0) {
    mem = nullptr;
  }
  uint8_t* bounce = static_cast<uint8_t*>(mem);
  if (bounce == nullptr) {
    int64_t failed = 0;
    for (int64_t ri = lo; ri < hi; ri++) {
      zero_run(j, j.runs[ri]);
      failed += j.runs[ri].count;
    }
    g_failures.fetch_add(
        static_cast<uint64_t>(failed), std::memory_order_relaxed);
    return;
  }

  const size_t rb = static_cast<size_t>(j.row_bytes);
  std::vector<int64_t> misses;
  if (j.cache != nullptr) {
    RowCache& c = *j.cache;
    misses.reserve(static_cast<size_t>(hi - lo));
    for (int64_t ri = lo; ri < hi; ri++) {
      const RowRun& r = j.runs[ri];
      const size_t k = static_cast<size_t>(r.id % c.slots);
      uint8_t* slot = c.data + k * rb;
      uint8_t* first_dst = j.out + j.order[r.first].idx * j.row_bytes;
      bool hit = false;
      {
        std::lock_guard<std::mutex> lock(c.mtx[k & (RowCache::kStripes - 1)]);
        if (c.ids[k] == r.id) {
          std::memcpy(first_dst, slot, rb);
          hit = true;
        }
      }
      if (hit) {
        for (int64_t m = 1; m < r.count; m++) {
          std::memcpy(
              j.out + j.order[r.first + m].idx * j.row_bytes, first_dst, rb);
        }
        g_cache_hits.fetch_add(
            static_cast<uint64_t>(r.count), std::memory_order_relaxed);
      } else {
        misses.push_back(ri);
      }
    }
  }

  const int64_t n_miss =
      j.cache != nullptr ? static_cast<int64_t>(misses.size()) : (hi - lo);
  auto run_at = [&](int64_t mi) -> const RowRun& {
    return j
        .runs[j.cache != nullptr ? misses[static_cast<size_t>(mi)] : (lo + mi)];
  };

  auto publish_row = [&](const RowRun& r, const uint8_t* src) {
    scatter_row(j, r, src);
    if (j.cache != nullptr) {
      RowCache& c = *j.cache;
      const size_t k = static_cast<size_t>(r.id % c.slots);
      uint8_t* slot = c.data + k * rb;
      {
        std::lock_guard<std::mutex> lock(c.mtx[k & (RowCache::kStripes - 1)]);
        if (c.ids[k] < 0) {
          g_cache_bytes.fetch_add(
              static_cast<uint64_t>(j.row_bytes), std::memory_order_relaxed);
        }
        c.ids[k] = r.id;
        std::memcpy(slot, src, rb);
      }
      g_cache_misses.fetch_add(1, std::memory_order_relaxed);
      if (r.count > 1) {
        g_cache_hits.fetch_add(
            static_cast<uint64_t>(r.count - 1), std::memory_order_relaxed);
      }
    }
  };

  int64_t mi = 0;
  while (mi < n_miss) {
    const RowRun& r0 = run_at(mi);
    const int64_t off0 = j.offset + r0.id * j.row_bytes;
    const int64_t a0 = off0 & mask;
    int64_t b_end =
        std::min((off0 + j.row_bytes + j.align - 1) & mask, j.file_size);
    int64_t mj = mi + 1;
    while (mj < n_miss) {
      const RowRun& rn = run_at(mj);
      const int64_t offn = j.offset + rn.id * j.row_bytes;
      const int64_t an = offn & mask;
      if (an > b_end) {
        break;
      }
      const int64_t bn =
          std::min((offn + j.row_bytes + j.align - 1) & mask, j.file_size);
      if (bn - a0 > cap) {
        break;
      }
      if (bn > b_end) {
        b_end = bn;
      }
      mj++;
    }

    const bool ok = pread_full(j.fd, bounce, b_end - a0, a0);
    if (ok) {
      for (int64_t k_idx = mi; k_idx < mj; k_idx++) {
        const RowRun& r = run_at(k_idx);
        publish_row(r, bounce + (j.offset + r.id * j.row_bytes - a0));
      }
    } else if (mj - mi == 1) {
      const RowRun& r = run_at(mi);
      zero_run(j, r);
      g_failures.fetch_add(
          static_cast<uint64_t>(r.count), std::memory_order_relaxed);
    } else {
      // Retry each row with its own aligned pread so one bad region does not
      // zero intact neighbors in the same coalesced read.
      int64_t failed = 0;
      for (int64_t k_idx = mi; k_idx < mj; k_idx++) {
        const RowRun& r = run_at(k_idx);
        const int64_t off = j.offset + r.id * j.row_bytes;
        const int64_t a = off & mask;
        const int64_t b =
            std::min((off + j.row_bytes + j.align - 1) & mask, j.file_size);
        if (pread_full(j.fd, bounce, b - a, a)) {
          publish_row(r, bounce + (off - a));
        } else {
          zero_run(j, r);
          failed += r.count;
        }
      }
      if (failed > 0) {
        g_failures.fetch_add(
            static_cast<uint64_t>(failed), std::memory_order_relaxed);
      }
    }
    mi = mj;
  }
  std::free(mem);
}

void read_chunk(void* ctx, size_t c) {
  const RowJob& j = *static_cast<const RowJob*>(ctx);
  const int64_t lo = static_cast<int64_t>(c) * j.chunk;
  read_runs(j, lo, std::min(j.n_runs, lo + j.chunk));
}

void read_all(RowJob& j) {
  if (j.n < 4) {
    read_rows_direct(j, 0, j.n);
    return;
  }

  std::vector<OrderItem> order(static_cast<size_t>(j.n));
  for (int64_t i = 0; i < j.n; i++) {
    order[static_cast<size_t>(i)] = {j.ids[i], i};
  }
  std::sort(
      order.begin(), order.end(), [](const OrderItem& a, const OrderItem& b) {
        return a.id < b.id;
      });

  std::vector<RowRun> runs;
  runs.reserve(static_cast<size_t>(j.n));
  j.order = order.data();
  int64_t bad_count = 0;
  int64_t i = 0;
  while (i < j.n) {
    const int64_t id = order[static_cast<size_t>(i)].id;
    int64_t end = i + 1;
    while (end < j.n && order[static_cast<size_t>(end)].id == id) {
      end++;
    }
    RowRun r{id, i, end - i};
    if (id < 0 || id >= j.rows) {
      zero_run(j, r);
      bad_count += r.count;
    } else {
      runs.push_back(r);
    }
    i = end;
  }
  if (bad_count > 0) {
    g_failures.fetch_add(
        static_cast<uint64_t>(bad_count), std::memory_order_relaxed);
  }
  if (runs.empty()) {
    return;
  }

  j.runs = runs.data();
  j.n_runs = static_cast<int64_t>(runs.size());

  // Reads wait on the SSD, not the CPU. Apple Silicon NVMe peaks around
  // 16 concurrent direct preads.
#ifdef __APPLE__
  constexpr int64_t kMaxChunks = 16;
#else
  constexpr int64_t kMaxChunks = 32;
#endif
  constexpr int64_t kMinChunk = 2;
  const int64_t chunks =
      std::max<int64_t>(1, std::min(kMaxChunks, j.n_runs / kMinChunk));
  j.chunk = (j.n_runs + chunks - 1) / chunks;
  if (chunks == 1) {
    read_runs(j, 0, j.n_runs);
    return;
  }
#ifdef __APPLE__
  dispatch_apply_f(
      static_cast<size_t>(chunks),
      dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
      &j,
      read_chunk);
#else
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(chunks));
  for (int64_t c = 0; c < chunks; c++) {
    pool.emplace_back(read_chunk, &j, static_cast<size_t>(c));
  }
  for (auto& t : pool) {
    t.join();
  }
#endif
}

} // namespace

KQuantFileRows::Fd::~Fd() {
  if (fd >= 0) {
    ::close(fd);
  }
}

uint64_t file_rows_failures() {
  return g_failures.load(std::memory_order_relaxed);
}

FileRowsCacheStats file_rows_cache_stats() {
  FileRowsCacheStats s;
  s.hits = g_cache_hits.load(std::memory_order_relaxed);
  s.misses = g_cache_misses.load(std::memory_order_relaxed);
  s.bytes = g_cache_bytes.load(std::memory_order_relaxed);
  return s;
}

mx::array file_rows(
    mx::array ids,
    const std::string& path,
    int64_t offset,
    int64_t row_bytes,
    int64_t rows,
    mx::StreamOrDevice s_) {
  auto s = std::holds_alternative<std::monostate>(s_)
      ? mx::default_stream(mx::Device::cpu)
      : mx::to_stream(s_);
  if (s.device != mx::Device::cpu) {
    throw std::invalid_argument(
        "[mlx_kquant.file_rows] reads on a CPU stream; pass one, or none.");
  }
  if (offset < 0 || row_bytes <= 0 || rows < 0) {
    throw std::invalid_argument(
        "[mlx_kquant.file_rows] offset and rows must be at least 0 and "
        "row_bytes at least 1.");
  }
  if (mx::issubdtype(ids.dtype(), mx::floating) || ids.dtype() == mx::bool_) {
    throw std::invalid_argument(
        "[mlx_kquant.file_rows] ids must be an integer array.");
  }
  auto fd = std::make_shared<KQuantFileRows::Fd>();
  fd->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd->fd < 0) {
    throw std::runtime_error(
        "[mlx_kquant.file_rows] cannot open " + path + ": " +
        std::strerror(errno));
  }
#ifdef F_NOCACHE
  // KQ_FILE_ROWS_BUFFERED=1 reads through the page cache instead: for a
  // table the caller holds there (read once, file backed, not wired).
  static const bool buffered = []() {
    const char* v = std::getenv("KQ_FILE_ROWS_BUFFERED");
    return v != nullptr && v[0] == '1';
  }();
  if (!buffered) {
    ::fcntl(fd->fd, F_NOCACHE, 1);
  }
#endif
  const off_t size = ::lseek(fd->fd, 0, SEEK_END);
  fd->size = static_cast<int64_t>(size);
  if (size < 0 || rows > (static_cast<int64_t>(size) - offset) / row_bytes) {
    throw std::invalid_argument(
        "[mlx_kquant.file_rows] " + path + " ends before row " +
        std::to_string(rows) + " of " + std::to_string(row_bytes) +
        " bytes from offset " + std::to_string(offset) + ".");
  }
  const int64_t page = static_cast<int64_t>(::sysconf(_SC_PAGESIZE));
  fd->align = page;
  struct stat st;
  if (::fstat(fd->fd, &st) == 0) {
#ifdef __APPLE__
    if (st.st_blksize >= 512 && (st.st_blksize & (st.st_blksize - 1)) == 0 &&
        st.st_blksize < page) {
      fd->align = static_cast<int64_t>(st.st_blksize);
    }
#endif
    fd->cache = row_cache(st, offset, row_bytes, rows);
  }
  auto shape = ids.shape();
  shape.push_back(static_cast<int>(row_bytes));
  auto flat = mx::contiguous(mx::astype(ids, mx::int64, s), false, s);
  return mx::array(
      std::move(shape),
      mx::uint8,
      std::make_shared<KQuantFileRows>(
          s, std::move(fd), offset, row_bytes, rows),
      {std::move(flat)});
}

void KQuantFileRows::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(inputs[0]);
  encoder.set_output_array(out);
  encoder.dispatch([ids = mx::array::unsafe_weak_copy(inputs[0]),
                    out = mx::array::unsafe_weak_copy(out),
                    fd = fd_,
                    offset = offset_,
                    row_bytes = row_bytes_,
                    rows = rows_]() mutable {
    const int64_t page = static_cast<int64_t>(::sysconf(_SC_PAGESIZE));
    RowJob j{
        static_cast<RowCache*>(fd->cache.get()),
        fd->fd,
        ids.data<int64_t>(),
        out.data<uint8_t>(),
        static_cast<int64_t>(ids.size()),
        offset,
        row_bytes,
        rows,
        fd->size,
        page,
        fd->align > 0 ? fd->align : page,
        0,
        nullptr,
        nullptr,
        0};
    FILE* stamps = stamp_file();
    const double t0 = stamps != nullptr ? stamp_now() : 0.0;
    if (j.n > 0) {
      read_all(j);
    }
    if (stamps != nullptr) {
      std::fprintf(
          stamps,
          "%.6f %.6f %lld %llu\n",
          t0,
          stamp_now(),
          static_cast<long long>(j.n),
          static_cast<unsigned long long>(
              g_cache_hits.load(std::memory_order_relaxed)));
      std::fflush(stamps);
    }
  });
}

void KQuantFileRows::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.file_rows] reads on a CPU stream.");
}

} // namespace mlx_kquant
