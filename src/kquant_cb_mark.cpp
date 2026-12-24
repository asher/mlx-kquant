// cb_commit_mark: a commit boundary a graph carries with it.
//
// mlx ends a command buffer after the primitive whose encode took the
// buffer past the caps (ops or MB), so a caller shapes the buffers of one
// eval only through those two numbers. A speculative round wants a
// different shape: a short first buffer, so the GPU starts while the host
// still encodes, then everything else in one buffer, so the host is never
// held at mlx's limit on command buffers in flight. With the caps set high
// for the eval (set_cb_caps or set_thread_cb_caps), each mark in the graph
// is one boundary.
//
// The mark is an identity on its input (the output shares the buffer). On
// the GPU its eval sets the encoder's op count past the cap the evaluating
// thread encodes with, when the buffer holds work, and mlx's own eval loop
// then ends and commits the buffer the way it does at a cap, with its task
// accounting. Nothing is committed here.
//
// The file also holds kq's entry into MLX's residency sets for the no-copy
// buffers of load_gguf (kq_residency_join), since it reads MLX's private
// members as the mark does.
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

#ifdef _METAL_
#define private public
#include "mlx/backend/metal/device.h"
#undef private
#include <objc/message.h>
#include <objc/runtime.h>
#endif

#include "mlx/array.h"
#include "mlx/config.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

#include "kquant.h"
#include "kquant_internal.h"

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

std::atomic<uint64_t> g_cb_marks{0};

class KQuantCbCommitMark : public mx::UnaryPrimitive {
 public:
  explicit KQuantCbCommitMark(mx::Stream stream) : mx::UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    out.copy_shared_buffer(inputs[0]);
  }
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    out.copy_shared_buffer(inputs[0]);
#ifdef _METAL_
    auto& d = mx::metal::device(stream().device);
    auto& ce = mx::metal::get_command_encoder(stream());
    if (ce.buffer_ops_ > 0) {
      // The cap CommandEncoder::needs_commit reads on this thread.
      const int ops = mx::config::get(
          "MLX_MAX_OPS_PER_BUFFER",
          std::get<0>(d.get_default_max_ops_mb_per_buffer()));
      if (ops < std::numeric_limits<int>::max() && ce.buffer_ops_ <= ops) {
        ce.buffer_ops_ = ops + 1;
      }
      g_cb_marks.fetch_add(1, std::memory_order_relaxed);
    }
#endif
  }
  const char* name() const override {
    return "KQuantCbCommitMark";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const KQuantCbCommitMark*>(&other) != nullptr;
  }
};

// The commits of this thread counted at each probe its evals ran.
thread_local std::vector<uint64_t> t_probe_log;

#ifdef _METAL_
// Commits counted on this thread. mlx makes the next command buffer of a
// stream as it commits the last (CommandEncoder::commit), so while a probe
// log is open each stream a probe ran on has its queue behind a stand-in
// that counts the buffers made on it, on the thread that makes them; every
// other message goes to the queue untouched. cb_probe_log puts the queues
// back.
thread_local uint64_t t_commits = 0;
// The streams whose queue this thread put behind a stand-in.
thread_local std::vector<int> t_counted;

id counted_queue(id self) {
  return *static_cast<id*>(object_getIndexedIvars(self));
}

id imp_count_buffer(id self, SEL c) {
  ++t_commits;
  return ((id(*)(id, SEL))objc_msgSend)(counted_queue(self), c);
}

id imp_count_buffer_desc(id self, SEL c, id desc) {
  ++t_commits;
  return ((id(*)(id, SEL, id))objc_msgSend)(counted_queue(self), c, desc);
}

id imp_count_target(id self, SEL, SEL) {
  return counted_queue(self);
}

void imp_count_dealloc(id self, SEL c) {
  ((void (*)(id, SEL))objc_msgSend)(
      counted_queue(self), sel_registerName("release"));
  objc_super up{self, objc_getClass("NSObject")};
  ((void (*)(objc_super*, SEL))objc_msgSendSuper)(&up, c);
}

Class counted_queue_class() {
  static Class cls = [] {
    Class c =
        objc_allocateClassPair(objc_getClass("NSObject"), "KQCbProbeQueue", 0);
    auto add = [&](const char* sel, IMP imp, const char* types) {
      class_addMethod(c, sel_registerName(sel), imp, types);
    };
    add("commandBuffer", (IMP)imp_count_buffer, "@@:");
    add("commandBufferWithUnretainedReferences", (IMP)imp_count_buffer, "@@:");
    add("commandBufferWithDescriptor:", (IMP)imp_count_buffer_desc, "@@:@");
    add("forwardingTargetForSelector:", (IMP)imp_count_target, "@@::");
    add("dealloc", (IMP)imp_count_dealloc, "v@:");
    objc_registerClassPair(c);
    return c;
  }();
  return cls;
}

void count_commits(const mx::Stream& s, mx::metal::CommandEncoder& ce) {
  id q = reinterpret_cast<id>(ce.queue_.get());
  if (object_getClass(q) == counted_queue_class()) {
    return;
  }
  // The stand-in holds the queue; the encoder holds the stand-in.
  ((id(*)(id, SEL))objc_msgSend)(q, sel_registerName("retain"));
  id stand = class_createInstance(counted_queue_class(), sizeof(id));
  *static_cast<id*>(object_getIndexedIvars(stand)) = q;
  ce.queue_ = NS::TransferPtr(reinterpret_cast<MTL::CommandQueue*>(stand));
  t_counted.push_back(s.index);
}

void uncount_commits() {
  for (int index : t_counted) {
    try {
      auto& ce =
          mx::metal::get_command_encoder(mx::Stream(index, mx::Device::gpu));
      id q = reinterpret_cast<id>(ce.queue_.get());
      if (object_getClass(q) == counted_queue_class()) {
        ce.queue_ = NS::RetainPtr(
            reinterpret_cast<MTL::CommandQueue*>(counted_queue(q)));
      }
    } catch (const std::exception&) {
      // The stream is gone, and its stand-in with it.
    }
  }
  t_counted.clear();
}
#endif

class KQuantCbProbe : public mx::UnaryPrimitive {
 public:
  explicit KQuantCbProbe(mx::Stream stream) : mx::UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    out.copy_shared_buffer(inputs[0]);
  }
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    out.copy_shared_buffer(inputs[0]);
#ifdef _METAL_
    count_commits(stream(), mx::metal::get_command_encoder(stream()));
    t_probe_log.push_back(t_commits);
#endif
  }
  const char* name() const override {
    return "KQuantCbProbe";
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }
};

} // namespace

mx::array cb_probe(const mx::array& x, mx::StreamOrDevice s) {
  return mx::array(
      x.shape(),
      x.dtype(),
      std::make_shared<KQuantCbProbe>(mx::to_stream(s)),
      {x});
}

std::vector<int> cb_probe_log() {
  std::vector<int> out;
  out.reserve(t_probe_log.size());
  for (uint64_t c : t_probe_log) {
    out.push_back(int(c - t_probe_log[0]));
  }
  t_probe_log.clear();
#ifdef _METAL_
  uncount_commits();
#endif
  return out;
}

mx::array cb_commit_mark(const mx::array& x, mx::StreamOrDevice s) {
  return mx::array(
      x.shape(),
      x.dtype(),
      std::make_shared<KQuantCbCommitMark>(mx::to_stream(s)),
      {x});
}

uint64_t cb_commit_marks() {
  return g_cb_marks.load(std::memory_order_relaxed);
}

void* kq_queue_behind_probe(void* queue) {
#ifdef _METAL_
  id q = static_cast<id>(queue);
  if (q != nullptr && object_getClass(q) == counted_queue_class()) {
    return counted_queue(q);
  }
#endif
  return queue;
}

// MLX's residency sets. Their insert and erase are hidden in libmlx, so the
// two below follow ResidencySets::insert and erase of the pinned mlx line by
// line, set choice included, under the same lock; only the print of
// MLX_RESIDENCY_DEBUG is left out. A set added here is attached to each
// command queue at its next commit, as one MLX adds is.
#ifdef _METAL_
namespace {

using ResidencySets = mx::metal::ResidencySets;

mx::metal::Device& mlx_gpu() {
  return mx::metal::device(mx::Device(mx::Device::gpu));
}

// ResidencySets::add_set_locked.
bool add_residency_set(ResidencySets& rs) {
  NS::SharedPtr<MTL::ResidencySet> set;
  if (__builtin_available(macOS 15, iOS 18, *)) {
    auto* desc = MTL::ResidencySetDescriptor::alloc()->init()->autorelease();
    NS::Error* error = nullptr;
    set =
        NS::TransferPtr(mlx_gpu().mtl_device()->newResidencySet(desc, &error));
    if (set) {
      set->requestResidency();
    }
  }
  if (!set) {
    return false;
  }
  auto entry = std::make_shared<ResidencySets::Set>();
  entry->set = std::move(set);
  entry->size = 0;
  rs.sets_.push_back(std::move(entry));
  rs.num_sets_.store(rs.sets_.size(), std::memory_order_release);
  return true;
}

// ResidencySets::choose_set_locked.
uint32_t choose_residency_set(ResidencySets& rs, size_t bytes) {
  if (rs.max_bytes_per_set_ == 0) {
    return 0;
  }
  const auto none = static_cast<uint32_t>(rs.sets_.size());
  uint32_t empty = none;
  uint32_t emptiest = 0;
  for (uint32_t i = 0; i < none; ++i) {
    const size_t size = rs.sets_[i]->size;
    if (size + bytes <= rs.max_bytes_per_set_) {
      return i;
    }
    if (i != 0 && size == 0 && empty == none) {
      empty = i;
    }
    if (size < rs.sets_[emptiest]->size) {
      emptiest = i;
    }
  }
  if (empty != none) {
    return empty;
  }
  if (none < ResidencySets::kMaxSets && add_residency_set(rs)) {
    return none;
  }
  return emptiest;
}

} // namespace
#endif

void kq_residency_join(void* mtl_buffer) {
#ifdef _METAL_
  auto* buf = static_cast<MTL::Buffer*>(mtl_buffer);
  auto& rs = mlx_gpu().residency_sets();
  if (buf == nullptr || !rs.enabled()) {
    return;
  }
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  const size_t bytes = buf->allocatedSize();
  std::lock_guard<std::mutex> lk(rs.mtx_);
  auto [it, inserted] = rs.buf_to_set_.try_emplace(
      buf, ResidencySets::Placement{ResidencySets::kNoSet, bytes});
  // Past the wired limit the buffer is tracked in no set, as MLX's own
  // excess is, and a raise of the limit that makes room adds it.
  if (!inserted || rs.total_wired_ + bytes > rs.capacity_) {
    return;
  }
  const uint32_t idx = choose_residency_set(rs, bytes);
  auto& s = rs.sets_[idx];
  std::lock_guard<std::mutex> slk(s->mtx);
  s->set->addAllocation(buf);
  s->size += bytes;
  rs.total_wired_ += bytes;
  it->second.set_id = idx;
  s->set->commit();
#else
  (void)mtl_buffer;
#endif
}

void kq_residency_leave(void* mtl_buffer) {
#ifdef _METAL_
  auto* buf = static_cast<MTL::Buffer*>(mtl_buffer);
  auto& rs = mlx_gpu().residency_sets();
  if (buf == nullptr || !rs.enabled()) {
    return;
  }
  // A deleter calls this on whichever thread frees the last array.
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  std::lock_guard<std::mutex> lk(rs.mtx_);
  auto it = rs.buf_to_set_.find(buf);
  if (it == rs.buf_to_set_.end()) {
    return;
  }
  // set_id is where the buffer sits now: a lower wired limit takes it out
  // of its set, and a raise puts it in one again.
  if (it->second.set_id != ResidencySets::kNoSet) {
    auto& s = rs.sets_[it->second.set_id];
    std::lock_guard<std::mutex> slk(s->mtx);
    s->set->removeAllocation(buf);
    s->size -= it->second.bytes;
    rs.total_wired_ -= it->second.bytes;
    s->set->commit();
  }
  rs.buf_to_set_.erase(it);
#else
  (void)mtl_buffer;
#endif
}

int64_t kq_residency_metal_bytes() {
#ifdef _METAL_
  auto& rs = mlx_gpu().residency_sets();
  if (!rs.enabled()) {
    return -1;
  }
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  std::lock_guard<std::mutex> lk(rs.mtx_);
  int64_t bytes = 0;
  for (auto& s : rs.sets_) {
    std::lock_guard<std::mutex> slk(s->mtx);
    bytes += static_cast<int64_t>(s->set->allocatedSize());
  }
  return bytes;
#else
  return -1;
#endif
}

} // namespace mlx_kquant
