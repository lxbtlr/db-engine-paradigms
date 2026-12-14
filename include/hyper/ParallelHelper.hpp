#pragma once
#include "common/runtime/Query.hpp"
#include "common/runtime/Stack.hpp"
#include <deque>
#include <tbb/tbb.h>
#include "hyper/NumaTrace.hpp"
#ifdef NUMA_SHARD
#include "common/runtime/Concurrency.hpp"
#include "common/runtime/Database.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <sched.h>
#include <vector>
#endif

#ifndef CFG_MORSEL_SIZE
#define CFG_MORSEL_SIZE 10000
#endif
static const size_t morselSize = CFG_MORSEL_SIZE;

struct ProcessingResources {
   std::vector<runtime::Worker> workers;
   std::unique_ptr<runtime::Query> query;
};

inline ProcessingResources initQuery(size_t nrThreads) {
   ProcessingResources r;
   r.query = std::make_unique<runtime::Query>();
   r.query->result = std::make_unique<runtime::BlockRelation>();
   runtime::Barrier b(nrThreads);
   r.workers.resize(nrThreads);

   NT_SCOPE("initQuery");
   tbb::parallel_for(size_t(0), nrThreads, size_t(1), [&](auto i) {
      NT_TASK();
      auto& worker = r.workers[i];
      // save thread local worker pointer
      worker.previousWorker = runtime::this_worker;
      // use this worker resource
      runtime::this_worker = &worker;
      r.query->participate();
      b.wait();
   });
   return r;
}

inline void leaveQuery(size_t nrThreads) {
   runtime::Barrier b(nrThreads);
   NT_SCOPE("leaveQuery");
   tbb::parallel_for(size_t(0), nrThreads, size_t(1), [&](auto) {
      NT_TASK();
      // reset thread local worker pointer
      runtime::this_worker = runtime::this_worker->previousWorker;
      b.wait();
   });
}

#define PARALLEL_SCAN(N, ENTRIES, BLOCK)                                       \
   NT_SCOPE_TMP("PARALLEL_SCAN"),                                              \
   tbb::parallel_for(tbb::blocked_range<size_t>(0, N, morselSize),             \
                     [&](const tbb::blocked_range<size_t>& r) {                \
                        NT_TASK();                                             \
                        auto& entries = ENTRIES.local();                       \
                        for (auto i = r.begin(), end = r.end(); i != end; ++i) \
                           BLOCK                                               \
                     })

template <typename E, typename L>
void parallel_scan(size_t n, E& entriesGlobal, L& cb) {
   NT_SCOPE("parallel_scan");
   tbb::parallel_for(tbb::blocked_range<size_t>(0, n, morselSize),
                     [&](const tbb::blocked_range<size_t>& r) {
                        NT_TASK();
                        auto& entries = entriesGlobal.local();
                        for (auto i = r.begin(), end = r.end(); i != end; ++i)
                           cb(i, entries);
                     });
}

#define PARALLEL_SELECT(N, ENTRIES, BLOCK)                                     \
   (NT_SCOPE_TMP("PARALLEL_SELECT"),                                           \
   tbb::parallel_reduce(                                                       \
       tbb::blocked_range<size_t>(0, N, morselSize), 0,                        \
       [&](const tbb::blocked_range<size_t>& r, const size_t& f) {             \
          NT_TASK();                                                           \
          auto& entries = ENTRIES.local();                                     \
          auto found = f;                                                      \
          for (size_t i = r.begin(), end = r.end(); i != end; ++i) BLOCK       \
          return found;                                                        \
       },                                                                      \
       [](const size_t& a, const size_t& b) { return a + b; }))

#ifdef NUMA_SHARD
/// ETS element that records the region of the thread that created it (ETS
/// creates an element in local() on its owner thread), so the NUMA helpers can
/// hand it to a thread of that region.
template <typename T> struct RegionTagged : T {
   size_t region = runtime::regionOfCpu(static_cast<size_t>(sched_getcpu()));
};
#endif

/// Thread-local entry stacks of a hash-table build (input of parallel_insert).
/// Under NUMA_SHARD each stack carries its owner's region.
template <typename Entry>
#ifdef NUMA_SHARD
using EntryStacks =
    tbb::enumerable_thread_specific<RegionTagged<runtime::Stack<Entry>>>;
#else
using EntryStacks = tbb::enumerable_thread_specific<runtime::Stack<Entry>>;
#endif

template <typename E, typename HT> void parallel_insert(E& entries, HT& ht) {
#ifdef NUMA_SHARD
   static_assert(sizeof(E) == 0,
                 "under NUMA_SHARD, declare build stacks as EntryStacks<Entry>");
#endif
   NT_SCOPE("parallel_insert");
   tbb::parallel_for(entries.range(), [&ht](const auto& r) {
      NT_TASK();
      for (auto& entries : r) ht.insertAll(entries);
   });
}

#ifdef NUMA_SHARD
/// Extract per-shard column pointers for a NUMA-sharded relation.
/// Inactive regions (empty shards) get nullptr — the scan helpers never
/// dereference them because shardTuples[r] == 0 for those regions.
template <typename T>
std::array<const T*, runtime::NUM_NUMA_REGIONS>
numaShardPtrs(const runtime::Relation& rel, const std::string& attr) {
   std::array<const T*, runtime::NUM_NUMA_REGIONS> ptrs;
   for (size_t r = 0; r < runtime::NUM_NUMA_REGIONS; ++r) {
      auto it = rel.numaShards[r].columns.find(attr);
      ptrs[r] = (it != rel.numaShards[r].columns.end())
                    ? static_cast<const T*>(it->second)
                    : nullptr;
   }
   return ptrs;
}

/// Per-node morsel counter, cache-line padded to avoid false sharing.
struct alignas(64) PaddedAtomicPos {
   std::atomic<size_t> pos{0};
};

#ifndef CFG_NUMA_STEAL_GATE_US
#define CFG_NUMA_STEAL_GATE_US 150
#endif
/// Steal gate: a launcher task steals from region r only once r has an
/// arrived participant or this long after the dispatch started. Default
/// 150 us: the p90 of the latest region's first arrival in the step-0
/// trace at physical-core counts (dubliner 88 threads: 88-114 us, median
/// 58 us; manchego 16 threads: 7-30 us). Env NUMA_STEAL_GATE_US overrides it.
inline uint64_t numaStealGateNs() {
   static const uint64_t ns = [] {
      const char* v = std::getenv("NUMA_STEAL_GATE_US");
      return uint64_t(v ? std::atoll(v) : CFG_NUMA_STEAL_GATE_US) * 1000;
   }();
   return ns;
}

inline void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
   __builtin_ia32_pause();
#elif defined(__aarch64__)
   asm volatile("yield");
#endif
}

/// Shared state of one numa_* dispatch: items per region (morsels, stacks),
/// claim counters, participants arrived per region, start time.
struct NumaDispatch {
   static constexpr size_t N = runtime::NUM_NUMA_REGIONS;
   std::array<size_t, N> items;
   std::array<PaddedAtomicPos, N> pos;
   std::array<PaddedAtomicPos, N> arrived;
   std::chrono::steady_clock::time_point t0;
   explicit NumaDispatch(const std::array<size_t, N>& it)
       : items(it), t0(std::chrono::steady_clock::now()) {}
};

/// Dispatch state of one launcher task of the numa_* helpers: its home
/// region (region of the CPU it runs on) and intra-region rank, the
/// ring-and-rank steal order (as vectorwise::Scan), and claiming of items
/// with the steal gate. Never blocks: a gated region opens at the latest
/// numaStealGateNs() after the dispatch started.
class NumaCursor {
   static constexpr size_t N = runtime::NUM_NUMA_REGIONS;
   NumaDispatch& d;
   std::array<size_t, N> stealOrder;
   size_t si = 0;          // first steal-order index not known exhausted
   uint64_t exhausted = 0; // bit k: stealOrder[k] has no items left
   bool gateOpen = false;
#ifdef NUMA_DEBUG
   numa_trace::Task ntTask;
   std::array<size_t, N> ntTaken{};
   uint64_t ntWaitNs = 0;
#endif

   bool open(size_t n) {
      if (gateOpen || d.arrived[n].pos.load(std::memory_order_relaxed) > 0)
         return true;
      gateOpen = std::chrono::steady_clock::now() - d.t0 >=
                 std::chrono::nanoseconds(numaStealGateNs());
      return gateOpen;
   }

 public:
   size_t home;

   explicit NumaCursor(NumaDispatch& dispatch) : d(dispatch) {
      // Home is the region of the CPU this task runs on (PinningObserver
      // pins by arena slot), not derived from the slot number.
      size_t cpu = static_cast<size_t>(sched_getcpu());
      home = runtime::regionOfCpu(cpu);
      d.arrived[home].pos.fetch_add(1, std::memory_order_relaxed);
#ifdef NUMA_DEBUG
      ntTask = numa_trace::task();
#endif
      size_t rank;
#ifdef CPU_LAYOUT_CONTIGUOUS
      size_t slot =
          static_cast<size_t>(tbb::this_task_arena::current_thread_index());
#ifdef THREAD_PIN_PACKED
      rank = slot / runtime::PHYSICAL_CORES * runtime::CORES_PER_REGION +
             slot % runtime::PHYSICAL_CORES % runtime::CORES_PER_REGION;
#else
      rank = slot / runtime::NUM_NUMA_REGIONS;
#endif
#else
      // interleaved numbering (cpu c on region c % N): the CPU's index within
      // its region; equals the slot-based rank of both pinning layouts
      rank = cpu / runtime::NUM_NUMA_REGIONS;
#endif
      stealOrder[0] = home;
      if constexpr (N > 1) {
         for (size_t k = 0; k < N - 1; ++k)
            stealOrder[k + 1] = (home + 1 + ((rank + k) % (N - 1))) % N;
      }
   }
#ifdef NUMA_DEBUG
   ~NumaCursor() {
      numa_trace::morsels(nullptr, home, ntTask.region, ntTaken, ntWaitNs);
   }
#endif

   /// Claim the next item: home region first, then the other regions in
   /// steal order as their gate opens.
   bool next(size_t& node, size_t& item) {
#ifdef NUMA_DEBUG
      auto waitStart = std::chrono::steady_clock::time_point{};
#endif
      while (true) {
         bool pending = false;
         for (size_t k = si; k < N; ++k) {
            if (exhausted >> k & 1) continue;
            size_t n = stealOrder[k];
            if (d.items[n] == 0) {
               exhausted |= uint64_t(1) << k;
               continue;
            }
            if (k > 0 && !open(n)) {
               pending = true;
               continue;
            }
            size_t i = d.pos[n].pos.fetch_add(1, std::memory_order_relaxed);
            if (i < d.items[n]) {
               node = n;
               item = i;
#ifdef NUMA_DEBUG
               ntTaken[n]++;
               if (waitStart != decltype(waitStart){})
                  ntWaitNs += (std::chrono::steady_clock::now() - waitStart)
                                  .count();
#endif
               return true;
            }
            exhausted |= uint64_t(1) << k;
         }
         while (si < N && (exhausted >> si & 1)) ++si;
         if (!pending) return false;
#ifdef NUMA_DEBUG
         if (waitStart == decltype(waitStart){})
            waitStart = std::chrono::steady_clock::now();
#endif
         cpuRelax();
      }
   }
};

/// Run nrThreads launcher tasks over one dispatch, each with its own cursor.
/// simple_partitioner: one task per iteration, so a thread never holds a
/// second, unstarted launcher iteration (step-0 trace: up to 6 iterations on
/// one thread with the default partitioner at SMT thread counts).
template <typename F>
void numa_launch(size_t nrThreads, NumaDispatch& d, F f) {
   tbb::parallel_for(
       size_t(0), nrThreads, size_t(1),
       [&](size_t /*tid*/) {
          NumaCursor cursor(d);
          f(cursor);
       },
       tbb::simple_partitioner());
}

/// Morsels per shard of a NUMA-sharded relation.
inline std::array<size_t, runtime::NUM_NUMA_REGIONS>
numaMorsels(const runtime::Relation& rel, size_t morselSz) {
   std::array<size_t, runtime::NUM_NUMA_REGIONS> m;
   for (size_t r = 0; r < runtime::NUM_NUMA_REGIONS; ++r) {
      size_t t = rel.numaShards[r].tupleEnd - rel.numaShards[r].tupleBegin;
      m[r] = (t + morselSz - 1) / morselSz;
   }
   return m;
}

inline size_t numaShardTuples(const runtime::Relation& rel, size_t node) {
   return rel.numaShards[node].tupleEnd - rel.numaShards[node].tupleBegin;
}

/// NUMA-aware parallel scan with ring-and-rank work stealing.
/// Replaces tbb::parallel_for for sharded scan loops.
/// Body signature: void(size_t begin, size_t end, size_t node)
///   begin/end = shard-local tuple range (0-based within shard)
///   node      = NUMA region the morsel belongs to
template <typename Body>
void numa_parallel_scan(size_t nrThreads, const runtime::Relation& rel,
                        size_t morselSz, Body body) {
#ifdef NUMA_DEBUG
   numa_trace::Scope ntScope("numa_parallel_scan", true);
#endif
   NumaDispatch d(numaMorsels(rel, morselSz));
   numa_launch(nrThreads, d, [&](NumaCursor& cursor) {
      size_t node, m;
      while (cursor.next(node, m)) {
         size_t begin = m * morselSz;
         size_t end = std::min(begin + morselSz, numaShardTuples(rel, node));
         body(begin, end, node);
      }
   });
}

/// NUMA-aware parallel reduce with ring-and-rank work stealing.
/// Replaces tbb::parallel_reduce for sharded scan+aggregate loops.
/// Body signature: void(size_t begin, size_t end, size_t node, T& acc)
/// Combine signature: T(T a, T b)
template <typename T, typename Body, typename Combine>
T numa_parallel_reduce(size_t nrThreads, const runtime::Relation& rel,
                       size_t morselSz, T identity, Body body,
                       Combine combine) {
#ifdef NUMA_DEBUG
   numa_trace::Scope ntScope("numa_parallel_reduce", true);
#endif
   NumaDispatch d(numaMorsels(rel, morselSz));
   tbb::enumerable_thread_specific<T> locals(identity);
   numa_launch(nrThreads, d, [&](NumaCursor& cursor) {
      T& acc = locals.local();
      size_t node, m;
      while (cursor.next(node, m)) {
         size_t begin = m * morselSz;
         size_t end = std::min(begin + morselSz, numaShardTuples(rel, node));
         body(begin, end, node, acc);
      }
   });

   T result = identity;
   for (auto& local : locals)
      result = combine(result, local);
   return result;
}

/// Region-aware pass over region-tagged thread-local stacks: each non-empty
/// stack is one item of its owner's region; nrThreads launcher tasks take
/// their home region's stacks first, then steal in ring order (NumaCursor).
template <typename S, typename F>
void numa_for_each_stack(
    [[maybe_unused]] const char* name,
    tbb::enumerable_thread_specific<RegionTagged<S>>& stacks, F f) {
   constexpr size_t N = runtime::NUM_NUMA_REGIONS;
   std::array<std::vector<RegionTagged<S>*>, N> byRegion;
   for (auto& s : stacks)
      if (!s.empty()) byRegion[s.region].push_back(&s);
   std::array<size_t, N> items;
   for (size_t r = 0; r < N; ++r) items[r] = byRegion[r].size();
#ifdef NUMA_DEBUG
   numa_trace::Scope ntScope(name, true);
#endif
   NumaDispatch d(items);
   size_t nrThreads =
       static_cast<size_t>(tbb::this_task_arena::max_concurrency());
   numa_launch(nrThreads, d, [&](NumaCursor& cursor) {
      size_t node, i;
      while (cursor.next(node, i)) f(*byRegion[node][i]);
   });
}

/// Region-local hash-table insert: each stack is inserted by a thread of its
/// owner's region when one is free (Tectorwise's insertAllEntries has each
/// worker insert its own entries).
template <typename S, typename HT>
void parallel_insert(tbb::enumerable_thread_specific<RegionTagged<S>>& entries,
                     HT& ht) {
   numa_for_each_stack("parallel_insert", entries,
                       [&](auto& stack) { ht.insertAll(stack); });
}
#endif // NUMA_SHARD
