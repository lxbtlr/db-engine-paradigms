#pragma once
#include "common/runtime/Concurrency.hpp"
#include <pthread.h>
#include <sched.h>
#include <tbb/task_arena.h>
#include <tbb/task_scheduler_observer.h>

/// Pins each TBB worker thread to a CPU using the same policy as
/// WorkerGroup::run (spread by default, packed with THREAD_PIN_PACKED).
class PinningObserver : public tbb::task_scheduler_observer {
public:
   explicit PinningObserver(tbb::task_arena& arena)
       : tbb::task_scheduler_observer(arena) {
      observe(true);
   }
   void on_scheduler_entry(bool /*is_worker*/) override {
      int slot = tbb::this_task_arena::current_thread_index();
      if (slot < 0) return;
      size_t target = runtime::cpuOfThread(static_cast<size_t>(slot));
#ifdef NUMA_SHARD
      // Skip the re-pin when the thread is already pinned to exactly the
      // target CPU. Keeping any CPU of the target's region instead would let
      // a thread keep its CPU after a slot change while the thread taking its
      // old slot is pinned there too: on a 1-region host this put the main
      // thread (still on Tectorwise's cpuOfThread(n-1)) and slot n-1 on one
      // CPU, and Q1's scan took 3x longer (trace: cpu_shared).
      cpu_set_t current;
      if (pthread_getaffinity_np(pthread_self(), sizeof(current), &current) ==
              0 &&
          CPU_COUNT(&current) == 1 && CPU_ISSET(target, &current))
         return;
#endif
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(target, &cpuset);
      pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
   }
   ~PinningObserver() override { observe(false); }
};
