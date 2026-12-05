//===--- rtsan_mutex_priority.cpp - Realtime Sanitizer ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "rtsan/rtsan_mutex_priority.h"

#include "rtsan/rtsan.h"
#include "rtsan/rtsan_diagnostics.h"
#include "rtsan/rtsan_flags.h"
#include "rtsan_context.h"

#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_dense_map.h"
#include "sanitizer_common/sanitizer_mutex.h"
#include "sanitizer_common/sanitizer_placement_new.h"

#include <pthread.h>

using namespace __sanitizer;
using namespace __rtsan;

namespace {
struct LockState {
  ThreadID owner;
  int owner_priority;
  uptr lock_ref_count;
};
} // namespace

using MutexStateMap = DenseMap<uptr, LockState>;
alignas(MutexStateMap) static char mutex_states_storage[sizeof(MutexStateMap)];
static MutexStateMap *mutex_states = nullptr;
static StaticSpinMutex mutex_states_lock{};

static MutexStateMap *GetMutexStateMap() {
  CHECK(flags().detect_priority_inversion);
  CHECK(mutex_states);
  return mutex_states;
}

void __rtsan::InitializeMutexPriority() {
  if (!flags().detect_priority_inversion)
    return;

  CHECK(!mutex_states);
  CHECK_GE(flags().priority_inversion_map_entry_count, 0);
  mutex_states = new (mutex_states_storage)
      MutexStateMap(flags().priority_inversion_map_entry_count);
}

LockActionInfo __rtsan::BeforeLockAction(void *mutex) {
  if (!flags().detect_priority_inversion || !__rtsan_is_initialized())
    return {};

  LockActionInfo lock_action{};
  ThreadID requester{};
  {
    // TODO:
    // There are a few possible syscalls here
    // GetTid() -> pthread_self() or similar
    // pthread_self()
    // pthread_attr_getschedparam -> ??
    __rtsan::ScopedBypass sb{GetContextForThisThread()};

    int policy;
    struct sched_param param;
    if (pthread_getschedparam(pthread_self(), &policy, &param) != 0) {
      return {};
    }

    lock_action.requester_priority = param.sched_priority;
    lock_action.is_tracked = true;

    requester = GetTid();
  }

  const uptr key = reinterpret_cast<uptr>(mutex);
  {
    SpinMutexLock lock(&mutex_states_lock);
    auto *state = GetMutexStateMap()->find(key);

    if (state) {
      // state has been found, this means someone else
      // has it locked
      const LockState &mutex_state = state->getSecond();
      if (mutex_state.owner_priority < lock_action.requester_priority) {
        lock_action.owner_priority = mutex_state.owner_priority;
        lock_action.owner = mutex_state.owner;
        ReportPriorityInversion(lock_action.owner, lock_action.owner_priority,
                                requester, lock_action.requester_priority);
      } else {
        ; // We will insert this into the map after the lock succeeds see
          // AfterLockAction
      }
    }

    return lock_action;
  }
}

void __rtsan::AfterLockAction(void *mutex, int result,
                              const LockActionInfo &lock_action) {
  if (result != 0 || !lock_action.is_tracked || !__rtsan_is_initialized())
    return;

  // TODO:
  // There are a few possible syscalls here
  // GetTid() -> pthread_self() or similar
  // try_emplace -> mmap or __mmap (covered by the max size flag)
  __rtsan::ScopedBypass sb{GetContextForThisThread()};

  const uptr key = reinterpret_cast<uptr>(mutex);
  const ThreadID owner = GetTid();
  {
    SpinMutexLock lock(&mutex_states_lock);

    auto [mutex_state_key_value, was_created] = GetMutexStateMap()->try_emplace(
        key,
        LockState{owner, lock_action.requester_priority, .lock_ref_count = 1});

    LockState &mutex_state = mutex_state_key_value->getSecond();

    if (was_created) {
      return;
    }

    // Already in the map, bump refcount
    ++mutex_state.lock_ref_count;
  }
}

void __rtsan::AfterMutexUnlock(void *mutex, int result) {
  if (result != 0 || !flags().detect_priority_inversion ||
      !__rtsan_is_initialized())
    return;

  const uptr key = reinterpret_cast<uptr>(mutex);

  {
    SpinMutexLock lock(&mutex_states_lock);
    auto *state = GetMutexStateMap()->find(key);

    // This should always exist within the map
    // if it doesn't, we don't have a paired lock to this unlock
    // To behave correctly on just a random unlock return without doing anything
    if (!state) {
      return;
    }

    auto &mutex_state = state->getSecond();
    if (--mutex_state.lock_ref_count == 0)
      GetMutexStateMap()->erase(key);
  }
}
