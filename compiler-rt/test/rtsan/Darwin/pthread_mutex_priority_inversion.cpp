// RUN: %clangxx -fsanitize=realtime %s -O0 -g3 -o %t
// RUN: %env_rtsan_opts=detect_priority_inversion=0:halt_on_error=1 not %run %t inverted 2>&1 | FileCheck %s --check-prefix=DISABLED --implicit-check-not=priority-inverted --implicit-check-not=FAIL
// RUN: %env_rtsan_opts=detect_priority_inversion=1:halt_on_error=1 not %run %t inverted 2>&1 | FileCheck %s --check-prefix=INVERTED --implicit-check-not=FAIL
// RUN: %env_rtsan_opts=detect_priority_inversion=1:halt_on_error=1 not %run %t equal 2>&1 | FileCheck %s --check-prefix=EQUAL --implicit-check-not=priority-inverted --implicit-check-not=FAIL
// RUN: %env_rtsan_opts=detect_priority_inversion=1:halt_on_error=1 not %run %t higher-owner 2>&1 | FileCheck %s --check-prefix=HIGHER --implicit-check-not=priority-inverted --implicit-check-not=FAIL
// RUN: %env_rtsan_opts=detect_priority_inversion=1:halt_on_error=1 %run %t outside-realtime 2>&1 | FileCheck %s --check-prefix=OUTSIDE --implicit-check-not=ERROR --implicit-check-not=FAIL
// RUN: %env_rtsan_opts=detect_priority_inversion=1:priority_inversion_map_entry_count=1:halt_on_error=false %run %t map-growth 2>&1 | FileCheck %s --check-prefix=MAP --implicit-check-not=FAIL

// UNSUPPORTED: ios

#include <atomic>
#include <chrono>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Check(Cond)                                                            \
  do {                                                                         \
    if (!(Cond)) {                                                             \
      fprintf(stderr, "FAIL: %s\n", #Cond);                                    \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static std::atomic<bool> mutex_locked{false};

static void *LowPriorityThread(void *) {
  pthread_mutex_lock(&mutex);
  mutex_locked.store(true);

  const auto timeout =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
  while (std::chrono::steady_clock::now() < timeout)
    sched_yield();

  pthread_mutex_unlock(&mutex);
  return nullptr;
}

struct LockRequest {
  bool realtime;
};

static void LockInRealtimeContext() [[clang::nonblocking]] {
  pthread_mutex_lock(&mutex);
}

static void LockOutsideRealtimeContext() { pthread_mutex_lock(&mutex); }

static void *RequesterThread(void *arg) {
  const LockRequest &request = *static_cast<LockRequest *>(arg);
  if (request.realtime)
    LockInRealtimeContext();
  else
    LockOutsideRealtimeContext();
  pthread_mutex_unlock(&mutex);
  return nullptr;
}

static pthread_t CreateThread(void *(*start)(void *), void *arg, int priority) {
  pthread_attr_t attr;
  Check(pthread_attr_init(&attr) == 0);
  Check(pthread_attr_setinheritsched(&attr, PTHREAD_EXPLICIT_SCHED) == 0);
  Check(pthread_attr_setschedpolicy(&attr, SCHED_OTHER) == 0);

  sched_param param = {};
  param.sched_priority = priority;
  Check(pthread_attr_setschedparam(&attr, &param) == 0);

  pthread_t thread;
  Check(pthread_create(&thread, &attr, start, arg) == 0);
  Check(pthread_attr_destroy(&attr) == 0);
  return thread;
}

static void RunLockScenario(int owner_priority, bool realtime) {
  pthread_t owner = CreateThread(LowPriorityThread, nullptr, owner_priority);

  while (!mutex_locked.load())
    sched_yield();

  const int min_priority = sched_get_priority_min(SCHED_OTHER);
  const int max_priority = sched_get_priority_max(SCHED_OTHER);
  Check(min_priority != -1);
  Check(max_priority != -1);
  Check(min_priority < max_priority);
  LockRequest request{realtime};
  const int requester_priority =
      min_priority + (max_priority - min_priority) / 2;
  pthread_t requester =
      CreateThread(RequesterThread, &request, requester_priority);

  Check(pthread_join(requester, nullptr) == 0);
  Check(pthread_join(owner, nullptr) == 0);
}

// Creates more entries in the map to force it to grow
// The goal here is that we don't ever report the internal mmap
static void RunMapGrowthScenario() [[clang::nonblocking]] {
  pthread_mutex_t growth_mutexes[4096];
  for (pthread_mutex_t &entry : growth_mutexes)
    Check(pthread_mutex_init(&entry, nullptr) == 0);

  for (pthread_mutex_t &entry : growth_mutexes)
    pthread_mutex_lock(&entry);

  for (pthread_mutex_t &entry : growth_mutexes) {
    Check(pthread_mutex_unlock(&entry) == 0);
    Check(pthread_mutex_destroy(&entry) == 0);
  }
  fprintf(stderr, "PASS: map growth\n");
}

int main(int argc, char **argv) {
  Check(argc == 2);

  const int min_priority = sched_get_priority_min(SCHED_OTHER);
  const int max_priority = sched_get_priority_max(SCHED_OTHER);
  Check(min_priority != -1);
  Check(max_priority != -1);
  Check(min_priority < max_priority);
  const int requester_priority =
      min_priority + (max_priority - min_priority) / 2;

  if (strcmp(argv[1], "inverted") == 0) {
    RunLockScenario(min_priority, true);
  } else if (strcmp(argv[1], "equal") == 0) {
    RunLockScenario(requester_priority, true);
  } else if (strcmp(argv[1], "higher-owner") == 0) {
    RunLockScenario(max_priority, true);
  } else if (strcmp(argv[1], "outside-realtime") == 0) {
    RunLockScenario(min_priority, false);
    fprintf(stderr, "PASS: outside real-time context\n");
  } else if (strcmp(argv[1], "map-growth") == 0) {
    RunMapGrowthScenario();
  } else {
    Check(false);
  }

  return 0;
}

// DISABLED: ERROR: RealtimeSanitizer: unsafe-library-call
// DISABLED-NEXT: Intercepted call to real-time unsafe function `pthread_mutex_lock` in real-time context!

// INVERTED: ERROR: RealtimeSanitizer: priority-inverted
// INVERTED-NEXT: Thread {{[0-9]+}} with priority 31 attempted to lock `pthread_mutex_lock` held by thread {{[0-9]+}} with priority 15 in real-time context!

// EQUAL: ERROR: RealtimeSanitizer: unsafe-library-call
// EQUAL-NEXT: Intercepted call to real-time unsafe function `pthread_mutex_lock` in real-time context!

// HIGHER: ERROR: RealtimeSanitizer: unsafe-library-call
// HIGHER-NEXT: Intercepted call to real-time unsafe function `pthread_mutex_lock` in real-time context!

// OUTSIDE: PASS: outside real-time context

// MAP: ERROR: RealtimeSanitizer: unsafe-library-call
// MAP-NEXT: Intercepted call to real-time unsafe function `pthread_mutex_lock` in real-time context!
// MAP-NOT: mmap
// MAP-NOT: alloc
// MAP: PASS: map growth
