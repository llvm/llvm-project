// RUN: %clangxx_tsan -O1 %s -o %t && %run %t 2>&1 | FileCheck %s
#include "test.h"

const int kTestCount = 4;
typedef long long T;
typedef unsigned long long U;
T data[kTestCount];
T atomics[kTestCount];
T shared;

void *Thread(void *p) {
  __atomic_fetch_max(&shared, 2, __ATOMIC_RELAXED);
  __atomic_fetch_min(&shared, -2, __ATOMIC_RELAXED);
  __atomic_fetch_max((U *)&shared, 2, __ATOMIC_RELAXED);
  __atomic_fetch_min((U *)&shared, 2, __ATOMIC_RELAXED);
  for (int i = 0; i < kTestCount; i++) {
    barrier_wait(&barrier);
    switch (i) {
    case 0:
    case 1:
      while (__atomic_load_n(&atomics[i], __ATOMIC_ACQUIRE) == 0) {
      }
      break;
    case 2:
      // The operations below leave 0 unchanged, and only return -1 once they
      // read the value stored with release order by the main thread.
      while (__atomic_fetch_max(&atomics[2], -1, __ATOMIC_ACQUIRE) != -1) {
      }
      break;
    case 3:
      while (__atomic_fetch_min((U *)&atomics[3], -1, __ATOMIC_ACQUIRE) !=
             (U)-1) {
      }
      break;
    }
    data[i]++;
  }
  return 0;
}

int main() {
  barrier_init(&barrier, 2);
  pthread_t t;
  pthread_create(&t, 0, Thread, 0);
  __atomic_fetch_max(&shared, 1, __ATOMIC_RELAXED);
  __atomic_fetch_min(&shared, -1, __ATOMIC_RELAXED);
  __atomic_fetch_max((U *)&shared, 1, __ATOMIC_RELAXED);
  __atomic_fetch_min((U *)&shared, 1, __ATOMIC_RELAXED);
  for (int i = 0; i < kTestCount; i++) {
    barrier_wait(&barrier);
    // Let the other thread spin on the acquire while the release happens.
    usleep(100 * 1000);
    data[i] = 1;
    switch (i) {
    case 0:
      __atomic_fetch_max((U *)&atomics[0], 1, __ATOMIC_RELEASE);
      break;
    case 1:
      __atomic_fetch_min(&atomics[1], -1, __ATOMIC_RELEASE);
      break;
    case 2:
    case 3:
      __atomic_store_n(&atomics[i], -1, __ATOMIC_RELEASE);
      break;
    }
  }
  pthread_join(t, 0);
  fprintf(stderr, "DONE\n");
}

// CHECK-NOT: ThreadSanitizer: data race
// CHECK: DONE
