// Check that shadow and origin mappings are linear within application memory.
// Both runtime and instrumentation rely on linearity when they access a range
// of memory, e.g. a thread stack.

// RUN: %clang_dfsan %s -o %t && %run %t
// RUN: %clang_dfsan %s -mllvm -dfsan-track-origins=1 -o %t && %run %t

// XFAIL: target=aarch64{{.*}}

#include <assert.h>
#include <sanitizer/dfsan_interface.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

typedef uint64_t __attribute__((aligned(1))) unaligned_uint64_t;

static void CheckLinear(char *mid) {
  const int kSize = 128;
  char *beg = mid - kSize / 2;

  // Shadow: runtime set, then instrumented store across mid.
  dfsan_set_label(1, beg, kSize);
  for (int i = 0; i < kSize; ++i)
    assert(dfsan_read_label(beg + i, 1) == 1);

  uint64_t v = 0;
  dfsan_set_label(2, &v, sizeof(v));
  *(volatile unaligned_uint64_t *)(mid - 4) = v;
  for (int i = 0; i < kSize; ++i) {
    bool stored = beg + i >= mid - 4 && beg + i < mid + 4;
    assert(dfsan_read_label(beg + i, 1) == (stored ? 2 : 1));
  }

  // Origin: runtime set (outside [mid - 4, mid + 4)) and instrumented store.
  if (dfsan_get_track_origins()) {
    const dfsan_origin origin = dfsan_read_origin_of_first_taint(beg, 1);
    const dfsan_origin stored_origin =
        dfsan_read_origin_of_first_taint(mid - 4, 1);
    assert(origin);
    assert(stored_origin);
    assert(stored_origin != origin);
    for (int i = 0; i < kSize; ++i) {
      bool stored = beg + i >= mid - 4 && beg + i < mid + 4;
      assert(dfsan_read_origin_of_first_taint(beg + i, 1) ==
             (stored ? stored_origin : origin));
    }
  }
}

int main(void) {
  const uintptr_t kStep = 1ULL << 40;
  const size_t page_size = sysconf(_SC_PAGESIZE);
  int checked = 0;
  // The main thread stack is at the end of the address space.
  for (uintptr_t mid = kStep; mid < (uintptr_t)&checked; mid += kStep) {
    char *p = (char *)mmap((void *)(mid - page_size), 2 * page_size,
                           PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                           -1, 0);
    assert(p != MAP_FAILED);
    // The hint is ignored if this is not application memory, or it's in use.
    if (p + page_size == (char *)mid) {
      CheckLinear((char *)mid);
      ++checked;
    }
    munmap(p, 2 * page_size);
  }
  assert(checked);
  return 0;
}
