// Check that shadow and origin mappings are linear within application memory.
// Both runtime and instrumentation rely on linearity when they access a range
// of memory, e.g. a thread stack.

// RUN: %clangxx_msan -O0 %s -o %t && %run %t
// RUN: %clangxx_msan -O0 -fsanitize-memory-track-origins=2 %s -o %t && %run %t

// PowerPC64 supports only a part of high memory, and others are too small.
// UNSUPPORTED: target={{(hexagon|mips|powerpc64).*}}
// XFAIL: target=aarch64{{.*}}

#include <assert.h>
#include <sanitizer/msan_interface.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

typedef uint64_t __attribute__((aligned(1))) unaligned_uint64_t;

static void CheckLinear(char *mid) {
  const int kSize = 128;
  char *beg = mid - kSize / 2;

  // Shadow: runtime poison, then instrumented unpoison across mid.
  __msan_poison(beg, kSize);
  for (int i = 0; i < kSize; ++i)
    assert(__msan_test_shadow(beg + i, 1) == 0);

  *(volatile unaligned_uint64_t *)(mid - 4) = 0;
  for (int i = 0; i < kSize; ++i) {
    bool stored = beg + i >= mid - 4 && beg + i < mid + 4;
    assert(__msan_test_shadow(beg + i, 1) == (stored ? -1 : 0));
  }

  // Origin: runtime set, then instrumented poisoned store across mid.
  if (__msan_get_track_origins()) {
    const uint32_t kOrigin = 0x1234;
    __msan_set_origin(beg, kSize, kOrigin);
    for (int i = 0; i < kSize; ++i)
      assert(__msan_get_origin(beg + i) == kOrigin);

    uint64_t v = 0;
    __msan_poison(&v, sizeof(v));
    __msan_set_origin(&v, sizeof(v), 0x5678);
    *(volatile unaligned_uint64_t *)(mid - 4) = v;
    const uint32_t stored_origin = __msan_get_origin(mid - 4);
    assert(stored_origin && stored_origin != kOrigin);
    for (int i = 0; i < kSize; ++i) {
      bool stored = beg + i >= mid - 4 && beg + i < mid + 4;
      assert(__msan_test_shadow(beg + i, 1) == 0);
      assert(__msan_get_origin(beg + i) == (stored ? stored_origin : kOrigin));
    }
  }
}

int main() {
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
