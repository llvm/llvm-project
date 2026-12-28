// Verifies that a failing realloc() leaves the original allocation untouched
// and reports no free hook for it.
//
// RUN: %clangxx_lsan %s -o %t
// RUN: %env_lsan_opts=detect_leaks=0:allocator_may_return_null=1 %run %t
// RUN: %env_lsan_opts=detect_leaks=0:allocator_may_return_null=0:symbolize=0 not %run %t 2>&1 | FileCheck %s
// REQUIRES: lsan-standalone

#include <sanitizer/allocator_interface.h>

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <sys/resource.h>

static void *g_freed;
static void *g_alloced;

static void OnMalloc(const volatile void *ptr, size_t) {
  g_alloced = (void *)ptr;
}

static void OnFree(const volatile void *ptr) { g_freed = (void *)ptr; }

int main() {
  const size_t kSize = 100;
  char *p = (char *)malloc(kSize);
  assert(p);
  memset(p, 'a', kSize);

  int installed = __sanitizer_install_malloc_and_free_hooks(OnMalloc, OnFree);
  assert(installed);

  // Disallow further mmaps so realloc() fails inside the allocator rather than
  // being rejected up front by max_allocation_size_mb.
  rlimit rl;
  int res = getrlimit(RLIMIT_AS, &rl);
  assert(res == 0);
  rl.rlim_cur = 0;
  res = setrlimit(RLIMIT_AS, &rl);
  assert(res == 0);

  void *q = realloc(p, 512UL << 20);
  assert(q == nullptr);

  assert(g_freed == nullptr);
  assert(g_alloced == nullptr);

  assert(__sanitizer_get_ownership(p));
  assert(__sanitizer_get_allocated_size(p) == kSize);
  for (size_t i = 0; i < kSize; ++i)
    assert(p[i] == 'a');

  free(p);
  assert(g_freed == p);
  return 0;
}

// CHECK: ERROR: LeakSanitizer: out of memory: allocator is trying to allocate 0x20000000 bytes
