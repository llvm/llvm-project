//===-- test.c ------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Test for Go runtime.
//
//===----------------------------------------------------------------------===//

#include <sys/mman.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

void __tsan_init(void **thr, void **proc, void (*cb)(long, void*));
void __tsan_fini();
void __tsan_map_shadow(void *addr, unsigned long size);
void __tsan_go_start(void *thr, void **chthr, void *pc);
void __tsan_go_end(void *thr);
void __tsan_proc_create(void **pproc);
void __tsan_proc_destroy(void *proc);
void __tsan_proc_wire(void *proc, void *thr);
void __tsan_proc_unwire(void *proc, void *thr);
void __tsan_read(void *thr, void *addr, void *pc);
void __tsan_write(void *thr, void *addr, void *pc);
void __tsan_func_enter(void *thr, void *pc);
void __tsan_func_exit(void *thr);
void __tsan_malloc(void *thr, void *pc, void *p, unsigned long sz);
void __tsan_free(void *p, unsigned long sz);
void __tsan_acquire(void *thr, void *addr);
void __tsan_release(void *thr, void *addr);
void __tsan_release_acquire(void *thr, void *addr);
void __tsan_release_merge(void *thr, void *addr);
#if defined(__SIZEOF_INT128__)
void __tsan_go_atomic128_load(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic128_store(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic128_compare_exchange(void* thr, void* cpc, void* pc,
                                          char* a);
#endif
void __tsan_go_atomic32_fetch_max(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic64_fetch_max(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic32_fetch_min(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic64_fetch_min(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic32_fetch_umax(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic64_fetch_umax(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic32_fetch_umin(void* thr, void* cpc, void* pc, char* a);
void __tsan_go_atomic64_fetch_umin(void* thr, void* cpc, void* pc, char* a);

void *current_proc;

void symbolize_cb(long cmd, void *ctx) {
  switch (cmd) {
  case 0:
    if (current_proc == 0)
      abort();
    *(void**)ctx = current_proc;
  }
}

/*
 * See lib/tsan/rtl/tsan_platform.h for details of what the memory layout
 * of Go programs looks like.  To prevent running over existing mappings,
 * we pick an address slightly inside the Go heap region.
 */
void *go_heap = (void *)0xC011110000;
char *buf0;

void foobar() {}
void barfoo() {}

typedef void (*go_atomic_fn)(void* thr, void* cpc, void* pc, char* a);

// Calls a Go max/min atomic operation on addr, which holds initial, and checks
// the old value it returns and the new value it stores.
int check_minmax(void* thr, char* addr, go_atomic_fn fn, int is64,
                 long long initial, long long operand, long long expected) {
  __attribute__((aligned(8))) char a[24];
  long long old, current;
  *(void**)a = addr;
  if (is64) {
    *(long long*)addr = initial;
    *(long long*)(a + 8) = operand;
    fn(thr, (char*)&barfoo + 1, (char*)&barfoo + 1, a);
    old = *(long long*)(a + 16);
    current = *(long long*)addr;
  } else {
    *(int*)addr = (int)initial;
    *(int*)(a + 8) = (int)operand;
    fn(thr, (char*)&barfoo + 1, (char*)&barfoo + 1, a);
    old = *(int*)(a + 16);
    current = *(int*)addr;
  }
  return old == initial && current == expected;
}

int main(void) {
  void *thr0 = 0;
  void *proc0 = 0;
  __tsan_init(&thr0, &proc0, symbolize_cb);
  current_proc = proc0;

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
  // Use correct go_heap for riscv64 sv39.
  if (65 - __builtin_clzl((unsigned long)__builtin_frame_address(0)) == 39) {
    go_heap = (void *)0x511100000;
  }
#endif

  // Allocate something resembling a heap in Go.
  buf0 = mmap(go_heap, 16384, PROT_READ | PROT_WRITE,
              MAP_PRIVATE | MAP_FIXED | MAP_ANON, -1, 0);
  if (buf0 == MAP_FAILED) {
    fprintf(stderr, "failed to allocate Go-like heap at %p; errno %d\n",
            go_heap, errno);
    return 1;
  }
  char *buf = (char*)((unsigned long)buf0 + (64<<10) - 1 & ~((64<<10) - 1));
  __tsan_map_shadow(buf, 4096);
  __tsan_malloc(thr0, (char*)&barfoo + 1, buf, 10);
  __tsan_free(buf, 10);
  __tsan_func_enter(thr0, (char*)&main + 1);
  __tsan_malloc(thr0, (char*)&barfoo + 1, buf, 10);
  __tsan_release(thr0, buf);
  __tsan_release_acquire(thr0, buf);
  __tsan_release_merge(thr0, buf);
  void *thr1 = 0;
  __tsan_go_start(thr0, &thr1, (char*)&barfoo + 1);
  void *thr2 = 0;
  __tsan_go_start(thr0, &thr2, (char*)&barfoo + 1);
  // Goroutine that exits without a single event.
  void *thr3 = 0;
  __tsan_go_start(thr0, &thr3, (char*)&barfoo + 1);
  __tsan_go_end(thr3);
  __tsan_func_exit(thr0);
  __tsan_func_enter(thr1, (char*)&foobar + 1);
  __tsan_func_enter(thr1, (char*)&foobar + 1);
  __tsan_write(thr1, buf, (char*)&barfoo + 1);
  __tsan_acquire(thr1, buf);
  __tsan_func_exit(thr1);
  __tsan_func_exit(thr1);
  __tsan_go_end(thr1);
  void *proc1 = 0;
  __tsan_proc_create(&proc1);
  current_proc = proc1;
  __tsan_func_enter(thr2, (char*)&foobar + 1);
  __tsan_read(thr2, buf, (char*)&barfoo + 1);
  __tsan_free(buf, 10);
  __tsan_func_exit(thr2);
  __tsan_go_end(thr2);
  __tsan_proc_destroy(proc1);
  current_proc = proc0;
#if defined(__SIZEOF_INT128__)
  {
    // Align `a` to 16 bytes so `a + 8` and `a + 24` are 8-byte aligned
    // (8 mod 16), matching the 8-byte alignment Go's runtime guarantees.
    __attribute__((aligned(16))) char a[64];
    __tsan_malloc(thr0, (char*)&barfoo + 1, buf, 16);
    *(void**)(a + 0) = buf;
    __builtin_memset(a + 8, 0x11, 16);
    __tsan_go_atomic128_store(thr0, (char*)&barfoo + 1, (char*)&barfoo + 1, a);
    __builtin_memset(a + 8, 0, 16);
    __tsan_go_atomic128_load(thr0, (char*)&barfoo + 1, (char*)&barfoo + 1, a);
    __builtin_memset(a + 24, 0x22, 16);
    __tsan_go_atomic128_compare_exchange(thr0, (char*)&barfoo + 1,
                                         (char*)&barfoo + 1, a);
    __tsan_free(buf, 16);
  }
#endif
  {
    // The operands -1 and 1 give different results for the signed and the
    // unsigned operations.
    static const struct {
      go_atomic_fn fn;
      int is64;
      long long expected;
    } minmax[] = {
        {__tsan_go_atomic32_fetch_max, 0, 1},
        {__tsan_go_atomic64_fetch_max, 1, 1},
        {__tsan_go_atomic32_fetch_min, 0, -1},
        {__tsan_go_atomic64_fetch_min, 1, -1},
        {__tsan_go_atomic32_fetch_umax, 0, -1},
        {__tsan_go_atomic64_fetch_umax, 1, -1},
        {__tsan_go_atomic32_fetch_umin, 0, 1},
        {__tsan_go_atomic64_fetch_umin, 1, 1},
    };
    __tsan_malloc(thr0, (char*)&barfoo + 1, buf, 8);
    for (unsigned i = 0; i < sizeof(minmax) / sizeof(minmax[0]); i++) {
      if (!check_minmax(thr0, buf, minmax[i].fn, minmax[i].is64, -1, 1,
                        minmax[i].expected)) {
        fprintf(stderr, "max/min atomic operation %u failed\n", i);
        return 1;
      }
    }
    __tsan_free(buf, 8);
  }
  __tsan_fini();
  return 0;
}
