// Tests that thread finish and munmap ending flush against an AppMem upper
// boundary (kMidAppMemEnd) do not pass an exclusive end address to
// MemToShadow() or MemToMeta().
// RUN: %clangxx_tsan -O1 %s -o %t && %run %t 2>&1 | FileCheck %s
// REQUIRES: linux, x86_64-target-arch

#include "test.h"
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

static void *ThreadFunc(void *arg) {
  volatile int x = 42;
  (void)x;
  return nullptr;
}

int main() {
  const uintptr_t kMidAppMemEnd = 0x5a0000000000ULL;
  const size_t page_size = sysconf(_SC_PAGESIZE);

#ifdef MAP_FIXED_NOREPLACE
  // Small mapping (exercises DontNeedShadowFor + MetaMap::FreeRange directly).
  void *small_addr = reinterpret_cast<void *>(kMidAppMemEnd - page_size);
  void *p = mmap(small_addr, page_size, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANON | MAP_FIXED_NOREPLACE, -1, 0);
  if (p == MAP_FAILED) {
    if (errno == EEXIST) {
      fprintf(stderr, "DONE\n");
      return 0;
    }
    perror("mmap small");
    return 1;
  }
  *reinterpret_cast<volatile char *>(p) = 1;
  if (munmap(p, page_size) != 0) {
    perror("munmap small");
    return 1;
  }

  // Large mapping (exercises MetaMap::ResetRange end-probing path).
  const size_t large_size = 16 * page_size;
  void *large_addr = reinterpret_cast<void *>(kMidAppMemEnd - large_size);
  void *large = mmap(large_addr, large_size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON | MAP_FIXED_NOREPLACE, -1, 0);
  if (large == MAP_FAILED) {
    if (errno == EEXIST) {
      fprintf(stderr, "DONE\n");
      return 0;
    }
    perror("mmap large");
    return 1;
  }
  *reinterpret_cast<volatile char *>(large) = 1;
  if (munmap(large, large_size) != 0) {
    perror("munmap large");
    return 1;
  }

  // Thread stack ending at kMidAppMemEnd (exercises ThreadFinish ->
  // DontNeedShadowFor and MetaMap::ResetRange).
  const size_t stack_size = 256 * 1024;
  void *stack_addr = reinterpret_cast<void *>(kMidAppMemEnd - stack_size);
  void *stack = mmap(stack_addr, stack_size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON | MAP_FIXED_NOREPLACE, -1, 0);
  if (stack == MAP_FAILED) {
    if (errno == EEXIST) {
      fprintf(stderr, "DONE\n");
      return 0;
    }
    perror("mmap stack");
    return 1;
  }

  pthread_attr_t attr;
  pthread_attr_init(&attr);
  if (pthread_attr_setstack(&attr, stack, stack_size) != 0) {
    perror("pthread_attr_setstack");
    return 1;
  }
  pthread_t th;
  if (pthread_create(&th, &attr, ThreadFunc, nullptr) != 0) {
    perror("pthread_create");
    return 1;
  }
  pthread_attr_destroy(&attr);
  if (pthread_join(th, nullptr) != 0) {
    perror("pthread_join");
    return 1;
  }
  if (munmap(stack, stack_size) != 0) {
    perror("munmap stack");
    return 1;
  }
#endif

  fprintf(stderr, "DONE\n");
  return 0;
}

// CHECK: DONE
