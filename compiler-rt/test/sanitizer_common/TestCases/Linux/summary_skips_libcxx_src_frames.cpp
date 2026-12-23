// Check that frames from the C++ runtime libraries' own sources (libcxx/src/,
// libcxxabi/src/) are not used for the SUMMARY line, the same way frames from
// the C++ standard library headers (/include/c++/) are not. For example, when
// libc++ is linked statically, allocations made through std::allocator can go
// through a function defined in libcxx/src/ before reaching operator new.
//
// The helper below is compiled from a copy of this file placed under a
// libcxx/src/ directory, so that its debug info points there.

// RUN: rm -rf %t.dir && mkdir -p %t.dir/libcxx/src
// RUN: cp %s %t.dir/libcxx/src/helper.cpp
// RUN: %clangxx -O0 -g -DHELPER -c %t.dir/libcxx/src/helper.cpp -o %t.helper.o
// RUN: %clangxx -O0 -g %s %t.helper.o -o %t
// RUN: %env_tool_opts=allocator_may_return_null=0 not %run %t 2>&1 | FileCheck %s

// UBSAN has no allocator.
// UNSUPPORTED: ubsan

// REQUIRES: x86_64-target-arch

#include <stdio.h>
#include <stdlib.h>

extern "C" void *allocate_from_libcxx_src(size_t size);

#ifdef HELPER

extern "C"
    __attribute__((noinline)) void *allocate_from_libcxx_src(size_t size) {
  void *p = malloc(size);
  // Prevent this from becoming a tail call.
  __asm__ volatile("" : : "r"(p) : "memory");
  return p;
}

#else

int main(int argc, char **argv) {
  // The maximum value of all supported sanitizers (search for
  // kMaxAllowedMallocSize). For ASan + LSan, ASan limit is used.
  constexpr size_t kMaxAllowedMallocSizePlusOne = (1ULL << 40) + 1;

  void *p = allocate_from_libcxx_src(kMaxAllowedMallocSizePlusOne);
  fprintf(stderr, "x: %p\n", p);
  return 0;
}

#endif

// CHECK: #{{[0-9]+.*}}libcxx/src/helper.cpp
// CHECK: {{SUMMARY: .*Sanitizer: allocation-size-too-big .*summary_skips_libcxx_src_frames.cpp.*}} in main
