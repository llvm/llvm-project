// Under unified shared memory a declare-target global's own storage is
// registered next to its reference pointer. Unloading its library must drop
// that registration too, or the host address stays "present" after the library
// is gone and a reload finds the stale entry.

// clang-format off
// RUN: %libomptarget-compile-generic -DSHARED -fPIC -shared -o %t.so && %libomptarget-compile-generic -o %t -ldl && %libomptarget-run-generic %t.so 2>&1 | %fcheck-generic
// clang-format on

// REQUIRES: unified_shared_memory

#pragma omp requires unified_shared_memory

#ifdef SHARED
int Global[4] = {10, 10, 10, 10};
#pragma omp declare target(Global)

int bump(int Add) {
  int Result = -1;
#pragma omp target map(from : Result)
  {
    Global[1] += Add;
    Result = Global[1];
  }
  return Result;
}

void *addr(void) { return &Global[1]; }
#else
#include <dlfcn.h>
#include <omp.h>
#include <stdio.h>

int main(int argc, char **argv) {
  int Dev = omp_get_default_device();
  for (int Iter = 0; Iter < 2; ++Iter) {
    void *Handle = dlopen(argv[1], RTLD_NOW);
    if (!Handle) {
      printf("dlopen() failed: %s\n", dlerror());
      return 1;
    }
    int (*Bump)(int) = (int (*)(int))dlsym(Handle, "bump");
    void *(*Addr)(void) = (void *(*)(void))dlsym(Handle, "addr");

    printf("iter %d: bump=%d\n", Iter, Bump(5));
    void *GlobalAddr = Addr();
    printf("iter %d: present=%d\n", Iter,
           omp_target_is_present(GlobalAddr, Dev));

    if (dlclose(Handle)) {
      printf("dlclose() failed: %s\n", dlerror());
      return 1;
    }
    printf("iter %d: after unload present=%d\n", Iter,
           omp_target_is_present(GlobalAddr, Dev));
  }
  printf("DONE.\n");
  return 0;
}
// CHECK: iter 0: bump=15
// CHECK: iter 0: present=1
// CHECK: iter 0: after unload present=0
// CHECK: iter 1: bump=15
// CHECK: iter 1: present=1
// CHECK: iter 1: after unload present=0
// CHECK: DONE.
#endif
