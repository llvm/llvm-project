// RUN: %libomptarget-compilexx-generic -fopenmp-version=61
// RUN: %libomptarget-run-generic
// REQUIRES: gpu
// XFAIL: intelgpu

// The dynamic request alone fits. The runtime's static team state pushes
// the total over the limit, so use the requested fallback before launch.
#include <omp.h>
#include <stdio.h>

int main() {
  size_t Size = omp_get_gprivate_limit(0, omp_access_cgroup) - 1;
  int Fallback = 0;
#pragma omp target device(0) dyn_groupprivate(fallback(default_mem) : Size)    \
    map(from : Fallback)
  {
    Fallback = omp_get_dyn_gprivate_ptr(0) &&
               !omp_get_dyn_gprivate_nofb_ptr(0) &&
               omp_get_dyn_gprivate_size() == Size &&
               omp_get_dyn_gprivate_memspace() == omp_default_mem_space;
  }
  if (!Fallback)
    printf("Expected default memory fallback for %zu bytes\n", Size);
  return !Fallback;
}
