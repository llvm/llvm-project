// RUN: %clang_cc1 -x hip %s -emit-llvm -o - -triple=spirv64-amd-amdhsa \
// RUN:   -fcuda-is-device | FileCheck %s

#include "Inputs/cuda.h"

// CHECK-LABEL: @_Z7hip_rmwPl
// CHECK: atomicrmw add ptr addrspace(4) {{.*}}, !noalias.addrspace ![[NO_PRIVATE:[0-9]+]]
__device__ long hip_rmw(long *p) {
  return __hip_atomic_fetch_add(p, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// CHECK-LABEL: @_Z11hip_cmpxchgPlS_l
// CHECK: cmpxchg ptr addrspace(4) {{.*}}, !noalias.addrspace ![[NO_PRIVATE]]
__device__ bool hip_cmpxchg(long *p, long *e, long d) {
  return __hip_atomic_compare_exchange_strong(p, e, d, __ATOMIC_RELAXED,
                                              __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT);
}

// CHECK: ![[NO_PRIVATE]] = !{i32 0, i32 1}
