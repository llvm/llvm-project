// RUN: %clang_cc1 -x hip %s -emit-llvm -o - -triple=amdgpu9.06-amd-amdhsa \
// RUN:   -fcuda-is-device -fnative-half-type \
// RUN:   -fnative-half-arguments-and-returns | FileCheck -check-prefixes=FUN,CHECK,SAFEIR %s

// RUN: %clang_cc1 -x hip %s -emit-llvm -o - -triple=amdgpu9.06-amd-amdhsa \
// RUN:   -fcuda-is-device -fnative-half-type \
// RUN:   -fnative-half-arguments-and-returns -munsafe-fp-atomics | FileCheck -check-prefixes=FUN,CHECK,UNSAFEIR %s

// RUN: %clang_cc1 -x hip %s -O3 -S -o - -triple=amdgpu11.00-amd-amdhsa \
// RUN:   -fcuda-is-device -fnative-half-type \
// RUN:   -fnative-half-arguments-and-returns | FileCheck -check-prefixes=FUN,SAFE %s

// RUN: %clang_cc1 -x hip %s -O3 -S -o - -triple=amdgpu9.42-amd-amdhsa \
// RUN:   -fcuda-is-device -fnative-half-type \
// RUN:   -fnative-half-arguments-and-returns -munsafe-fp-atomics \
// RUN:   | FileCheck -check-prefixes=FUN,UNSAFE %s

// REQUIRES: amdgpu-registered-target

#include "Inputs/cuda.h"
#include <stdatomic.h>

__global__ void ffp1(float *p) {
  // FUN-LABEL: @_Z4ffp1Pf
  // SAFEIR: atomicrmw fadd ptr %{{[^, ]+}}, float %{{[^, ]+}} monotonic, align 4, [[DEFMD:!amdgpu.no.fine.grained.memory ![0-9]+, !amdgpu.no.remote.memory ![0-9]+]]{{$}}
  // UNSAFEIR: atomicrmw fadd ptr %{{[^, ]+}}, float %{{[^, ]+}} monotonic, align 4, [[DENORM:!atomic.ignore.denormal.mode ![0-9]+]], [[DEFMD:!amdgpu.no.fine.grained.memory ![0-9]+, !amdgpu.no.remote.memory ![0-9]+]]{{$}}
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, float %{{[^, ]+}} monotonic, align 4, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmax ptr %{{[^, ]+}}, float %{{[^, ]+}} monotonic, align 4, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmin ptr %{{[^, ]+}}, float %{{[^, ]+}} monotonic, align 4, [[DEFMD]]{{$}}

  // Generic scoped atomics retain their scope and do not rule out private memory.
  // SAFEIR: atomicrmw fadd ptr %{{[^, ]+}}, float %{{[^, ]+}} syncscope("agent") monotonic, align 4, [[DEFMD]]{{$}}
  // UNSAFEIR: atomicrmw fadd ptr %{{[^, ]+}}, float %{{[^, ]+}} syncscope("agent") monotonic, align 4, [[DENORM]], [[DEFMD]]{{$}}
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, float %{{[^, ]+}} syncscope("workgroup") monotonic, align 4, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmax ptr %{{[^, ]+}}, float %{{[^, ]+}} syncscope("agent") monotonic, align 4, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmin ptr %{{[^, ]+}}, float %{{[^, ]+}} syncscope("workgroup") monotonic, align 4, [[DEFMD]]{{$}}

  // SAFE: global_atomic_add_f32
  // SAFE: global_atomic_cmpswap_b32
  // SAFE: global_atomic_max_f32
  // SAFE: global_atomic_min_f32
  // SAFE: global_atomic_add_f32
  // SAFE: global_atomic_cmpswap_b32
  // SAFE: global_atomic_max_f32
  // SAFE: global_atomic_min_f32

  // UNSAFE: global_atomic_add_f32
  // UNSAFE-COUNT-3: global_atomic_cmpswap{{[[:space:]]}}
  // UNSAFE: global_atomic_add_f32
  // UNSAFE-COUNT-3: global_atomic_cmpswap{{[[:space:]]}}

  __atomic_fetch_add(p, 1.0f, memory_order_relaxed);
  __atomic_fetch_sub(p, 1.0f, memory_order_relaxed);
  __atomic_fetch_max(p, 1.0f, memory_order_relaxed);
  __atomic_fetch_min(p, 1.0f, memory_order_relaxed);

  __scoped_atomic_fetch_add(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_DEVICE);
  __scoped_atomic_fetch_sub(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_WRKGRP);
  __scoped_atomic_fetch_max(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_DEVICE);
  __scoped_atomic_fetch_min(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_WRKGRP);
}

__global__ void ffp2(double *p) {
  // FUN-LABEL: @_Z4ffp2Pd
  // CHECK: atomicrmw fadd ptr %{{[^, ]+}}, double %{{[^, ]+}} monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double %{{[^, ]+}} monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmax ptr %{{[^, ]+}}, double %{{[^, ]+}} monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmin ptr %{{[^, ]+}}, double %{{[^, ]+}} monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fadd ptr %{{[^, ]+}}, double %{{[^, ]+}} syncscope("agent") monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double %{{[^, ]+}} syncscope("workgroup") monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmax ptr %{{[^, ]+}}, double %{{[^, ]+}} syncscope("agent") monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmin ptr %{{[^, ]+}}, double %{{[^, ]+}} syncscope("workgroup") monotonic, align 8, [[DEFMD]]{{$}}

  // SAFE-COUNT-8: global_atomic_cmpswap_b64

  // UNSAFE: global_atomic_add_f64
  // UNSAFE: global_atomic_cmpswap_x2
  // UNSAFE: global_atomic_max_f64
  // UNSAFE: global_atomic_min_f64
  // UNSAFE: global_atomic_add_f64
  // UNSAFE: global_atomic_cmpswap_x2
  // UNSAFE: global_atomic_max_f64
  // UNSAFE: global_atomic_min_f64

  __atomic_fetch_add(p, 1.0, memory_order_relaxed);
  __atomic_fetch_sub(p, 1.0, memory_order_relaxed);
  __atomic_fetch_max(p, 1.0, memory_order_relaxed);
  __atomic_fetch_min(p, 1.0, memory_order_relaxed);

  __scoped_atomic_fetch_add(p, 1.0, memory_order_relaxed,
                            __MEMORY_SCOPE_DEVICE);
  __scoped_atomic_fetch_sub(p, 1.0, memory_order_relaxed,
                            __MEMORY_SCOPE_WRKGRP);
  __scoped_atomic_fetch_max(p, 1.0, memory_order_relaxed,
                            __MEMORY_SCOPE_DEVICE);
  __scoped_atomic_fetch_min(p, 1.0, memory_order_relaxed,
                            __MEMORY_SCOPE_WRKGRP);
}

// AMDGPU lowers long double to the same IR type as double.
__global__ void ffp3(long double *p) {
  // FUN-LABEL: @_Z4ffp3Pe
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double %{{[^, ]+}} monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double %{{[^, ]+}} syncscope("workgroup") monotonic, align 8, [[DEFMD]]{{$}}
  __atomic_fetch_sub(p, 1.0L, memory_order_relaxed);
  __scoped_atomic_fetch_sub(p, 1.0L, memory_order_relaxed,
                            __MEMORY_SCOPE_WRKGRP);
}

__device__ double ffp4(double *p, float f) {
  // FUN-LABEL: @_Z4ffp4Pdf
  // CHECK: [[EXT:%[^ ]+]] = fpext contract float %{{[^ ]+}} to double
  // CHECK: store double [[EXT]], ptr addrspace(5) [[EXT_TMP:%[^, ]+]]
  // CHECK: [[EXT_VAL:%[^ ]+]] = load double, ptr addrspace(5) [[EXT_TMP]]
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double [[EXT_VAL]] monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: [[SCOPED_EXT:%[^ ]+]] = fpext contract float %{{[^ ]+}} to double
  // CHECK: store double [[SCOPED_EXT]], ptr addrspace(5) [[SCOPED_EXT_TMP:%[^, ]+]]
  // CHECK: [[SCOPED_EXT_VAL:%[^ ]+]] = load double, ptr addrspace(5) [[SCOPED_EXT_TMP]]
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double [[SCOPED_EXT_VAL]] syncscope("agent") monotonic, align 8, [[DEFMD]]{{$}}
  __atomic_fetch_sub(p, f, memory_order_relaxed);
  return __scoped_atomic_fetch_sub(p, f, memory_order_relaxed,
                                   __MEMORY_SCOPE_DEVICE);
}

__device__ double ffp5(double *p, int i) {
  // FUN-LABEL: @_Z4ffp5Pdi
  // CHECK: [[CONV:%[^ ]+]] = sitofp contract i32 %{{[^ ]+}} to double
  // CHECK: store double [[CONV]], ptr addrspace(5) [[CONV_TMP:%[^, ]+]]
  // CHECK: [[CONV_VAL:%[^ ]+]] = load double, ptr addrspace(5) [[CONV_TMP]]
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double [[CONV_VAL]] monotonic, align 8, [[DEFMD]]{{$}}
  // CHECK: [[SCOPED_CONV:%[^ ]+]] = sitofp contract i32 %{{[^ ]+}} to double
  // CHECK: store double [[SCOPED_CONV]], ptr addrspace(5) [[SCOPED_CONV_TMP:%[^, ]+]]
  // CHECK: [[SCOPED_CONV_VAL:%[^ ]+]] = load double, ptr addrspace(5) [[SCOPED_CONV_TMP]]
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, double [[SCOPED_CONV_VAL]] syncscope("agent") monotonic, align 8, [[DEFMD]]{{$}}
  __atomic_fetch_sub(p, i, memory_order_relaxed);
  return __scoped_atomic_fetch_sub(p, i, memory_order_relaxed,
                                   __MEMORY_SCOPE_DEVICE);
}

__global__ void ffp6(_Float16 *p) {
  // FUN-LABEL: @_Z4ffp6PDF16
  // CHECK: atomicrmw fadd ptr %{{[^, ]+}}, half %{{[^, ]+}} monotonic, align 2, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, half %{{[^, ]+}} monotonic, align 2, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmax ptr %{{[^, ]+}}, half %{{[^, ]+}} monotonic, align 2, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmin ptr %{{[^, ]+}}, half %{{[^, ]+}} monotonic, align 2, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fadd ptr %{{[^, ]+}}, half %{{[^, ]+}} syncscope("agent") monotonic, align 2, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fsub ptr %{{[^, ]+}}, half %{{[^, ]+}} syncscope("workgroup") monotonic, align 2, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmax ptr %{{[^, ]+}}, half %{{[^, ]+}} syncscope("agent") monotonic, align 2, [[DEFMD]]{{$}}
  // CHECK: atomicrmw fmin ptr %{{[^, ]+}}, half %{{[^, ]+}} syncscope("workgroup") monotonic, align 2, [[DEFMD]]{{$}}

  // SAFE-COUNT-8: global_atomic_cmpswap_b32
  // UNSAFE-COUNT-8: global_atomic_cmpswap{{[[:space:]]}}

  __atomic_fetch_add(p, 1.0, memory_order_relaxed);
  __atomic_fetch_sub(p, 1.0, memory_order_relaxed);
  __atomic_fetch_max(p, 1.0, memory_order_relaxed);
  __atomic_fetch_min(p, 1.0, memory_order_relaxed);

  __scoped_atomic_fetch_add(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_DEVICE);
  __scoped_atomic_fetch_sub(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_WRKGRP);
  __scoped_atomic_fetch_max(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_DEVICE);
  __scoped_atomic_fetch_min(p, 1.0f, memory_order_relaxed,
                            __MEMORY_SCOPE_WRKGRP);
}

// CHECK-LABEL: @_Z12test_cmpxchgPiii
// CHECK: cmpxchg ptr %{{[^, ]+}}, i32 %{{[^, ]+}}, i32 %{{[^, ]+}} acquire acquire, align 4{{$}}
// CHECK: cmpxchg weak ptr %{{[^, ]+}}, i32 %{{[^, ]+}}, i32 %{{[^, ]+}} acquire acquire, align 4{{$}}
// CHECK: cmpxchg ptr %{{[^, ]+}}, i32 %{{[^, ]+}}, i32 %{{[^, ]+}} syncscope("workgroup") monotonic monotonic, align 4{{$}}
// CHECK: cmpxchg weak ptr %{{[^, ]+}}, i32 %{{[^, ]+}}, i32 %{{[^, ]+}} syncscope("workgroup") monotonic monotonic, align 4{{$}}
__device__ int test_cmpxchg(int *ptr, int cmp, int desired) {
  __atomic_compare_exchange(ptr, &cmp, &desired, /*weak=*/false,
                            memory_order_acquire, memory_order_acquire);
  __atomic_compare_exchange_n(ptr, &cmp, desired, /*weak=*/true,
                              memory_order_acquire, memory_order_acquire);
  __scoped_atomic_compare_exchange_n(ptr, &cmp, desired, /*weak=*/false,
                                     memory_order_relaxed, memory_order_relaxed,
                                     __MEMORY_SCOPE_WRKGRP);
  return __scoped_atomic_compare_exchange_n(
      ptr, &cmp, desired, /*weak=*/true, memory_order_relaxed,
      memory_order_relaxed, __MEMORY_SCOPE_WRKGRP);
}
