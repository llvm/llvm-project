// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple spirv64-amd-amdhsa -x hip -fclangir \
// RUN:            -fcuda-is-device -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR %s --input-file=%t.cir

// RUN: %clang_cc1 -triple spirv64-amd-amdhsa -x hip -fclangir \
// RUN:            -fcuda-is-device -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM %s --input-file=%t-cir.ll

// RUN: %clang_cc1 -triple spirv64-amd-amdhsa -x hip \
// RUN:            -fcuda-is-device -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM %s --input-file=%t.ll

// RUN: %clang_cc1 -triple spir64-unknown-unknown -x hip -fclangir \
// RUN:            -fcuda-is-device -emit-cir %s -o %t-spir.cir
// RUN: FileCheck --check-prefix=SPIR %s --input-file=%t-spir.cir

#define __device__ __attribute__((device))

// CIR-LABEL: @_Z12singlethreadPff
// CIR: cir.atomic.fetch add relaxed syncscope(single_thread) {{.*}} {cir.amdgpu_no_fine_grained_memory, cir.amdgpu_no_remote_memory} loc(
// LLVM-LABEL: @_Z12singlethreadPff
// LLVM: atomicrmw fadd {{.*}} syncscope("singlethread") monotonic, align 4, !amdgpu.no.fine.grained.memory !{{[0-9]+}}, !amdgpu.no.remote.memory !{{[0-9]+}}{{$}}
// SPIR-LABEL: @_Z12singlethreadPff
// SPIR: cir.atomic.fetch add relaxed syncscope(system) {{.*}} -> !{{cir.float|s32i}} loc(
__device__ float singlethread(float *p, float v) {
  return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SINGLE);
}

// CIR-LABEL: @_Z9wavefrontPii
// CIR: cir.atomic.fetch add relaxed syncscope(wavefront) {{.*}} {cir.amdgpu_no_fine_grained_memory, cir.amdgpu_no_remote_memory} loc(
// LLVM-LABEL: @_Z9wavefrontPii
// LLVM: atomicrmw add {{.*}} syncscope("subgroup") monotonic, align 4, !amdgpu.no.fine.grained.memory !{{[0-9]+}}, !amdgpu.no.remote.memory !{{[0-9]+}}{{$}}
// SPIR-LABEL: @_Z9wavefrontPii
// SPIR: cir.atomic.fetch add relaxed syncscope(system) {{.*}} -> !{{cir.float|s32i}} loc(
__device__ int wavefront(int *p, int v) {
  return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_WVFRNT);
}

// CIR-LABEL: @_Z9workgroupPff
// CIR: cir.atomic.fetch add relaxed syncscope(workgroup) {{.*}} {cir.amdgpu_no_fine_grained_memory, cir.amdgpu_no_remote_memory} loc(
// LLVM-LABEL: @_Z9workgroupPff
// LLVM: atomicrmw fadd {{.*}} syncscope("workgroup") monotonic, align 4, !amdgpu.no.fine.grained.memory !{{[0-9]+}}, !amdgpu.no.remote.memory !{{[0-9]+}}{{$}}
// SPIR-LABEL: @_Z9workgroupPff
// SPIR: cir.atomic.fetch add relaxed syncscope(system) {{.*}} -> !{{cir.float|s32i}} loc(
__device__ float workgroup(float *p, float v) {
  return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_WRKGRP);
}

// CIR-LABEL: @_Z5agentPii
// CIR: cir.atomic.fetch add relaxed syncscope(device) {{.*}} {cir.amdgpu_no_fine_grained_memory, cir.amdgpu_no_remote_memory} loc(
// LLVM-LABEL: @_Z5agentPii
// LLVM: atomicrmw add {{.*}} syncscope("device") monotonic, align 4, !amdgpu.no.fine.grained.memory !{{[0-9]+}}, !amdgpu.no.remote.memory !{{[0-9]+}}{{$}}
// SPIR-LABEL: @_Z5agentPii
// SPIR: cir.atomic.fetch add relaxed syncscope(system) {{.*}} -> !{{cir.float|s32i}} loc(
__device__ int agent(int *p, int v) {
  return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_DEVICE);
}

// CIR-LABEL: @_Z6systemPff
// CIR: cir.atomic.fetch add relaxed syncscope(system) {{.*}} {cir.amdgpu_no_fine_grained_memory, cir.amdgpu_no_remote_memory} loc(
// LLVM-LABEL: @_Z6systemPff
// LLVM: atomicrmw fadd {{.*}} monotonic, align 4, !amdgpu.no.fine.grained.memory !{{[0-9]+}}, !amdgpu.no.remote.memory !{{[0-9]+}}{{$}}
// SPIR-LABEL: @_Z6systemPff
// SPIR: cir.atomic.fetch add relaxed syncscope(system) {{.*}} -> !{{cir.float|s32i}} loc(
__device__ float system(float *p, float v) {
  return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SYSTEM);
}

// CIR-LABEL: @_Z7cmpxchgPiii
// CIR: cir.atomic.cmpxchg {{.*}} syncscope(device) {{.*}} -> (!s32i, !cir.bool) loc(
// LLVM-LABEL: @_Z7cmpxchgPiii
// LLVM: cmpxchg {{.*}} syncscope("device") monotonic monotonic, align 4{{$}}
__device__ bool cmpxchg(int *p, int e, int d) {
  return __scoped_atomic_compare_exchange(p, &e, &d, /*weak=*/0, __ATOMIC_RELAXED,
                                              __ATOMIC_RELAXED,
                                              __MEMORY_SCOPE_DEVICE);
}
