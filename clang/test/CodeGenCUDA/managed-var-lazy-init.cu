// Test that the CUDA managed runtime is initialized lazily on the first host
// access instead of eagerly in the module constructor, and that HIP is
// unaffected.

// RUN: echo "GPU binary" > %t.fatbin
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 \
// RUN:   -emit-llvm -o - -x cuda %s -fcuda-include-gpubinary %t.fatbin \
// RUN:   | FileCheck %s --check-prefix=HOST
//
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 \
// RUN:   -emit-llvm -fgpu-rdc -cuid=abc -o - -x cuda %s \
// RUN:   | FileCheck %s --check-prefix=RDC
//
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 \
// RUN:   -emit-llvm -o - -x hip %s \
// RUN:   | FileCheck %s --check-prefix=HIP

#include "Inputs/cuda.h"

__managed__ int g = 42;

__device__ __host__ int load_g() { return g; }

// The module constructor is registered with priority 101 so that the fatbin
// is registered before any user static initializer runs.
// HOST-DAG: @__cuda_managed_rt_inited = internal global i8 0
// HOST-DAG: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 101, ptr @__cuda_module_ctor, ptr null }]

// The first host access goes through the lazy initializer.
//      HOST: define {{.*}}@_Z6load_gv()
// HOST-NEXT: entry:
// HOST-NEXT:   call void @__cuda_init_managed_rt()
// HOST-NEXT:   %ld.managed = load ptr, ptr @g, align 4

//      HOST: define internal void @__cuda_init_managed_rt() {
// HOST-NEXT: entry:
// HOST-NEXT:   %0 = load i8, ptr @__cuda_managed_rt_inited, align 1
// HOST-NEXT:   %1 = icmp ne i8 %0, 0
// HOST-NEXT:   br i1 %1, label %exit, label %init
//      HOST: init:
// HOST-NEXT:   %gpubin.handle = load ptr, ptr @__cuda_gpubin_handle, align 8
// HOST-NEXT:   %2 = call i8 @__cudaInitModule(ptr %gpubin.handle)
// HOST-NEXT:   store i8 %2, ptr @__cuda_managed_rt_inited, align 1
// HOST-NEXT:   br label %exit
//      HOST: exit:
// HOST-NEXT:   ret void
// HOST-NEXT: }

// The module constructor only registers the fatbin and the globals; it must
// not call __cudaInitModule.
//      HOST: define internal void @__cuda_module_ctor() {
// HOST-NEXT: entry:
// HOST-NEXT:   %0 = call ptr @__cudaRegisterFatBinary
// HOST-NEXT:   store ptr %0, ptr @__cuda_gpubin_handle, align 8
// HOST-NEXT:   call void @__cuda_register_globals
// HOST-NEXT:   %1 = call i32 @atexit
// HOST-NEXT:   ret void
// HOST-NEXT: }

// With RDC the per-TU helper calls the hidden module-wide initializer emitted
// by clang-linker-wrapper, which is the only place that calls
// __cudaInitModule.
// RDC-DAG: @__cuda_managed_rt_inited = internal global i8 0
//      RDC: define {{.*}}@_Z6load_gv()
// RDC-NEXT: entry:
// RDC-NEXT:   call void @__cuda_init_managed_rt()
// RDC-NEXT:   %ld.managed = load ptr, ptr @g, align 4
//      RDC: define internal void @__cuda_init_managed_rt() {
// RDC-NEXT: entry:
// RDC-NEXT:   %0 = load i8, ptr @__cuda_managed_rt_inited, align 1
// RDC-NEXT:   %1 = icmp ne i8 %0, 0
// RDC-NEXT:   br i1 %1, label %exit, label %init
//      RDC: init:
// RDC-NEXT:   %2 = call i8 @__cuda_init_managed_rt_module()
// RDC-NEXT:   store i8 %2, ptr @__cuda_managed_rt_inited, align 1
// RDC-NEXT:   br label %exit
//      RDC: exit:
// RDC-NEXT:   ret void
// RDC-DAG: declare hidden i8 @__cuda_init_managed_rt_module()
// RDC-NOT: __cudaInitModule

// HIP keeps the old behavior: the module constructor is emitted with the
// default priority and no lazy initializer is generated.
// HIP-DAG: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @__hip_module_ctor, ptr null }]
// HIP-DAG: __hipRegisterManagedVar({{.*}}, ptr @g, ptr @g.managed
// HIP-NOT: __cuda_init_managed_rt
