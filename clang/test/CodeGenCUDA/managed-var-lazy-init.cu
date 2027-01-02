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
//
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 -fgpu-rdc \
// RUN:   --cuda-emit-nvcc-abi -emit-llvm -o - -x cuda %s \
// RUN:   -fcuda-include-gpubinary %t.fatbin \
// RUN:   | FileCheck %s --check-prefix=NVCCABI
//
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 -foffload-via-llvm \
// RUN:   -emit-llvm -o - -x cuda %s \
// RUN:   | FileCheck %s --check-prefix=OFFLOAD
//
// RUN: %clang_cc1 -triple nvptx -fcuda-is-device -std=c++11 \
// RUN:   -emit-llvm -o - -x cuda %s \
// RUN:   | FileCheck %s --check-prefix=DEV
//
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 \
// RUN:   -emit-llvm -o - -x cuda %s \
// RUN:   | FileCheck %s --check-prefix=HOSTONLY
//
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 -fgpu-rdc \
// RUN:   --cuda-emit-nvcc-abi -emit-llvm -o - -x cuda %s \
// RUN:   | FileCheck %s --check-prefix=HOSTONLY

#include "Inputs/cuda.h"

__managed__ int g = 42;
// Defined but never used in device code; still kept in @llvm.compiler.used.
__managed__ int unused_g = 5;

__device__ __host__ int load_g() { return g; }

// HOST-DAG: @__cuda_managed_rt_inited = internal global i8 0

// The first host access goes through the lazy initializer.
//      HOST: define {{.*}}@_Z6load_gv()
// HOST-NEXT: entry:
// HOST-NEXT:   call void @__cuda_init_managed_rt()
// HOST-NEXT:   %ld.managed = load ptr, ptr @g, align 4

//      HOST: define internal void @__cuda_init_managed_rt() #[[HOST_ATTR:[0-9]+]] {
// HOST-NEXT: entry:
// HOST-NEXT:   %0 = load atomic i8, ptr @__cuda_managed_rt_inited acquire, align 1
// HOST-NEXT:   %1 = icmp ne i8 %0, 0
// HOST-NEXT:   br i1 %1, label %exit, label %init
//      HOST: init:
// HOST-NEXT:   %gpubin.handle = load ptr, ptr @__cuda_gpubin_handle, align 8
// HOST-NEXT:   %2 = call i8 @__cudaInitModule(ptr %gpubin.handle)
// HOST-NEXT:   store atomic i8 %2, ptr @__cuda_managed_rt_inited release, align 1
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
// HOST: attributes #[[HOST_ATTR]] = { {{.*}}nounwind{{.*}} }

// With RDC each TU has its own local handle slot populated by OffloadWrapper
// through an OffloadGlobalHandleEntry (flags = 4) in llvm_offload_entries, and
// calls __cudaInitModule directly just like non-RDC.
// RDC-DAG: @__cuda_managed_rt_handle = internal global ptr null, align 8
// RDC-DAG: @.offloading.entry.__cuda_managed_rt_handle = internal constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 2, i32 4, ptr @__cuda_managed_rt_handle, {{.*}}, i64 8, i64 0, ptr null }, section "llvm_offload_entries"
// RDC-DAG: @llvm.used = appending global [1 x ptr] [ptr @.offloading.entry.__cuda_managed_rt_handle], section "llvm.metadata"
// RDC-DAG: @__cuda_managed_rt_inited = internal global i8 0
//      RDC: define {{.*}}@_Z6load_gv()
// RDC-NEXT: entry:
// RDC-NEXT:   call void @__cuda_init_managed_rt()
// RDC-NEXT:   %ld.managed = load ptr, ptr @g, align 4
//      RDC: define internal void @__cuda_init_managed_rt() #{{[0-9]+}} {
// RDC-NEXT: entry:
// RDC-NEXT:   %0 = load atomic i8, ptr @__cuda_managed_rt_inited acquire, align 1
// RDC-NEXT:   %1 = icmp ne i8 %0, 0
// RDC-NEXT:   br i1 %1, label %exit, label %init
//      RDC: init:
// RDC-NEXT:   %gpubin.handle = load ptr, ptr @__cuda_managed_rt_handle, align 8
// RDC-NEXT:   %2 = call i8 @__cudaInitModule(ptr %gpubin.handle)
// RDC-NEXT:   store atomic i8 %2, ptr @__cuda_managed_rt_inited release, align 1
// RDC-NEXT:   br label %exit
//      RDC: exit:
// RDC-NEXT:   ret void
// RDC-NEXT: }

// With the nvcc-compatible RDC ABI the fatbin handle is saved by the
// linked-binary registration callback and used for the lazy initialization.
// NVCCABI-DAG: @__cuda_managed_rt_handle = internal global ptr null, align 8
//      NVCCABI: define internal void @__cuda_init_managed_rt() #{{[0-9]+}} {
// NVCCABI-NEXT: entry:
// NVCCABI-NEXT:   %0 = load atomic i8, ptr @__cuda_managed_rt_inited acquire, align 1
// NVCCABI: init:
// NVCCABI-NEXT:   %gpubin.handle = load ptr, ptr @__cuda_managed_rt_handle, align 8
// NVCCABI-NEXT:   %2 = call i8 @__cudaInitModule(ptr %gpubin.handle)
// NVCCABI: store ptr %0, ptr @__cuda_managed_rt_handle, align 8

// The LLVM offloading runtime is unaffected.
// OFFLOAD-NOT: __cuda_init_managed_rt

// An unused managed variable still has to stay in the device image because
// the host registers it by name.
// DEV: @llvm.compiler.used = {{.*}}@g to ptr){{.*}}@unused_g to ptr)
// DEV-DAG: ![[G:[0-9]+]] = !{ptr addrspace(1) @g, !"managed", i32 1}
// DEV-DAG: ![[U:[0-9]+]] = !{ptr addrspace(1) @unused_g, !"managed", i32 1}

// HIP keeps the old behavior: no lazy initializer is generated.
// HIP: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @__hip_module_ctor, ptr null }]
// HIP-DAG: __hipRegisterManagedVar({{.*}}, ptr @g, ptr @g.managed
// HIP-NOT: __cuda_init_managed_rt

// Without a device binary (e.g. --cuda-host-only, including with nvcc-ABI RDC)
// nothing was registered, so the lazy initializer is a no-op.
//      HOSTONLY: define internal void @__cuda_init_managed_rt() #[[HO_ATTR:[0-9]+]] {
// HOSTONLY-NEXT: entry:
// HOSTONLY-NEXT:   ret void
// HOSTONLY-NEXT: }
// HOSTONLY-NOT: @__cuda_managed_rt_inited
// HOSTONLY-NOT: __cudaInitModule
// HOSTONLY: attributes #[[HO_ATTR]] = { {{.*}}nounwind{{.*}} }
