// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx1200 -x hip -fcuda-is-device -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx1200 -x hip -fcuda-is-device -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx1200 -x hip -fcuda-is-device -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// REQUIRES: amdgpu-registered-target

#define __device__ __attribute__((device))

// CIR-LABEL: @test_swap
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.atomic.swap" {{.*}} : (!s32i, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !s32i
// LLVM-LABEL: define{{.*}} i32 @test_swap(
// LLVM: call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.swap.i32(i32 17, ptr addrspace(8) %{{.*}}, i32 4, i32 8, i32 0)
extern "C" __device__ int test_swap(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(17, rsrc, 4, 8, 0);
}

// CIR-LABEL: @test_cas
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.atomic.cmpswap" {{.*}} : (!s32i, !s32i, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !s32i
// LLVM-LABEL: define{{.*}} i32 @test_cas(
// LLVM: call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.cmpswap.i32(i32 17, i32 29, ptr addrspace(8) %{{.*}}, i32 4, i32 8, i32 0)
extern "C" __device__ int test_cas(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(
      17, 29, rsrc, 4, 8, 0);
}

// CIR-LABEL: @test_swap_no_return
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.atomic.swap"
// LLVM-LABEL: define{{.*}} void @test_swap_no_return(
// LLVM: call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.swap.i32(i32 37, ptr addrspace(8) %{{.*}}, i32 12, i32 16, i32 1)
extern "C" __device__ void test_swap_no_return(__amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(37, rsrc, 12, 16, 1);
}

// CIR-LABEL: @test_cas_no_return
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.atomic.cmpswap"
// LLVM-LABEL: define{{.*}} void @test_cas_no_return(
// LLVM: call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.cmpswap.i32(i32 37, i32 41, ptr addrspace(8) %{{.*}}, i32 12, i32 16, i32 1)
extern "C" __device__ void test_cas_no_return(__amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(37, 41, rsrc, 12, 16, 1);
}
