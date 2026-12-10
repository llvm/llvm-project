// RUN: %clang_cc1 -triple amdgcn-unknown-unknown -target-cpu gfx900 -O1 -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple amdgcn-unknown-unknown -target-cpu gfx1200 -O1 -emit-llvm -o - %s | FileCheck %s
// REQUIRES: amdgpu-registered-target

#if !__has_builtin(__builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32) || \
    !__has_builtin(__builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32)
#error missing raw buffer swap/CAS builtins
#endif

// CHECK-LABEL: define{{.*}} i32 @test_swap(
// CHECK: [[SWAP:%.*]] = {{.*}}call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.swap.i32(i32 17, ptr addrspace(8) {{%.*}}, i32 4, i32 8, i32 0)
// CHECK-NEXT: ret i32 [[SWAP]]
int test_swap(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(17, rsrc, 4, 8, 0);
}

// CHECK-LABEL: define{{.*}} i32 @test_cas(
// CHECK: [[CAS:%.*]] = {{.*}}call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.cmpswap.i32(i32 17, i32 29, ptr addrspace(8) {{%.*}}, i32 4, i32 8, i32 0)
// CHECK-NEXT: ret i32 [[CAS]]
int test_cas(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(
      17, 29, rsrc, 4, 8, 0);
}

// CHECK-LABEL: define{{.*}} void @test_swap_no_return(
// CHECK: call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.swap.i32(i32 37, ptr addrspace(8) {{%.*}}, i32 12, i32 16, i32 1)
// CHECK-NEXT: ret void
void test_swap_no_return(__amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(37, rsrc, 12, 16, 1);
}

// CHECK-LABEL: define{{.*}} void @test_cas_no_return(
// CHECK: call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.cmpswap.i32(i32 37, i32 41, ptr addrspace(8) {{%.*}}, i32 12, i32 16, i32 1)
// CHECK-NEXT: ret void
void test_cas_no_return(__amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(37, 41, rsrc, 12, 16, 1);
}
