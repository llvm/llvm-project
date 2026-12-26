// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu9.00-unknown-unknown -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple amdgpu10.10-unknown-unknown -emit-llvm -o - %s | FileCheck %s

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef unsigned int uint;
typedef unsigned long ulong;

// CHECK-LABEL: @test_fmed3_f16
// CHECK: call half @llvm.amdgcn.fmed3.f16(half %a, half %b, half %c)
void test_fmed3_f16(global half* out, half a, half b, half c)
{
  *out = __builtin_amdgcn_fmed3h(a, b, c);
}

// CHECK-LABEL: @test_s_memtime
// CHECK: call i64 @llvm.amdgcn.s.memtime()
void test_s_memtime(global ulong* out)
{
  *out = __builtin_amdgcn_s_memtime();
}

// CHECK-LABEL: @test_groupstaticsize
// CHECK: call i32 @llvm.amdgcn.groupstaticsize()
void test_groupstaticsize(global uint* out)
{
  *out = __builtin_amdgcn_groupstaticsize();
}

// CHECK-LABEL: @test_s_bitreplicate
// CHECK: call i64 @llvm.amdgcn.s.bitreplicate(i32 %a)
void test_s_bitreplicate(global ulong* out, uint a)
{
  *out = __builtin_amdgcn_s_bitreplicate(a);
}

// CHECK-LABEL: @test_s_wakeup()
// CHECK: call{{.*}} void @llvm.amdgcn.s.wakeup()
void test_s_wakeup() {
  if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_s_wakeup))
    __builtin_amdgcn_s_wakeup();
}
