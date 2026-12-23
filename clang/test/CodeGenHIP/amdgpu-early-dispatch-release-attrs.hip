// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu12.60-amd-amdhsa -x hip -emit-llvm -fcuda-is-device \
// RUN:   -o - %s | FileCheck %s

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))

// CHECK-LABEL: define dso_local amdgpu_kernel void @_Z25no_early_exit_hint_kernelv(
// CHECK-SAME: ) #[[ATTR0:[0-9]+]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
__attribute__((amdgpu_no_early_exit_hint))  __global__ void no_early_exit_hint_kernel() { }
// CHECK-LABEL: define dso_local void @_Z23no_early_exit_hint_funcv(
// CHECK-SAME: ) #[[ATTR1:[0-9]+]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
__attribute__((amdgpu_no_early_exit_hint)) __device__ void no_early_exit_hint_func() { }

// CHECK-LABEL: define dso_local amdgpu_kernel void @_Z36no_early_exit_hint_kernel_cxx_syntaxv(
// CHECK-SAME: ) #[[ATTR0]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
[[clang::amdgpu_no_early_exit_hint]] __global__ void no_early_exit_hint_kernel_cxx_syntax() { }
// CHECK-LABEL: define dso_local void @_Z34no_early_exit_hint_func_cxx_syntaxv(
// CHECK-SAME: ) #[[ATTR1]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
[[clang::amdgpu_no_early_exit_hint]] __device__ void no_early_exit_hint_func_cxx_syntax() { }



// CHECK-LABEL: define dso_local amdgpu_kernel void @_Z24no_dispatch_ahead_kernelv(
// CHECK-SAME: ) #[[ATTR2:[0-9]+]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
__attribute__((amdgpu_no_dispatch_ahead))  __global__ void no_dispatch_ahead_kernel() { }
// CHECK-LABEL: define dso_local void @_Z22no_dispatch_ahead_funcv(
// CHECK-SAME: ) #[[ATTR3:[0-9]+]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
__attribute__((amdgpu_no_dispatch_ahead)) __device__ void no_dispatch_ahead_func() { }

// CHECK-LABEL: define dso_local amdgpu_kernel void @_Z35no_dispatch_ahead_kernel_cxx_syntaxv(
// CHECK-SAME: ) #[[ATTR2]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
[[clang::amdgpu_no_dispatch_ahead]] __global__ void no_dispatch_ahead_kernel_cxx_syntax() { }
// CHECK-LABEL: define dso_local void @_Z33no_dispatch_ahead_func_cxx_syntaxv(
// CHECK-SAME: ) #[[ATTR3]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
[[clang::amdgpu_no_dispatch_ahead]] __device__ void no_dispatch_ahead_func_cxx_syntax() { }


// CHECK-LABEL: define dso_local amdgpu_kernel void @_Z21both_attrs_cxx_syntaxv(
// CHECK-SAME: ) #[[ATTR4:[0-9]+]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    ret void
//
[[clang::amdgpu_no_early_exit_hint, clang::amdgpu_no_dispatch_ahead]] __global__ void both_attrs_cxx_syntax() { }


[[clang::amdgpu_no_early_exit_hint, clang::amdgpu_no_dispatch_ahead]] __device__ void extern_decl();

// CHECK-LABEL: define dso_local amdgpu_kernel void @_Z9call_declv(
// CHECK-SAME: ) #[[ATTR5:[0-9]+]] {
// CHECK-NEXT:  [[ENTRY:.*:]]
// CHECK-NEXT:    call void @_Z11extern_declv() #[[ATTR7:[0-9]+]]
// CHECK-NEXT:    ret void
//
__global__ void call_decl() {
  extern_decl();
}

// FIXME: Update_cc_test_checks misses this declaration
// CHECK: declare void @_Z11extern_declv() #[[ATTR6:[0-9]+]]


//.
// CHECK: attributes #[[ATTR0]] = { {{.*}} "amdgpu-no-early-exit-hint" {{.*}}}
// CHECK: attributes #[[ATTR1]] = { {{.*}} "amdgpu-no-early-exit-hint" {{.*}} }
// CHECK: attributes #[[ATTR2]] = { {{.*}}"amdgpu-no-dispatch-ahead" {{.*}} }
// CHECK: attributes #[[ATTR3]] = { {{.*}} "amdgpu-no-dispatch-ahead" {{.*}} }
// CHECK: attributes #[[ATTR4]] = { {{.*}} "amdgpu-no-dispatch-ahead" "amdgpu-no-early-exit-hint" {{.*}} }
// CHECK: attributes #[[ATTR5]] = { convergent mustprogress noinline norecurse nounwind optnone "amdgpu-flat-work-group-size"="1,1024" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "uniform-work-group-size" }
// CHECK: attributes #[[ATTR6]] = { {{.*}}"amdgpu-no-dispatch-ahead" "amdgpu-no-early-exit-hint" {{.*}} }
// CHECK: attributes #[[ATTR7]] = { convergent nounwind "uniform-work-group-size" }
