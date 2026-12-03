// NOTE: Do not autogenerate. Check the placement of representative device
// definitions and the alignment query for external storage.
// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-pc-windows-msvc -fcuda-is-device -emit-llvm -o - %s | FileCheck %s -D#SMALL_ALIGN=4 -D#SHARED_ALIGN=8
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-pc-windows-msvc -fclang-abi-compat=22 -fcuda-is-device -emit-llvm -o - %s | FileCheck %s -D#SMALL_ALIGN=1 -D#SHARED_ALIGN=16
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device -emit-llvm -o - %s | FileCheck %s -D#SMALL_ALIGN=1 -D#SHARED_ALIGN=16

// CHECK-DAG: @{{.*}}small = internal addrspace(3) global [7 x i8] {{.*}}, align [[#SMALL_ALIGN]]{{$}}
// CHECK-DAG: @{{.*}}rows = internal addrspace(3) global [16 x i8] {{.*}}, align [[#SHARED_ALIGN]]{{$}}
// CHECK-DAG: @{{.*}}explicit_align = internal addrspace(3) global [16 x i8] {{.*}}, align 4{{$}}
// CHECK-DAG: @definition = addrspace(1) externally_initialized global [16 x i8] zeroinitializer, align [[#SHARED_ALIGN]]{{$}}
// CHECK-DAG: @external = external {{.*}}addrspace(1) global [16 x i8], align [[#SHARED_ALIGN]]{{$}}
// CHECK-DAG: @weak_array = weak addrspace(1) externally_initialized global [16 x i8] zeroinitializer, align [[#SHARED_ALIGN]]{{$}}

__attribute__((device)) void use(char *);

extern "C" {
extern __attribute__((device)) char external[16];
__attribute__((device)) char definition[16];
__attribute__((device, weak)) char weak_array[16];

__attribute__((device)) bool is_external_aligned() {
  // CHECK-LABEL: define {{.*}} @is_external_aligned(
  // CHECK: ret i1 true
  return __builtin_is_aligned(external, 8);
}

__attribute__((device)) char *external_address() { return external; }
}

__attribute__((global)) void kernel() {
  __attribute__((shared)) char small[7];
  __attribute__((shared)) char rows[16];
  __attribute__((shared, aligned(4))) char explicit_align[16];
  use(small);
  use(rows);
  use(explicit_align);
}
