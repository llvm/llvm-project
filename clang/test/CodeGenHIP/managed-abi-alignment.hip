// NOTE: Do not autogenerate. Use the same alignment parameters for host
// registration and device accesses.
// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc \
// RUN:   -foffload-via-llvm -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,HOST -D#SMALL_ALIGN=8 -D#LARGE_ALIGN=8
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-pc-windows-msvc \
// RUN:   -fcuda-is-device -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,DEVICE -D#SMALL_ALIGN=8 -D#LARGE_ALIGN=8
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc \
// RUN:   -fclang-abi-compat=22 -foffload-via-llvm -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,HOST -D#SMALL_ALIGN=1 -D#LARGE_ALIGN=16
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-pc-windows-msvc \
// RUN:   -fclang-abi-compat=22 -fcuda-is-device -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,DEVICE -D#SMALL_ALIGN=1 -D#LARGE_ALIGN=16

// HOST-DAG: @.offloading.entry.managed_small = {{.*}} i64 8, i64 [[#SMALL_ALIGN]], ptr @managed_small }
// HOST-DAG: @.offloading.entry.managed_large = {{.*}} i64 16, i64 [[#LARGE_ALIGN]], ptr @managed_large }

extern "C" {
__attribute__((managed)) char managed_small[8];
__attribute__((managed)) char managed_large[16];
extern __attribute__((managed)) char managed_external[16];

// CHECK-LABEL: define {{.*}} @is_external_aligned(
// CHECK: ret i1 true
__attribute__((host, device)) bool is_external_aligned() {
  return __builtin_is_aligned(managed_external, 8);
}

// DEVICE-LABEL: define {{.*}} @read_small(
// DEVICE: load i8, ptr {{.*}}, align [[#SMALL_ALIGN]]{{$}}
__attribute__((device)) char read_small() { return managed_small[0]; }

// DEVICE-LABEL: define {{.*}} @read_large(
// DEVICE: load i8, ptr {{.*}}, align [[#LARGE_ALIGN]]{{$}}
__attribute__((device)) char read_large() { return managed_large[0]; }
}
