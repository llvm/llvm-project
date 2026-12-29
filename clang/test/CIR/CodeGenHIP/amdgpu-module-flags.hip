#include "../CodeGenCUDA/Inputs/cuda.h"

// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple=amdgpu-amd-amdhsa -x hip -fclangir \
// RUN:            -fcuda-is-device -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR %s --input-file=%t.cir

// RUN: %clang_cc1 -triple=amdgpu-amd-amdhsa -x hip -fclangir \
// RUN:            -fcuda-is-device -emit-llvm %s -o %t.cir.ll
// RUN: FileCheck --check-prefix=LLVM %s --input-file=%t.cir.ll

// RUN: %clang_cc1 -triple=amdgpu-amd-amdhsa -x hip \
// RUN:            -fcuda-is-device -emit-llvm %s -o %t.ogcg.ll
// RUN: FileCheck --check-prefix=LLVM %s --input-file=%t.ogcg.ll

// Test that AMDGPU module flags are emitted correctly.

// CIR: module {{.*}} attributes {
// CIR-SAME: cir.module_flags = [#cir.module_flag<error, "amdhsa_code_object_version", 600 : i32>, #cir.module_flag<error, "amdgpu_printf_kind", "hostcall">]

// LLVM: !llvm.module.flags = !{
// LLVM-DAG: !{i32 1, !"amdhsa_code_object_version", i32 600}
// LLVM-DAG: !{i32 1, !"amdgpu_printf_kind", !"hostcall"}

__global__ void kernel() {}
