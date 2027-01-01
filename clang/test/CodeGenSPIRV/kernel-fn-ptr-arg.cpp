// RUN: %clang_cc1 -triple spirv64-intel -emit-llvm %s -o - | FileCheck %s

// EXPECTED-LABEL: define spir_kernel void @_Z5k_ptrPFvvE(i64 noundef %{{.*}})
// EXPECTED:         inttoptr i64 %{{.*}} to ptr addrspace(9)
// CHECK-LABEL:    define spir_kernel void @_Z5k_ptrPFvvE(ptr addrspace(9) noundef %{{.*}})
// FIXME: A kernel parameter cannot point to CodeSectionINTEL; on PVC it arrives
// as 0.
__attribute__((device_kernel)) void k_ptr(void (*f)()) { f(); }

// EXPECTED-LABEL: define spir_kernel void @_Z5k_refRFvvE(i64 noundef %{{.*}})
// EXPECTED:         inttoptr i64 %{{.*}} to ptr addrspace(9)
// CHECK-LABEL:    define spir_kernel void @_Z5k_refRFvvE(ptr addrspace(9) noundef %{{.*}})
__attribute__((device_kernel)) void k_ref(void (&f)()) { f(); }
