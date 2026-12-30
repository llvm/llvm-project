// RUN: %clang_cc1 -triple spirv64-intel -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple spirv64-intel -fexperimental-abi-lowering -emit-llvm %s -o - | FileCheck %s

// CHECK-LABEL: define spir_kernel void @_Z5k_ptrPFvvE(i64 noundef %{{.*}})
// CHECK:         inttoptr i64 %{{.*}} to ptr addrspace(9)
__attribute__((device_kernel)) void k_ptr(void (*f)()) { f(); }

// CHECK-LABEL: define spir_kernel void @_Z5k_refRFvvE(i64 noundef %{{.*}})
// CHECK:         inttoptr i64 %{{.*}} to ptr addrspace(9)
__attribute__((device_kernel)) void k_ref(void (&f)()) { f(); }

// CHECK-LABEL: define spir_kernel void @_Z8k_atomicU7_AtomicPFvvE(i64 %{{.*}})
// CHECK:         inttoptr i64 %{{.*}} to ptr addrspace(9)
__attribute__((device_kernel)) void k_atomic(_Atomic(void (*)()) f) {
  void (*g)() = f;
  g();
}
