// Verify that MultiplexASTMutationListener forwards
// ResolvedOperatorArrayDelete and ResolvedOperatorGlobArrayDelete when
// emitting a module interface alongside code generation (-fmodule-output=).
// Without forwarding, downstream consumers emit llvm.trap() in the Microsoft
// ABI vector deleting destructor instead of calling the resolved array delete
// operators.
//
// RUN: rm -rf %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc \
// RUN:   -emit-module-interface %t/A.cppm -o %t/A.pcm
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc \
// RUN:   -fmodules-reduced-bmi -emit-llvm -fmodule-output=%t/B.pcm \
// RUN:   -fmodule-file=A=%t/A.pcm %t/B.cppm -o %t/B.ll
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc \
// RUN:   -emit-llvm -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   %t/C.cpp -o - | FileCheck %s

//--- A.cppm
export module A;
export struct Base {
  virtual ~Base() {}
  static void operator delete(void *p);
  static void operator delete[](void *p);
};
export template <typename T>
struct Derived : Base {
  Derived() {}
  ~Derived() override {}
};
export constexpr unsigned sz = sizeof(Derived<int>);

//--- B.cppm
export module B;
import A;
export inline Derived<int> *trigger() {
  return new Derived<int>();
}

//--- C.cpp
import A;
import B;
Derived<int> *make() { return new Derived<int>[2]; }
void kill(Derived<int> *p) { ::delete[] p; }

// CHECK-LABEL: define {{.*}} @"??_E?$Derived@H@@UEAAPEAXI@Z"(
// CHECK: dtor.call_class_delete_after_array_destroy:
// CHECK-NEXT: call void @"??_VBase@@SAXPEAX@Z"(
// CHECK: dtor.call_glob_delete_after_array_destroy:
// CHECK: call void @"?__global_array_delete@@YAXPEAX_K@Z"(
// CHECK: dtor.call_glob_delete:
// CHECK-NEXT: call void @"?__global_delete@@YAXPEAX_K@Z"(
// CHECK: dtor.call_class_delete:
// CHECK-NEXT: call void @"??3Base@@SAXPEAX@Z"(
// CHECK: ret ptr
