// RUN: %clang_cc1 -triple x86_64-apple-darwin10 -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-apple-darwin10 -fdump-record-layouts -emit-llvm-only %s | FileCheck %s --check-prefix=LAYOUT
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-apple-darwin10 -emit-llvm %s -o - | FileCheck %s %}

#pragma GCC diagnostic ignored "-Wincompatible-ms-struct"
#define ATTR __attribute__((__ms_struct__))

struct ATTR VBase {
  virtual void foo() = 0;
};

struct ATTR Base : virtual VBase {
  virtual void bar() = 0;
};

struct ATTR Derived : Base {
  Derived();
  void foo();
  void bar();
  int value;
};

// LAYOUT: LLVMType:%struct.VBase = type { ptr }
// LAYOUT: LLVMType:%struct.Base = type { %struct.VBase }
// LAYOUT: LLVMType:%struct.Derived = type <{ %struct.Base, i32, [4 x i8] }>

// CHECK: define{{.*}} void @_ZN7DerivedC2Ev
// CHECK:   [[SELF:%.*]] = load ptr
// CHECK:   call void @_ZN4BaseC2Ev(ptr {{[^,]*}} [[SELF]], ptr
// CHECK:   [[T0:%.*]] = getelementptr inbounds nuw i8, ptr [[SELF]], i64 8
// CHECK:   store i32 20, ptr [[T0]],
Derived::Derived() : value(20) {}
