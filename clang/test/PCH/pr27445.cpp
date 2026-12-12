// RUN: %clang_cc1 -triple x86_64-windows-msvc -fms-extensions -x c++ %S/Inputs/pr27445.h -emit-pch -o %t.pch
// RUN: %clang_cc1 -triple x86_64-windows-msvc -fms-extensions %s -include-pch %t.pch -emit-llvm -o - | FileCheck %s

class A;
void fn1(A &) {}

class __declspec(dllexport) A {
  int operator=(A) { return field_; }
  void (*on_arena_allocation_)(Info);
  int field_;
};

// CHECK: define {{.*}} @"??4A@@AEAAHV0@@Z"(ptr noundef nonnull align 8 dereferenceable(16) %this
// CHECK: %field_ = getelementptr inbounds nuw i8, ptr %this1, i64 8
