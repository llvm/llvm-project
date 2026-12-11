// Inline comdat method definition example.
// The VTable is in a comdat and defined anywhere the inline definition is.

// RUN: %clang_cc1 %s -triple=aarch64-unknown-fuchsia -O1 -o - -emit-llvm | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir %s -triple=aarch64-unknown-fuchsia -O1 -o - -emit-llvm | FileCheck %s %}

// CHECK-DAG: $_ZTV1A = comdat any
// CHECK-DAG: $_ZTI1A = comdat any
// CHECK-DAG: $_ZTS1A = comdat any
// CHECK-DAG: $_ZTI1A.rtti_proxy = comdat any

// The VTable is linkonce_odr and in a comdat here bc it’s key function is inline defined.
// CHECK: @_ZTV1A.local = linkonce_odr hidden constant { [3 x i32] } { [3 x i32] [i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1A.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1A.local, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1A3fooEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1A.local, i64 8) to i64)) to i32)] }, comdat($_ZTV1A), align 4
// CHECK: @_ZTV1A = linkonce_odr alias { [3 x i32] }, ptr @_ZTV1A.local

class A {
public:
  virtual void foo();
};
void A_foo(A *a);

inline void A::foo() {}

void func() {
  A a;
  A_foo(&a);
}
