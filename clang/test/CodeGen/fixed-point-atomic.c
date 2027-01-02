// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ffixed-point -emit-llvm -o - %s | FileCheck %s
//
// Compound assignment and increment/decrement on _Atomic fixed-point objects
// used to crash in EmitScalarConversion(), which did not expect an atomic
// source type.

_Atomic _Accum ga = 1.5k;

// CHECK: @ga = {{.*}}global

void compound_add(_Atomic _Accum *p) {
  // CHECK-LABEL: define{{.*}} void @compound_add
  *p += 1.0k;
}

void compound_mul(_Atomic _Accum *p) {
  // CHECK-LABEL: define{{.*}} void @compound_mul
  *p *= 2.0k;
}

void post_inc(_Atomic _Accum *p) {
  // CHECK-LABEL: define{{.*}} void @post_inc
  (*p)++;
}

void pre_dec(_Atomic _Accum *p) {
  // CHECK-LABEL: define{{.*}} void @pre_dec
  --*p;
}
