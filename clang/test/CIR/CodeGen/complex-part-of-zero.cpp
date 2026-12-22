// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// A value-initialized complex is `#cir.zero`, and its parts fold to zero.

int real_of_zero_int_complex() {
  using IntComplex = int _Complex;
  return __real__ IntComplex();
}

// CIR-LABEL: cir.func {{.*}}@_Z24real_of_zero_int_complexv
// CIR: %[[ZERO:.*]] = cir.const #cir.int<0> : !s32i
// CIR: cir.store %[[ZERO]], {{.*}} : !s32i, !cir.ptr<!s32i>

// LLVM-LABEL: define {{.*}}i32 @_Z24real_of_zero_int_complexv
// LLVM: ret i32 0

float imag_of_zero_float_complex() {
  using FloatComplex = float _Complex;
  return __imag__ FloatComplex();
}

// CIR-LABEL: cir.func {{.*}}@_Z26imag_of_zero_float_complexv
// CIR: %[[ZERO:.*]] = cir.const #cir.fp<0.000000e+00> : !cir.float
// CIR: cir.store %[[ZERO]], {{.*}} : !cir.float, !cir.ptr<!cir.float>

// LLVM-LABEL: define {{.*}}float @_Z26imag_of_zero_float_complexv
// LLVM: ret float 0.000000e+00
