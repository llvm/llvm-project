// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fenable-matrix -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fenable-matrix -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fenable-matrix -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM

typedef signed short signed_matrix __attribute__((matrix_type(2, 3)));
typedef int int_matrix __attribute__((matrix_type(2, 3)));
typedef unsigned int uint_matrix __attribute__((matrix_type(2, 3)));
typedef float float_matrix __attribute__((matrix_type(2, 3)));

void extend_signed(int_matrix *dst, const signed_matrix *src) {
  *dst = (int_matrix)*src;
}

// CIR-LABEL: cir.func {{.*}}@extend_signed(
// CIR: cir.cast integral %{{.*}} : !cir.matrix<2 x 3 x !s16i> -> !cir.matrix<2 x 3 x !s32i>
// LLVM-LABEL: define {{.*}}void @extend_signed(
// LLVM: sext <6 x i16> %{{.*}} to <6 x i32>

void float_to_signed(int_matrix *dst, const float_matrix *src) {
  *dst = (int_matrix)*src;
}

// CIR-LABEL: cir.func {{.*}}@float_to_signed(
// CIR: cir.cast float_to_int %{{.*}} : !cir.matrix<2 x 3 x !cir.float> -> !cir.matrix<2 x 3 x !s32i>
// LLVM-LABEL: define {{.*}}void @float_to_signed(
// LLVM: fptosi <6 x float> %{{.*}} to <6 x i32>

void float_to_unsigned(uint_matrix *dst, const float_matrix *src) {
  *dst = (uint_matrix)*src;
}

// CIR-LABEL: cir.func {{.*}}@float_to_unsigned(
// CIR: cir.cast float_to_int %{{.*}} : !cir.matrix<2 x 3 x !cir.float> -> !cir.matrix<2 x 3 x !u32i>
// LLVM-LABEL: define {{.*}}void @float_to_unsigned(
// LLVM: fptoui <6 x float> %{{.*}} to <6 x i32>
