// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-strict-float-cast-overflow -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-strict-float-cast-overflow -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=SAT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-strict-float-cast-overflow -emit-llvm %s -o - | FileCheck %s --check-prefix=SAT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=DEFAULT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=DEFAULT

using FloatVec = float __attribute__((vector_size(16)));
using IntVec = int __attribute__((vector_size(16)));

extern "C" {
// CIR-LABEL: cir.func{{.*}} @to_signed
// CIR: cir.call_llvm_intrinsic "fptosi.sat"
// SAT-LABEL: @to_signed(
// SAT: call i32 @llvm.fptosi.sat.i32.f64(double {{.*}})
// DEFAULT-LABEL: @to_signed(
// DEFAULT: fptosi double {{.*}} to i32
int to_signed(double value) { return static_cast<int>(value); }

// CIR-LABEL: cir.func{{.*}} @to_unsigned
// CIR: cir.call_llvm_intrinsic "fptoui.sat"
// SAT-LABEL: @to_unsigned(
// SAT: call i32 @llvm.fptoui.sat.i32.f64(double {{.*}})
// DEFAULT-LABEL: @to_unsigned(
// DEFAULT: fptoui double {{.*}} to i32
unsigned to_unsigned(double value) { return static_cast<unsigned>(value); }

// CIR-LABEL: cir.func{{.*}} @to_int_vector
// CIR: cir.cast float_to_int
// SAT-LABEL: @to_int_vector(
// SAT: fptosi <4 x float> {{.*}} to <4 x i32>
// DEFAULT-LABEL: @to_int_vector(
// DEFAULT: fptosi <4 x float> {{.*}} to <4 x i32>
IntVec to_int_vector(FloatVec value) {
  return __builtin_convertvector(value, IntVec);
}

}
