// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -Wno-unused-value -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

struct Bits {
  int pad1 : 30;
  bool b : 1;
  int pad2 : 1;
};

void complex_compound_assign_to_bitfield() {
  struct Bits x;
  x.b += __builtin_complex(-1.0f, 0.0f);
}

// CIR: %[[X_ADDR:.*]] = cir.alloca "x" {{.*}} : !cir.ptr<!rec_Bits>
// CIR: %[[CONST_1F:.*]] = cir.const #cir.fp<-1.000000e+00> : !cir.float
// CIR: %[[CONST_0F:.*]] = cir.const #cir.fp<0.000000e+00> : !cir.float
// CIR: %[[B_PTR:.*]] = cir.get_member %[[X_ADDR]][0] {name = "b"} : !cir.ptr<!rec_Bits> -> !cir.ptr<!u32i>
// CIR: %[[B:.*]] = cir.get_bitfield {{.*}} (#bfi_b, %[[B_PTR]] : !cir.ptr<!u32i>) -> !cir.bool
// CIR: %[[B_F32:.*]] = cir.cast bool_to_float %[[B]] : !cir.bool -> !cir.float
// CIR: %[[ADD:.*]] = cir.fadd %[[B_F32]], %[[CONST_1F]] : !cir.float
// CIR: %[[B_COMPLEX:.*]] = cir.complex.create %[[ADD]], %[[CONST_0F]] : !cir.float -> !cir.complex<!cir.float>
// CIR: %[[RESULT_REAL:.*]] = cir.complex.real %[[B_COMPLEX]] : !cir.complex<!cir.float> -> !cir.float
// CIR: %[[RESULT_IMAG:.*]] = cir.complex.imag %[[B_COMPLEX]] : !cir.complex<!cir.float> -> !cir.float
// CIR: %[[RESULT_REAL_BOOL:.*]] = cir.cast float_to_bool %[[RESULT_REAL]] : !cir.float -> !cir.bool
// CIR: %[[RESULT_IMAG_BOOL:.*]] = cir.cast float_to_bool %[[RESULT_IMAG]] : !cir.float -> !cir.bool
// CIR: %[[CONST_TRUE:.*]] = cir.const #true
// CIR: %[[B_NEW_VALT:.*]] = cir.select if %[[RESULT_REAL_BOOL]] then %[[CONST_TRUE]] else %[[RESULT_IMAG_BOOL]] : (!cir.bool, !cir.bool, !cir.bool) -> !cir.bool
// CIR: %[[BF_SET:.*]] = cir.set_bitfield {{.*}} (#bfi_b, %[[B_PTR]] : !cir.ptr<!u32i>, %[[B_NEW_VALT]] : !cir.bool) -> !cir.bool

// LLVM: %[[TMP_BF:.*]] = load i32, ptr %[[X:.*]], align 4
// LLVM-NEXT: %[[BF_LSHR:.*]] = lshr i32 %[[TMP_BF]], 30
// LLVM-NEXT: %[[BF_CLEAR:.*]] = and i32 %[[BF_LSHR]], 1
// LLVM-NEXT: %[[BF_CAST:.*]] = trunc i32 %[[BF_CLEAR]] to i1
// LLVM-NEXT: %[[CONV:.*]] = uitofp i1 %[[BF_CAST]] to float

// LLVM: %[[CAST:.*]] = zext i1 %{{.*}} to i32
// LLVM-NEXT: %[[TMP_BF:.*]] = load i32, ptr %[[X:.*]], align 4
// LLVM-NEXT: %[[BF_SHL:.*]] = shl i32 %[[CAST]], 30
// LLVM-NEXT: %[[BF_CLEAR:.*]] = and i32 %[[TMP_BF]], -1073741825
// LLVM-NEXT: %[[BF_SET:.*]] = or i32 %[[BF_CLEAR]], %[[BF_SHL]]
// LLVM-NEXT: store i32 %[[BF_SET]], ptr %[[X:.*]], align 4
