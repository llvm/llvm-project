// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-unused-value -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

void unary_real_on_int() {
  int a;
  int b;
  __real(a = b);
}

// CIR: %[[A_ADDR:.*]] = cir.alloca "a" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[B_ADDR:.*]] = cir.alloca "b" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[TMP_B:.*]] = cir.load {{.*}} %1 : !cir.ptr<!s32i>, !s32i
// CIR: cir.store {{.*}} %[[TMP_B]], %[[A_ADDR]] : !s32i, !cir.ptr<!s32i>

// LLVM: %[[A_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[B_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[TMP_B:.*]] = load i32, ptr %[[B_ADDR]], align 4
// LLVM: store i32 %[[TMP_B]], ptr %[[A_ADDR]], align 4

void unary_imag_on_int() {
  int a;
  int b;
  __imag(a = b);
}

// CIR: %[[A_ADDR:.*]] = cir.alloca "a" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[B_ADDR:.*]] = cir.alloca "b" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[TMP_B:.*]] = cir.load {{.*}} %1 : !cir.ptr<!s32i>, !s32i
// CIR: cir.store {{.*}} %[[TMP_B]], %[[A_ADDR]] : !s32i, !cir.ptr<!s32i>

// LLVM: %[[A_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[B_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[TMP_B:.*]] = load i32, ptr %[[B_ADDR]], align 4
// LLVM: store i32 %[[TMP_B]], ptr %[[A_ADDR]], align 4

void unary_real_on_volatile_int() {
  volatile int a;
  volatile int b;
  __real(a = b);
}

// CIR: %[[A_ADDR:.*]] = cir.alloca "a" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[B_ADDR:.*]] = cir.alloca "b" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[TMP_B:.*]] = cir.load volatile {{.*}} %1 : !cir.ptr<!s32i>, !s32i
// CIR: cir.store volatile {{.*}} %[[TMP_B]], %[[A_ADDR]] : !s32i, !cir.ptr<!s32i>

// LLVM: %[[A_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[B_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[TMP_B:.*]] = load volatile i32, ptr %[[B_ADDR]], align 4
// LLVM: store volatile i32 %[[TMP_B]], ptr %[[A_ADDR]], align 4

void unary_imag_on_volatile_int() {
  volatile int a;
  volatile int b;
  __imag(a = b);
}

// CIR: %[[A_ADDR:.*]] = cir.alloca "a" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[B_ADDR:.*]] = cir.alloca "b" {{.*}} : !cir.ptr<!s32i>
// CIR: %[[TMP_B:.*]] = cir.load volatile {{.*}} %1 : !cir.ptr<!s32i>, !s32i
// CIR: cir.store volatile {{.*}} %[[TMP_B]], %[[A_ADDR]] : !s32i, !cir.ptr<!s32i>

// LLVM: %[[A_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[B_ADDR:.*]] = alloca i32, align 4
// LLVM: %[[TMP_B:.*]] = load volatile i32, ptr %[[B_ADDR]], align 4
// LLVM: store volatile i32 %[[TMP_B]], ptr %[[A_ADDR]], align 4
