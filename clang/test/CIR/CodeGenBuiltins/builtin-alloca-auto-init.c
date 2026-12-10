// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -ftrivial-auto-var-init=zero -emit-cir %s -o %t.zero.cir
// RUN: FileCheck --input-file=%t.zero.cir %s --check-prefix=CIR-ZERO
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -ftrivial-auto-var-init=zero -emit-llvm %s -o %t.zero.ll
// RUN: FileCheck --input-file=%t.zero.ll %s --check-prefix=LLVM-ZERO
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ftrivial-auto-var-init=zero -emit-llvm %s -o %t.zero.og.ll
// RUN: FileCheck --input-file=%t.zero.og.ll %s --check-prefix=LLVM-ZERO
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -ftrivial-auto-var-init=pattern -emit-cir %s -o %t.pattern.cir
// RUN: FileCheck --input-file=%t.pattern.cir %s --check-prefix=CIR-PATTERN
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -ftrivial-auto-var-init=pattern -emit-llvm %s -o %t.pattern.ll
// RUN: FileCheck --input-file=%t.pattern.ll %s --check-prefix=LLVM-PATTERN
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ftrivial-auto-var-init=pattern -emit-llvm %s -o %t.pattern.og.ll
// RUN: FileCheck --input-file=%t.pattern.og.ll %s --check-prefix=LLVM-PATTERN

// CIR-ZERO-LABEL: cir.func{{.*}} @test_alloca(
// CIR-ZERO: %[[ALLOC:.*]] = cir.alloca "bi_alloca" align(16) size(%{{.+}}) : !cir.ptr<!u8i>
// CIR-ZERO: %[[VOID:.*]] = cir.cast bitcast %[[ALLOC]] : !cir.ptr<!u8i> -> !cir.ptr<!void>
// CIR-ZERO: %[[VAL:.*]] = cir.const #cir.int<0> : !u8i
// CIR-ZERO: cir.libc.memset %{{.+}} bytes at %[[VOID]] align(16) to %[[VAL]] : !cir.ptr<!void>, !u8i, !u64i
// LLVM-ZERO-LABEL: define{{.*}} ptr @test_alloca(
// LLVM-ZERO: %[[A:.*]] = alloca i8, i64 %{{.+}}, align 16
// LLVM-ZERO: call void @llvm.memset.p0.i64(ptr align 16 %[[A]], i8 0, i64 %{{.+}}, i1 false)

// CIR-PATTERN-LABEL: cir.func{{.*}} @test_alloca(
// CIR-PATTERN: %[[ALLOC:.*]] = cir.alloca "bi_alloca" align(16) size(%{{.+}}) : !cir.ptr<!u8i>
// CIR-PATTERN: %[[VOID:.*]] = cir.cast bitcast %[[ALLOC]] : !cir.ptr<!u8i> -> !cir.ptr<!void>
// CIR-PATTERN: %[[VAL:.*]] = cir.const #cir.int<170> : !u8i
// CIR-PATTERN: cir.libc.memset %{{.+}} bytes at %[[VOID]] align(16) to %[[VAL]] : !cir.ptr<!void>, !u8i, !u64i
// LLVM-PATTERN-LABEL: define{{.*}} ptr @test_alloca(
// LLVM-PATTERN: %[[A:.*]] = alloca i8, i64 %{{.+}}, align 16
// LLVM-PATTERN: call void @llvm.memset.p0.i64(ptr align 16 %[[A]], i8 -86, i64 %{{.+}}, i1 false)
void *test_alloca(unsigned long n) {
  return __builtin_alloca(n);
}

// CIR-ZERO-LABEL: cir.func{{.*}} @test_alloca_uninitialized(
// CIR-ZERO-NOT: cir.libc.memset
// CIR-ZERO: cir.return
// LLVM-ZERO-LABEL: define{{.*}} ptr @test_alloca_uninitialized(
// LLVM-ZERO-NOT: llvm.memset
// LLVM-ZERO: ret ptr
// CIR-PATTERN-LABEL: cir.func{{.*}} @test_alloca_uninitialized(
// CIR-PATTERN-NOT: cir.libc.memset
// CIR-PATTERN: cir.return
// LLVM-PATTERN-LABEL: define{{.*}} ptr @test_alloca_uninitialized(
// LLVM-PATTERN-NOT: llvm.memset
// LLVM-PATTERN: ret ptr
void *test_alloca_uninitialized(unsigned long n) {
  return __builtin_alloca_uninitialized(n);
}
