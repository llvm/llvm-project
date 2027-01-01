// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefixes=CIR,CIR-NOSAN --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-NOSAN --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-NOSAN --input-file=%t.ll %s

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=alignment -fclangir -emit-cir %s -o %t-san.cir
// RUN: FileCheck --check-prefixes=CIR,CIR-SAN --input-file=%t-san.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=alignment -fclangir -emit-llvm %s -o %t-san-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-SAN --input-file=%t-san-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=alignment -emit-llvm %s -o %t-san.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-SAN --input-file=%t-san.ll %s

// From CodeGen/align_value.cpp. Check align_value on a typedef, a pointer
// parameter and a reference parameter.
typedef double *__attribute__((align_value(64))) aligned_double;

void foo(aligned_double x, double *y __attribute__((align_value(32))),
         double &z __attribute__((align_value(128)))) {}

// With alignment sanitization, only the reference's natural alignment remains.
// CIR-LABEL: cir.func {{.*}} @_Z3fooPdS_Rd(
// CIR-NOSAN-SAME: %arg0: !cir.ptr<!cir.double> {llvm.align = 64 : i64
// CIR-NOSAN-SAME: %arg1: !cir.ptr<!cir.double> {llvm.align = 32 : i64
// CIR-NOSAN-SAME: %arg2: !cir.ptr<!cir.double> {llvm.align = 128 : i64
// CIR-SAN-SAME: %arg0: !cir.ptr<!cir.double> {llvm.noundef}
// CIR-SAN-SAME: %arg1: !cir.ptr<!cir.double> {llvm.noundef}
// CIR-SAN-SAME: %arg2: !cir.ptr<!cir.double> {llvm.align = 8 : i64

// LLVM-LABEL: define {{.*}} void @_Z3fooPdS_Rd(
// LLVM-NOSAN-SAME: ptr noundef align 64 %
// LLVM-NOSAN-SAME: ptr noundef align 32 %
// LLVM-NOSAN-SAME: ptr noundef nonnull align 128
// LLVM-SAN-SAME: ptr noundef %
// LLVM-SAN-SAME: ptr noundef %
// LLVM-SAN-SAME: ptr noundef nonnull align 8

// A weaker align_value must preserve the reference's natural alignment.
void weak_align(double &x __attribute__((align_value(4)))) {}

// CIR-LABEL: cir.func {{.*}} @_Z10weak_alignRd(
// CIR-SAME: %arg0: !cir.ptr<!cir.double> {llvm.align = 8 : i64

// LLVM-LABEL: define {{.*}} void @_Z10weak_alignRd(
// LLVM-SAME: ptr noundef nonnull align 8

// Call later before its definition so CIRGen must update an existing function.
void later(double *);
void caller(double *p) { later(p); }
void later(double *p __attribute__((align_value(32)))) {}

// CIR-LABEL: cir.func {{.*}} @_Z6callerPd(
// CIR: cir.call @_Z5laterPd(%{{.*}}) : (!cir.ptr<!cir.double> {llvm.noundef})
// CIR-LABEL: cir.func {{.*}} @_Z5laterPd(
// CIR-NOSAN-SAME: %arg0: !cir.ptr<!cir.double> {llvm.align = 32 : i64
// CIR-SAN-SAME: %arg0: !cir.ptr<!cir.double> {llvm.noundef}

// LLVM-LABEL: define {{.*}} void @_Z6callerPd(
// LLVM: call void @_Z5laterPd(ptr noundef %{{.*}})
// LLVM-LABEL: define {{.*}} void @_Z5laterPd(
// LLVM-NOSAN-SAME: ptr noundef align 32 %
// LLVM-SAN-SAME: ptr noundef %

// Disabling alignment sanitization for this function preserves align_value.
__attribute__((no_sanitize("alignment")))
void unsanitized(double *p __attribute__((align_value(32)))) {}

// CIR-LABEL: cir.func {{.*}} @_Z11unsanitizedPd(
// CIR-SAME: %arg0: !cir.ptr<!cir.double> {llvm.align = 32 : i64

// LLVM-LABEL: define {{.*}} void @_Z11unsanitizedPd(
// LLVM-SAME: ptr noundef align 32 %
