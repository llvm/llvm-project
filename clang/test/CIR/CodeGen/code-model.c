// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -mcmodel=large -mlarge-data-threshold=200 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -mcmodel=large -mlarge-data-threshold=200 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -mcmodel=large -mlarge-data-threshold=200 -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// The large data threshold is only recorded for x86-64.
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -mcmodel=large -fclangir -emit-cir %s -o %t-a64.cir
// RUN: FileCheck --input-file=%t-a64.cir %s -check-prefix=CIR-A64
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -mcmodel=large -fclangir -emit-llvm %s -o %t-a64-cir.ll
// RUN: FileCheck --input-file=%t-a64-cir.ll %s -check-prefix=LLVM-A64
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -mcmodel=large -emit-llvm %s -o %t-a64.ll
// RUN: FileCheck --input-file=%t-a64.ll %s -check-prefix=LLVM-A64

// No -mcmodel: nothing is recorded.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t-none.cir
// RUN: FileCheck --input-file=%t-none.cir %s -check-prefix=CIR-NONE

int g;
int f(void) { return g; }

// CIR: module {{.*}}cir.code_model = #cir.code_model<large>
// CIR-SAME: cir.large_data_threshold = 200 : i64

// LLVM-DAG: !{i32 1, !"Code Model", i32 4}
// LLVM-DAG: !{i32 1, !"Large Data Threshold", i64 200}

// CIR-A64: module {{.*}}cir.code_model = #cir.code_model<large>
// CIR-A64-NOT: cir.large_data_threshold

// LLVM-A64: !{i32 1, !"Code Model", i32 4}
// LLVM-A64-NOT: Large Data Threshold

// CIR-NONE-NOT: cir.code_model
// CIR-NONE-NOT: cir.large_data_threshold
