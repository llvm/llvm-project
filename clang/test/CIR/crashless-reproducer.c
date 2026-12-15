// RUN: rm -rf %t && mkdir %t
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -O1 -mmlir --mlir-generate-reproducer=%t/input.mlir %s -o %t/output.ll
// RUN: cir-opt %t/input.mlir.1 --run-reproducer | FileCheck %s

// CHECK: llvm.func{{.*}} @answer()
// CHECK: llvm.return
int answer(void) { return 42; }
