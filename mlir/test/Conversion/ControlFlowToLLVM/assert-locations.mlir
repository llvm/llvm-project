// RUN: mlir-opt %s -convert-cf-to-llvm -mlir-print-debuginfo \
// RUN:   -mlir-print-local-scope | FileCheck %s

// The abort declaration created for cf.assert takes the module's location.
// CHECK-LABEL: llvm.func @abort()
// CHECK-SAME:    loc("module.py":1:1)
module {
  func.func @f(%c: i1) {
    cf.assert %c, "msg" loc("assert.py":2:3)
    return
  }
} loc("module.py":1:1)
