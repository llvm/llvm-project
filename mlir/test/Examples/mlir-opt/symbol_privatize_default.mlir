// RUN: mlir-opt --pass-pipeline="builtin.module(symbol-privatize)" %s | FileCheck %s

// CHECK-LABEL: func.func private @main
// CHECK-LABEL: func.func private @helper
module {
  func.func @main(%arg0: i32) -> i32 {
    %0 = func.call @helper(%arg0) : (i32) -> i32
    return %0 : i32
  }

  func.func @helper(%arg0: i32) -> i32 {
    %0 = arith.addi %arg0, %arg0 : i32
    return %0 : i32
  }
}
