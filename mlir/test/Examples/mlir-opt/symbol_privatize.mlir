// This file is left in-tree despite having no assertions so it can be
// referenced by the tutorial text.

// RUN: mlir-opt %s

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
