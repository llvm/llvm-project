// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s -reduction-tree='traversal-mode=0 test=%S/../script/grep-select.sh' -o %t 2>&1 | FileCheck %s --check-prefix=STDERR --allow-empty
// RUN: FileCheck %s < %t

// Many variants tried during reduction are invalid IR. They are rejected and 
// their verifier errors must not be printed to user.
// STDERR-NOT: error

// CHECK: arith.select

func.func @f(%arg0: i1) -> f32 {
    %0 = arith.constant 2.2 : f32
    %1 = arith.constant 5.5 : f32
    %2 = arith.addf %0, %1 : f32
    %3 = arith.select %arg0, %2, %0 : f32
    %4 = arith.addf %0, %3 : f32
    return %4 : f32
  }
