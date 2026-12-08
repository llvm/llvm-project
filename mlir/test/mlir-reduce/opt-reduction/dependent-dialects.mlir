// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s -opt-reduction-pass='opt-pass=func.func(convert-arith-to-llvm) test=%S/../script/true.sh' | FileCheck %s

// convert-arith-to-llvm depends on llvm dialect. That dialect must be loaded
// before the outer pass manager starts or mlir-reduce aborts with "Loading a
// dialect (llvm) while in a multi-threaded execution context".

// CHECK-LABEL: func.func @f
// CHECK: llvm.add

func.func @f(%arg0: i32) -> i32 {
    %0 = arith.addi %arg0, %arg0 : i32
    return %0 : i32
}
