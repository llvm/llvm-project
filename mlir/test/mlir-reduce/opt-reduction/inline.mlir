// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s -opt-reduction-pass='opt-pass=inline test=%S/../script/true.sh' | FileCheck %s
// RUN: mlir-reduce %s -opt-reduction-pass='opt-pass=func.func(convert-arith-to-llvm) test=%S/../script/true.sh' | FileCheck %s --check-prefix=DIALECTS

// The inliner needs the func dialect's inliner interface, which is provided
// by a dialect extension. mlir-reduce must register the dialect extension, or
// this aborts with "... promised by dialect 'func' but never implemented."

// CHECK-NOT: @callee
// CHECK-LABEL: func.func @caller
// CHECK-NEXT: return
// CHECK-NOT: call

func.func private @callee() {
    return
}

func.func @caller() {
    func.call @callee() : () -> ()
    return
}

// convert-arith-to-llvm depends on llvm dialect. That dialect must be loaded
// before the outer pass manager starts or mlir-reduce aborts with "Loading a
// dialect (llvm) while in a multi-threaded execution context".

// DIALECTS-LABEL: func.func @f
// DIALECTS: llvm.add

func.func @f(%arg0: i32) -> i32 {
    %0 = arith.addi %arg0, %arg0 : i32
    return %0 : i32
}
