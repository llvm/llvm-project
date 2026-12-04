// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s -opt-reduction-pass='opt-pass=inline test=%S/../script/true.sh' | FileCheck %s

// The inliner needs the func dialect's inliner interface, which is provided
// a dialect extension. mlir-reduce must register the dialect extension, or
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
