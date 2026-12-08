// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s --allow-unregistered-dialect -reduction-tree='traversal-mode=0 test=%S/../script/true.sh' | FileCheck %s
// RUN: not mlir-reduce %s -reduction-tree='traversal-mode=0 test=%S/../script/true.sh' 2>&1 | FileCheck %s --check-prefix=NO-FLAG

// Ops from an unknown dialect can be reduced with --allow-unregistered-dialect.
// Without the flag, the input is rejected by the parser.

// CHECK: module {
// CHECK-NEXT: }

// NO-FLAG: error: {{.*}}unregistered dialect

func.func @f() {
  "unknown.op"() : () -> ()
  return
}