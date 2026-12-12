// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s -reduction-tree='traversal-mode=0 test=%S/../script/check-test-arg.sh test-arg=--expected-arg' | FileCheck %s
// RUN: not mlir-reduce %s -reduction-tree='traversal-mode=0 test=%S/../script/check-test-arg.sh' 2>&1 | FileCheck %s --check-prefix=NO-ARG

// The script is interesting only when it gets --expected-arg first and the
// test case second. With test-arg, everything can be erased. Without it, the
// input is not interesting, which shows that test-arg is what makes it pass.

// CHECK: module {
// CHECK-NEXT: }

// NO-ARG: error: uninterested module will not be reduced

func.func @f() {
    return
}