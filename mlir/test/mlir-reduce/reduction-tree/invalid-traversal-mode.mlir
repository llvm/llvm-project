// UNSUPPORTED: system-windows
// RUN: not mlir-reduce %s -reduction-tree='traversal-mode=99 test=%S/../script/true.sh' 2>&1 | FileCheck %s

// An unknown traversal mode must be rejected with error.
// CHECK: error: unsupported traversal mode detected

func.func @f() {
    return
}