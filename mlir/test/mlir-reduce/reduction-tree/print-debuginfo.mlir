// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s --mlir-print-debuginfo -reduction-tree='traversal-mode=0 test=%S/../script/grep-loc.sh' | FileCheck %s

// The test depends on a location. With --mlir-print-debuginfo the locations
// are printed into each test case, so the reduction keeps the op that has it.

// CHECK: arith.constant 1 : i32 loc([[LOC:#loc[0-9]*]])
// CHECK-NOT: arith.constant 2
// CHECK: [[LOC]] = loc("a.py":2:1)

func.func @f() {
  %0 = arith.constant 1 : i32 loc("a.py":2:1)
  %1 = arith.constant 2 : i32 loc("a.py":3:1)
  return
}