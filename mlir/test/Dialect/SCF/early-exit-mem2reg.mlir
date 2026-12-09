// RUN: mlir-opt %s -mem2reg | FileCheck %s

func.func private @cond() -> i1

// Promoting a slot stored to in a branch that exits the loop would require
// extending the exit's payload. The if is not promotable, so the slot stays.
// CHECK-LABEL: func.func @store_in_exiting_branch(
// CHECK: memref.alloca
// CHECK: memref.store
// CHECK: scf.break
func.func @store_in_exiting_branch(%x: i32) -> i32 {
  %r = scf.loop token(%o) -> i32 {
    %p = memref.alloca() : memref<i32>
    memref.store %x, %p[] : memref<i32>
    %c = func.call @cond() : () -> i1
    scf.if %c {
      %one = arith.constant 1 : i32
      memref.store %one, %p[] : memref<i32>
      scf.break [%o] %one : i32
    } else {
      %two = arith.constant 2 : i32
      memref.store %two, %p[] : memref<i32>
    }
    %l = memref.load %p[] : memref<i32>
    scf.break [%o] %l : i32
  }
  return %r : i32
}
