// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-cg-to-gpu))" | FileCheck %s

// ^bb1 comes before ^bb2, which dominates it, and uses %3 defined there (the
// layout a forward branch over a loop body produces). The clone of ^bb1 must
// use the clone of %3, not the original.

// CHECK-LABEL: func.func @execute_region_forward_branch
// CHECK-NOT:   acc.compute_region
// CHECK:       gpu.launch
// CHECK:       scf.execute_region {
// CHECK:         cf.br ^[[BB2:bb[0-9]+]](
// CHECK:       ^bb{{[0-9]+}}:
// CHECK:         %[[IDX:.*]] = arith.index_cast %[[J1:.*]] : i32 to index
// CHECK:         memref.store %[[J1]], %{{.*}}[%{{.*}}] : memref<3xi32>
// CHECK:         cf.br ^[[BB2]](%[[J1]] : i32)
// CHECK:       ^[[BB2]](%[[J:.*]]: i32):
// CHECK:         %[[J1]] = arith.addi %[[J]], %{{.*}} : i32
// CHECK:         cf.switch

func.func @execute_region_forward_branch(%arg0: memref<3xi32>) {
  %c1 = arith.constant 1 : index
  %0 = acc.par_width %c1 par_dim(#acc.par_dim<sequential>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %0) ins(%arg2 = %arg0) : (memref<3xi32>) {
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c-1 = arith.constant -1 : index
      acc.predicate_region {
        scf.execute_region {
          cf.br ^bb2(%c0_i32 : i32)
        ^bb1:
          %1 = arith.index_cast %3 : i32 to index
          %2 = arith.addi %1, %c-1 : index
          memref.store %3, %arg2[%2] : memref<3xi32>
          cf.br ^bb2(%3 : i32)
        ^bb2(%j: i32):
          %3 = arith.addi %j, %c1_i32 : i32
          %4 = arith.extsi %3 : i32 to i64
          cf.switch %4 : i64, [
            default: ^bb3,
            1: ^bb1,
            2: ^bb1,
            3: ^bb1
          ]
        ^bb3:
          scf.yield
        }
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}
