// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-compute-lowering))' --verify-diagnostics | FileCheck %s

// Nested scf.execute_region ops that hold CFGs in a compute construct. Each
// CFG is lifted to SCF ops, and each region is inlined into its parent, except
// the no_inline one, which keeps its CFG.

// CHECK-LABEL: func.func @nested(
// CHECK:         acc.compute_region ins(%[[SIZE:.*]] = %{{.*}}, %[[COUNT:.*]] = %{{.*}}, %[[A:.*]] = %{{.*}})
// CHECK-NOT:       cf.
// CHECK:           %[[IS_SMALL:.*]] = arith.cmpi slt, %[[SIZE]]
// The region before the branch of the outer region.
// CHECK:           %[[IS_ZERO:.*]] = arith.cmpi eq, %[[COUNT]]
// CHECK:           scf.if %[[IS_ZERO]] {
// CHECK:             memref.store
// CHECK:           }
// The branch of the outer region.
// CHECK:           scf.if %[[IS_SMALL]] {
// The region with a parallel loop and a result.
// CHECK:             %[[IS_ONE:.*]] = arith.cmpi eq, %[[COUNT]]
// CHECK:             %[[RES:.*]] = scf.if %[[IS_ONE]] -> (f32) {
// CHECK:               scf.parallel
// CHECK:               %[[LOADED:.*]] = memref.load %[[A]]
// CHECK:               scf.yield %[[LOADED]] : f32
// CHECK:             } else {
// CHECK:               scf.yield %{{.*}} : f32
// CHECK:             }
// CHECK:             memref.store %[[RES]], %[[A]]
// CHECK:           } else {
// The region with a loop, and the region nested in the loop.
// CHECK:             scf.while
// CHECK:               %[[MORE:.*]] = arith.cmpi slt, %{{.*}}, %[[COUNT]]
// CHECK:               scf.if %[[MORE]]
// CHECK:                 %[[IS_EVEN:.*]] = arith.cmpi eq
// CHECK:                 scf.if %[[IS_EVEN]] {
// CHECK:                   memref.store
// CHECK:                 }
// CHECK:               scf.condition
// CHECK:           }
// CHECK-NOT:       scf.execute_region {
// CHECK:           scf.execute_region no_inline {
// CHECK:             cf.cond_br %[[IS_SMALL]]
// CHECK:             memref.store
// CHECK:             cf.br
// CHECK:             scf.yield
// CHECK:           }
// CHECK-NOT:       cf.
// CHECK:           acc.yield
func.func @nested(%arr: memref<100xf32>, %size: index, %count: index) {
  %a = acc.copyin varPtr(%arr : memref<100xf32>) -> memref<100xf32>
  acc.kernels dataOperands(%a : memref<100xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c100 = arith.constant 100 : index
    %one = arith.constant 1.0 : f32
    %is_small = arith.cmpi slt, %size, %c100 : index
    // The outer region: an if-then-else whose blocks each hold a region.
    scf.execute_region {
      // A region in the entry block, before the branch.
      scf.execute_region {
        %is_zero = arith.cmpi eq, %count, %c0 : index
        cf.cond_br %is_zero, ^bb1, ^bb2
      ^bb1:
        memref.store %one, %a[%c0] : memref<100xf32>
        cf.br ^bb2
      ^bb2:
        scf.yield
      }
      cf.cond_br %is_small, ^then, ^else
    ^then:
      // A region with a parallel loop and a result.
      %r = scf.execute_region -> f32 {
        %is_one = arith.cmpi eq, %count, %c1 : index
        cf.cond_br %is_one, ^bb1, ^bb2(%one : f32)
      ^bb1:
        scf.parallel (%i) = (%c0) to (%c100) step (%c1) {
          memref.store %one, %a[%i] : memref<100xf32>
          scf.reduce
        }
        %v = memref.load %a[%c1] : memref<100xf32>
        cf.br ^bb2(%v : f32)
      ^bb2(%res: f32):
        scf.yield %res : f32
      }
      memref.store %r, %a[%c1] : memref<100xf32>
      cf.br ^join
    ^else:
      // A region with a loop, which holds a region in turn.
      scf.execute_region {
        cf.br ^header(%c0 : index)
      ^header(%i: index):
        %more = arith.cmpi slt, %i, %count : index
        cf.cond_br %more, ^body, ^exit
      ^body:
        scf.execute_region {
          %is_even = arith.cmpi eq, %i, %c0 : index
          cf.cond_br %is_even, ^bb1, ^bb2
        ^bb1:
          memref.store %one, %a[%i] : memref<100xf32>
          cf.br ^bb2
        ^bb2:
          scf.yield
        }
        %next = arith.addi %i, %c1 : index
        cf.br ^header(%next : index)
      ^exit:
        scf.yield
      }
      cf.br ^join
    ^join:
      scf.yield
    }
    // A no_inline region: it keeps its CFG.
    scf.execute_region no_inline {
      cf.cond_br %is_small, ^bb1, ^bb2
    ^bb1:
      memref.store %one, %a[%c0] : memref<100xf32>
      cf.br ^bb2
    ^bb2:
      scf.yield
    }
    acc.terminator
  }
  acc.copyout accPtr(%a : memref<100xf32>) to varPtr(%arr : memref<100xf32>)
  return
}

// A no_inline region keeps its CFG, but the region in it is lifted and
// inlined.

// CHECK-LABEL: func.func @no_inline_nested(
// CHECK:         acc.compute_region
// CHECK:           scf.execute_region no_inline {
// CHECK:             cf.cond_br
// CHECK:           ^bb1:
// CHECK-NOT:         scf.execute_region
// CHECK:             scf.if
// CHECK:               memref.store
// CHECK:             }
// CHECK:             cf.br
// CHECK:             scf.yield
// CHECK:           }
// CHECK:           acc.yield
func.func @no_inline_nested(%arr: memref<100xf32>, %size: index) {
  %a = acc.copyin varPtr(%arr : memref<100xf32>) -> memref<100xf32>
  acc.parallel dataOperands(%a : memref<100xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c100 = arith.constant 100 : index
    %one = arith.constant 1.0 : f32
    scf.execute_region no_inline {
      %is_small = arith.cmpi slt, %size, %c100 : index
      cf.cond_br %is_small, ^bb1, ^bb2
    ^bb1:
      scf.execute_region {
        %is_zero = arith.cmpi eq, %size, %c0 : index
        cf.cond_br %is_zero, ^bb1, ^bb2
      ^bb1:
        memref.store %one, %a[%c1] : memref<100xf32>
        cf.br ^bb2
      ^bb2:
        scf.yield
      }
      cf.br ^bb2
    ^bb2:
      scf.yield
    }
    acc.yield
  }
  acc.copyout accPtr(%a : memref<100xf32>) to varPtr(%arr : memref<100xf32>)
  return
}

// The region that the pass creates for an unstructured loop keeps the loop's
// CFG, but the region in the loop body is lifted and inlined.

// CHECK-LABEL: func.func @unstructured_loop(
// CHECK:         acc.compute_region
// CHECK:           scf.execute_region {
// CHECK:             cf.br ^[[HEADER:.*]](%{{.*}} : index)
// CHECK:           ^[[HEADER]](%[[IV:.*]]: index):
// CHECK:             cf.cond_br %{{.*}}, ^[[BODY:.*]], ^[[EXIT:.*]]
// CHECK:           ^[[BODY]]:
// CHECK-NOT:         scf.execute_region
// CHECK:             %[[IS_ZERO:.*]] = arith.cmpi eq, %[[IV]]
// CHECK:             scf.if %[[IS_ZERO]] {
// CHECK:               memref.store
// CHECK:             }
// CHECK:             cf.br ^[[HEADER]]
// CHECK:           ^[[EXIT]]:
// CHECK:             scf.yield
// CHECK:           } {acc.unstructured_independent_loop}
// CHECK:           acc.yield
func.func @unstructured_loop(%arr: memref<10xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  %c1_i32 = arith.constant 1 : i32
  %a = acc.copyin varPtr(%arr : memref<10xi32>) -> memref<10xi32>
  acc.parallel dataOperands(%a : memref<10xi32>) {
    acc.loop {
    ^entry:
      cf.br ^header(%c0 : index)
    ^header(%iv: index):
      %cond = arith.cmpi ult, %iv, %c10 : index
      cf.cond_br %cond, ^body, ^exit
    ^body:
      scf.execute_region {
        %is_zero = arith.cmpi eq, %iv, %c0 : index
        cf.cond_br %is_zero, ^bb1, ^bb2
      ^bb1:
        memref.store %c1_i32, %a[%iv] : memref<10xi32>
        cf.br ^bb2
      ^bb2:
        scf.yield
      }
      %iv_next = arith.addi %iv, %c1 : index
      cf.br ^header(%iv_next : index)
    ^exit:
      acc.yield
    } independent unstructured
    acc.yield
  }
  acc.copyout accPtr(%a : memref<10xi32>) to varPtr(%arr : memref<10xi32>)
  return
}

// The CFGs in an existing acc.compute_region, such as that of a routine, are
// lifted too.

// CHECK-LABEL: func.func @compute_region(
// CHECK:         acc.compute_region
// CHECK-NOT:       cf.
// CHECK-NOT:       scf.execute_region
// CHECK:           %[[IS_ZERO:.*]] = arith.cmpi eq
// CHECK:           scf.if %[[IS_ZERO]] {
// CHECK:             memref.store
// CHECK:           }
// CHECK:           acc.yield
// CHECK:         } <{origin = "acc.routine"}>
func.func @compute_region(%arr: memref<100xf32>, %n: index) {
  acc.compute_region ins(%a = %arr, %size = %n) : (memref<100xf32>, index) {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1.0 : f32
    scf.execute_region {
      %is_zero = arith.cmpi eq, %size, %c0 : index
      cf.cond_br %is_zero, ^bb1, ^bb2
    ^bb1:
      memref.store %one, %a[%c0] : memref<100xf32>
      cf.br ^bb2
    ^bb2:
      scf.yield
    }
    acc.yield
  } <{origin = "acc.routine"}>
  return
}

// A region whose control flow never reaches its end is lifted but not inlined.

// CHECK-LABEL: func.func @infinite_loop(
// CHECK:         acc.compute_region
// CHECK-NOT:       cf.
// CHECK:           scf.execute_region {
// CHECK:             scf.while
// CHECK:               memref.store
// CHECK:             ub.unreachable
// CHECK:           }
// CHECK:           acc.yield
func.func @infinite_loop(%arr: memref<10xi32>) {
  %a = acc.copyin varPtr(%arr : memref<10xi32>) -> memref<10xi32>
  acc.parallel dataOperands(%a : memref<10xi32>) {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    scf.execute_region {
      cf.br ^loop
    ^loop:
      memref.store %c1_i32, %a[%c0] : memref<10xi32>
      cf.br ^loop
    }
    acc.yield
  }
  acc.copyout accPtr(%a : memref<10xi32>) to varPtr(%arr : memref<10xi32>)
  return
}

// The unreachable blocks of a region are erased, and the region is lifted and
// inlined.

// CHECK-LABEL: func.func @unreachable_block(
// CHECK:         acc.compute_region ins(%{{.*}} = %{{.*}}, %[[A:.*]] = %{{.*}})
// CHECK-NOT:       scf.execute_region
// CHECK-NOT:       cf.
// CHECK:           %[[IS_ZERO:.*]] = arith.cmpi eq
// CHECK:           scf.if %[[IS_ZERO]] {
// CHECK:             memref.store %{{.*}}, %[[A]][%[[C0:.*]]]
// CHECK:           }
// CHECK-NOT:       memref.store
// CHECK:           acc.yield
func.func @unreachable_block(%arr: memref<10xi32>, %n: index) {
  %a = acc.copyin varPtr(%arr : memref<10xi32>) -> memref<10xi32>
  acc.parallel dataOperands(%a : memref<10xi32>) {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %is_zero = arith.cmpi eq, %n, %c0 : index
    scf.execute_region {
      cf.cond_br %is_zero, ^bb1, ^exit
    ^dead:
      memref.store %c1_i32, %a[%n] : memref<10xi32>
      cf.br ^exit
    ^bb1:
      memref.store %c1_i32, %a[%c0] : memref<10xi32>
      cf.br ^exit
    ^exit:
      scf.yield
    }
    acc.yield
  }
  acc.copyout accPtr(%a : memref<10xi32>) to varPtr(%arr : memref<10xi32>)
  return
}
