// RUN: mlir-opt --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" %s --split-input-file | FileCheck %s

// A gang-level parallel loop whose trip count depends on a CFG block argument
// living inside an scf.execute_region (unstructured control flow, e.g. a STOP
// inside a conditional in the loop nest). The bound is not available outside
// the kernel, so it cannot be hoisted for a computed grid size; the pass must
// fall back to the default grid size instead of cloning ops that reference the
// block argument (which previously left a dangling use and crashed on erase).
// CHECK-LABEL: @tc_cfg_block_arg
// CHECK: %[[C1000:.*]] = arith.constant 1000 : index
// CHECK: acc.par_width %[[C1000]] par_dim(#acc.par_dim<block_x>)
// CHECK: acc.compute_region

func.func @tc_cfg_block_arg() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    scf.execute_region {
      cf.br ^bb1(%c1_i64 : i64)
    ^bb1(%iv: i64):  // 2 preds
      %cond = arith.cmpi sgt, %iv, %c0_i64 : i64
      cf.cond_br %cond, ^bb2, ^bb3
    ^bb2:
      %ub = arith.index_cast %iv : i64 to index
      scf.parallel (%arg0) = (%c0) to (%ub) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      %next = arith.subi %iv, %c1_i64 : i64
      cf.br ^bb1(%next : i64)
    ^bb3:
      scf.yield
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
