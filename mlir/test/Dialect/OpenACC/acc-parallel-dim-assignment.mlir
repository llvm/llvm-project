// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @single_loop_default_widths
func.func @single_loop_default_widths() {
  // CHECK: %[[BX:.*]] = acc.par_width %c10{{.*}} par_dim(#acc.par_dim<block_x>)
  // CHECK: %[[TX:.*]] = acc.par_width %c128{{.*}} par_dim(#acc.par_dim<thread_x>)
  // CHECK: acc.compute_region launch(%{{.*}} = %[[BX]], %{{.*}} = %[[TX]])
  // CHECK:   scf.parallel
  // CHECK:   acc.grid_covers_trip_count
  // CHECK-SAME: acc.par_dims = #acc<par_dims[block_x, thread_x]>
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1280 = arith.constant 1280 : index
    scf.parallel (%i) = (%c0) to (%c1280) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: func.func @nested_loops_2d
func.func @nested_loops_2d() {
  // CHECK: %[[BX:.*]] = acc.par_width %c128{{.*}} par_dim(#acc.par_dim<block_x>)
  // CHECK: %[[TX:.*]] = acc.par_width %c128{{.*}} par_dim(#acc.par_dim<thread_x>)
  // CHECK: acc.compute_region launch(%{{.*}} = %[[BX]], %{{.*}} = %[[TX]])
  // CHECK:   scf.parallel
  // CHECK:     scf.parallel
  // CHECK:     acc.par_dims = #acc<par_dims[thread_x]>
  // CHECK:   acc.grid_covers_trip_count
  // CHECK-SAME: acc.par_dims = #acc<par_dims[block_x]>
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index
    scf.parallel (%i) = (%c0) to (%c128) step (%c1) {
      scf.parallel (%j) = (%c0) to (%c64) step (%c1) {
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: func.func @descriptive_pins_unused_dim
func.func @descriptive_pins_unused_dim() {
  %c4 = arith.constant 4 : index
  %ty = acc.par_width %c4 par_dim(#acc.par_dim<thread_y>)
  // CHECK: %[[TY1:.*]] = acc.par_width %c1{{.*}} par_dim(#acc.par_dim<thread_y>)
  // CHECK: acc.compute_region launch(%{{.*}} = %[[TY1]])
  acc.compute_region launch(%arg0 = %ty) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1024 = arith.constant 1024 : index
    scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[sequential]>}
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  return
}
