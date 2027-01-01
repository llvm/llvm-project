// RUN: fir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s


// CHECK-LABEL: @seq
// CHECK: %[[PARWIDTH:.*]] = acc.par_width %[[C1:.*]] par_dim(#acc.par_dim<sequential>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PARWIDTH]])
func.func @seq() {
  acc.kernel_environment {
    acc.compute_region {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      scf.parallel (%arg2) = (%c0) to (%c32) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// CHECK-LABEL: @gv_nosize
// CHECK: acc.kernel_environment
// CHECK: acc.par_width %c1{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %c128{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>

func.func @gv_nosize() {
  acc.kernel_environment {
    acc.compute_region {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      scf.parallel (%arg2) = (%c0) to (%c32) step (%c1) {
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }

  return
}

// -----

// CHECK-LABEL: @g_2_v_nosize
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: %[[PARWIDTH0:.*]] = acc.par_width %[[C2]] par_dim(#acc.par_dim<block_x>)
// CHECK: acc.kernel_environment {
// CHECK:   %[[C0:.*]] = arith.constant 0 : index
// CHECK:   %[[C128:.*]] = arith.constant 128 : index
// CHECK:   %[[PARWIDTH1:.*]] = acc.par_width %[[C128]] par_dim(#acc.par_dim<thread_x>)
// CHECK:   acc.compute_region launch(%{{.*}} = %[[PARWIDTH0]], %{{.*}} = %[[PARWIDTH1]]) {
// CHECK:     %[[C256:.*]] = arith.constant 256 : index
// CHECK:     %[[C1:.*]] = arith.constant 1 : index
// CHECK:     scf.parallel (%arg2) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:       scf.reduce
// CHECK:     } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK:     acc.yield
// CHECK:   } <{origin = "acc.parallel"}>

func.func @g_2_v_nosize() {
  %c2 = arith.constant 2 : index
  %10 = acc.par_width %c2 par_dim(#acc.par_dim<block_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %10) {
      %c256 = arith.constant 256 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%arg3) = (%c0) to (%c256) step (%c1) {
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// CHECK-LABEL: @g_nosize_v_256
// CHECK: %[[C256:.*]] = arith.constant 256 : index
// CHECK: %[[PARWIDTH0:.*]] = acc.par_width %[[C256]] par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.kernel_environment
// CHECK: %[[PARWIDTH1:.*]] = acc.par_width %c1{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PARWIDTH0]], %{{.*}} = %[[PARWIDTH1]])
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}

func.func @g_nosize_v_256() {
  %c256 = arith.constant 256 : index
  %10 = acc.par_width %c256 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %10) {
      %c256_2 = arith.constant 256 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%arg3) = (%c0) to (%c256_2) step (%c1) {
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----
// CHECK-LABEL: @v_nosize
// CHECK: acc.kernel_environment {
// CHECK:   %[[C0:.*]] = arith.constant 0 : index
// CHECK:   %[[C128:.*]] = arith.constant 128 : index
// CHECK:   %[[PARWIDTH:.*]] = acc.par_width %[[C128]] par_dim(#acc.par_dim<thread_x>)
// CHECK:   acc.compute_region launch(%{{.*}} = %[[PARWIDTH]]) {
// CHECK:     scf.parallel (%arg1) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:       scf.reduce
// CHECK:     } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK:     acc.yield
// CHECK:   } <{origin = "acc.parallel"}>
// CHECK: }

func.func @v_nosize() {
  acc.kernel_environment {
    acc.compute_region {
      %c256_2 = arith.constant 256 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%arg3) = (%c0) to (%c256_2) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// CHECK-LABEL: @w_nosize_v_nosize
// CHECK: acc.kernel_environment {
// CHECK-DAG: %[[C32:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : index
// CHECK: %[[PARWIDTH0:.*]] = acc.par_width %[[C4]] par_dim(#acc.par_dim<thread_y>)
// CHECK: %[[PARWIDTH1:.*]] = acc.par_width %[[C32]] par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PARWIDTH0]], %{{.*}} = %[[PARWIDTH1]]) {
// CHECK:     scf.parallel (%arg2) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:       scf.reduce
// CHECK:     } {acc.par_dims = #acc<par_dims[thread_x, thread_y]>}
// CHECK:     acc.yield
// CHECK:   } <{origin = "acc.parallel"}>

func.func @w_nosize_v_nosize() {
  acc.kernel_environment {
    acc.compute_region {
      %c256_2 = arith.constant 256 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%arg3) = (%c0) to (%c256_2) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x, thread_y]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// CHECK-LABEL: @g_nosize_w_nosize_v_nosize
// CHECK: acc.kernel_environment
// CHECK: %[[PARWIDTH0:.*]] = acc.par_width %c2{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: %[[PARWIDTH1:.*]] = acc.par_width %c4{{.*}} par_dim(#acc.par_dim<thread_y>)
// CHECK: %[[PARWIDTH2:.*]] = acc.par_width %c32{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PARWIDTH0]], %{{.*}} = %[[PARWIDTH1]], %{{.*}} = %[[PARWIDTH2]])
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[thread_x, thread_y, block_x]>}

func.func @g_nosize_w_nosize_v_nosize() {
  acc.kernel_environment {
    acc.compute_region {
      %c256_2 = arith.constant 256 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%arg3) = (%c0) to (%c256_2) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x, thread_y, block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// CHECK-LABEL: @cuf_thread_z
// CHECK: %[[PARWIDTH0:.*]] = acc.par_width %{{.*}}par_dim(#acc.par_dim<block_x>)
// CHECK: %[[PARWIDTH1:.*]] = acc.par_width %{{.*}}par_dim(#acc.par_dim<block_y>)
// CHECK: %[[PARWIDTH2:.*]] = acc.par_width %{{.*}}par_dim(#acc.par_dim<block_z>)
// CHECK: %[[PARWIDTH3:.*]] = acc.par_width %{{.*}}par_dim(#acc.par_dim<thread_x>)
// CHECK: %[[PARWIDTH4:.*]] = acc.par_width %{{.*}}par_dim(#acc.par_dim<thread_y>)
// CHECK: %[[PARWIDTH5:.*]] = acc.par_width %{{.*}}par_dim(#acc.par_dim<thread_z>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PARWIDTH0]], %{{.*}} = %[[PARWIDTH1]], %{{.*}} = %[[PARWIDTH2]], %{{.*}} = %[[PARWIDTH3]], %{{.*}} = %[[PARWIDTH4]], %{{.*}} = %[[PARWIDTH5]])

func.func @cuf_thread_z() {
  %21 = acc.par_width par_dim(#acc.par_dim<block_x>)
  %22 = acc.par_width par_dim(#acc.par_dim<block_y>)
  %23 = acc.par_width par_dim(#acc.par_dim<block_z>)
  %24 = acc.par_width par_dim(#acc.par_dim<thread_x>)
  %25 = acc.par_width par_dim(#acc.par_dim<thread_y>)
  %26 = acc.par_width par_dim(#acc.par_dim<thread_z>)
  acc.compute_region launch(%arg1 = %21, %arg2 = %22, %arg3 = %23, %arg4 = %24, %arg5 = %25, %arg6 = %26) {
    %c1_4 = arith.constant 1 : index
    %c30 = arith.constant 30 : index
    %c50 = arith.constant 50 : index
    %c70 = arith.constant 70 : index
    scf.parallel (%arg7) = (%c1_4) to (%c30) step (%c1_4) {
      scf.parallel (%arg8) = (%c1_4) to (%c50) step (%c1_4) {
        scf.parallel (%arg9) = (%c1_4) to (%c70) step (%c1_4) {
          scf.reduce
        }
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "cuf.kernel", par_mapping = #acc.par_mapping<explicit>}>
  return
}

// -----

// CHECK-LABEL: @routine_vec
// CHECK: acc.par_dims = #acc<par_dims[block_x]>

acc.routine @acc_routine_0 func(@_QMm1Pfunc) vector
func.func @routine_vec() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2048 = arith.constant 2048 : index
    scf.parallel (%arg0) = (%c0) to (%c2048) step (%c1) {
      fir.call @_QMm1Pfunc() : () -> ()
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
func.func private @_QMm1Pfunc() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_0]>}

// -----
// CUF kernel with nested loops - test compound parallel dimensions
// CHECK-LABEL: @cuf_kernel_nested_2d
// CHECK: %[[PAR_WIDTH_0:.*]] = acc.par_width %{{.*}} par_dim(#acc.par_dim<block_y>)
// CHECK: %[[PAR_WIDTH_1:.*]] = acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: %[[PAR_WIDTH_2:.*]] = acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PAR_WIDTH_0]], %{{.*}} = %[[PAR_WIDTH_1]], %{{.*}} = %[[PAR_WIDTH_2]])
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[block_y]>
// CHECK: acc.yield

func.func @cuf_kernel_nested_2d() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c40 = arith.constant 40 : index
    %c80 = arith.constant 80 : index
    scf.parallel (%arg0) = (%c1) to (%c40) step (%c1) {
      scf.parallel (%arg1) = (%c1) to (%c80) step (%c1) {
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "cuf.kernel", par_mapping = #acc.par_mapping<explicit>}>
  return
}

// -----

// CUF kernel with single loop - should still get gang+vector
// CHECK-LABEL: @cuf_kernel_single_loop
// CHECK: %[[PAR_WIDTH_1:.*]] = acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: %[[PAR_WIDTH_2:.*]] = acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PAR_WIDTH_1]], %{{.*}} = %[[PAR_WIDTH_2]])
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>
// CHECK: acc.yield

func.func @cuf_kernel_single_loop() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c80 = arith.constant 80 : index
    scf.parallel (%arg0) = (%c1) to (%c80) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "cuf.kernel", par_mapping = #acc.par_mapping<explicit>}>
  return
}

// -----

// CHECK-LABEL: @call_size_overwrite
// CHECK: %[[C64:.*]] = arith.constant 64 : index
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: %[[PARWIDTH0:.*]] = acc.par_width %[[C1]] par_dim(#acc.par_dim<block_x>)
// CHECK: %[[PARWIDTH1:.*]] = acc.par_width %[[C64]] par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.kernel_environment {
// CHECK:   %[[C32:.*]] = arith.constant 32 : index
// CHECK:   %[[PARWIDTH2:.*]] = acc.par_width %[[C32]] par_dim(#acc.par_dim<thread_x>)
// CHECK:   acc.compute_region launch(%{{.*}} = %[[PARWIDTH0]], %{{.*}} = %[[PARWIDTH2]])

acc.routine @acc_routine_0 func(@_QMm1Pfunc) vector
func.func @call_size_overwrite() {
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %18 = acc.par_width %c1 par_dim(#acc.par_dim<block_x>)
  %19 = acc.par_width %c64 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %18, %arg2 = %19) {
      fir.call @_QMm1Pfunc() : () -> ()
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}
func.func private @_QMm1Pfunc() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_0]>}

// -----

// CHECK-LABEL: @nested_region_
// CHECK:       scf.parallel (%{{.*}})
// CHECK-NEXT:    scf.execute_region {
// CHECK:           scf.parallel (%{{.*}})
// CHECK:             scf.reduce
// CHECK-NEXT:      } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK:         scf.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    scf.reduce
// CHECK-NEXT:    } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x]>}
// CHECK-NEXT:    acc.yield

func.func @nested_region_(%arg0: !fir.ref<!fir.array<10x10xi32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<i32> {fir.bindc_name = "r"}) attributes {fir.internal_name = "_QPnested_region"} {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10, %c10 : (index, index) -> !fir.shape<2>
  %2 = fir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnested_regionEa") : (!fir.ref<!fir.array<10x10xi32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<10x10xi32>>
  %7 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFnested_regionEr") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %8 = fir.convert %7 : (!fir.ref<i32>) -> memref<i32>
  %9 = acc.copyin varPtr(%2 : !fir.ref<!fir.array<10x10xi32>>) dataClause(acc_copy) implicit(true) name("a") -> !fir.ref<!fir.array<10x10xi32>>
  %10 = memref.load %8[] : memref<i32>
  acc.kernel_environment dataOperands(%9 : !fir.ref<!fir.array<10x10xi32>>) {
    acc.compute_region ins(%arg10 = %9, %arg11 = %10) : (!fir.ref<!fir.array<10x10xi32>>, i32) {
      %c16_1 = arith.constant 16 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c50_i32 = arith.constant 50 : i32
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c10_i32 = arith.constant 10 : i32
      %alloca_2 = memref.alloca() {acc.par_dims = #acc<par_dims[block_x]>} : memref<i32>
      memref.store %arg11, %alloca_2[] : memref<i32>
      scf.parallel (%arg2) = (%c0) to (%c16_1) step (%c1) {
        scf.execute_region {
          cf.br ^bb1(%c10_i32, %c1_i32 : i32, i32)
        ^bb1(%11: i32, %12: i32):  // 2 preds: ^bb0, ^bb4
          %13 = arith.cmpi sgt, %11, %c0_i32 : i32
          cf.cond_br %13, ^bb2, ^bb5
        ^bb2:  // 2 preds: ^bb1, ^bb3
          %14 = memref.load %alloca_2[] : memref<i32>
          %15 = arith.cmpi slt, %14, %c50_i32 : i32
          cf.cond_br %15, ^bb3, ^bb4
        ^bb3:  // pred: ^bb2
          %16 = fir.convert %arg10 : (!fir.ref<!fir.array<10x10xi32>>) -> memref<10x10xi32>
          %17 = arith.index_cast %12 : i32 to index
          %18 = arith.subi %17, %c1 : index
          scf.parallel (%arg3) = (%c0) to (%c16_1) step (%c1) {
            memref.store %c1_i32, %16[%18, %arg3] : memref<10x10xi32>
            scf.reduce
          }
          cf.br ^bb2
        ^bb4:  // pred: ^bb2
          %19 = arith.subi %11, %c1_i32 : i32
          %20 = arith.addi %12, %c1_i32 overflow<nsw> : i32
          cf.br ^bb1(%19, %20 : i32, i32)
        ^bb5:  // pred: ^bb1
          scf.yield
        }
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  acc.copyout accPtr(%9 : !fir.ref<!fir.array<10x10xi32>>) to varPtr(%2 : !fir.ref<!fir.array<10x10xi32>>) dataClause(acc_copy) implicit(true) name("a")
  return
}

// -----

// CHECK-LABEL: @_QQmain
// The constant block shape and trip count fold. The outer loop carries every
// thread width, so its grid is ceil(200 / (64 * 2 * 4)) = 1. The other two
// grid dimensions cover the trip count.
// CHECK: acc.par_width %c1{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %c200{{.*}} par_dim(#acc.par_dim<block_y>)
// CHECK: acc.par_width %c200{{.*}} par_dim(#acc.par_dim<block_z>)
// CHECK: acc.par_width %c64{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.par_width %c2{{.*}} par_dim(#acc.par_dim<thread_y>)
// CHECK: acc.par_width %c4{{.*}} par_dim(#acc.par_dim<thread_z>)
// CHECK: acc.compute_region launch

func.func @_QQmain() attributes {fir.bindc_name = "DO2"} {
  %21 = acc.par_width par_dim(#acc.par_dim<block_x>)
  %22 = acc.par_width par_dim(#acc.par_dim<block_y>)
  %23 = acc.par_width par_dim(#acc.par_dim<block_z>)
  %24 = acc.par_width par_dim(#acc.par_dim<thread_x>)
  %25 = acc.par_width par_dim(#acc.par_dim<thread_y>)
  %26 = acc.par_width par_dim(#acc.par_dim<thread_z>)
  acc.compute_region launch(%arg1 = %21, %arg2 = %22, %arg3 = %23, %arg4 = %24, %arg5 = %25, %arg6 = %26) {
    %c0_5 = arith.constant 0 : index
    %c200_6 = arith.constant 200 : index
    %c1_7 = arith.constant 1 : index
    scf.parallel (%arg7) = (%c0_5) to (%c200_6) step (%c1_7) {
      scf.parallel (%arg8) = (%c0_5) to (%c200_6) step (%c1_7) {
        scf.parallel (%arg9) = (%c0_5) to (%c200_6) step (%c1_7) {
          scf.reduce
        }
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{kernel_func_name = @_QQmain_cufk_6, kernel_module_name = @cuda_device_mod, origin = "cuf.kernel", par_mapping = #acc.par_mapping<explicit>}>
  return
}

// -----

// Outer `scf.parallel` is sequential; two same-depth inner `scf.parallel` loops
// (the second contains a nested parallel).

// CHECK-LABEL: func.func @seq_outer_sibling_nest
// CHECK: acc.compute_region launch
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[block_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}

func.func @seq_outer_sibling_nest() {
  acc.kernel_environment {
    acc.compute_region {
      %c10 = arith.constant 10 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.parallel (%i) = (%c0) to (%c10) step (%c1) {
        scf.parallel (%j) = (%c0) to (%c8) step (%c1) {
          scf.reduce
        }
        scf.parallel (%k) = (%c0) to (%c8) step (%c1) {
          scf.parallel (%m) = (%c0) to (%c8) step (%c1) {
            scf.reduce
          }
          scf.reduce
        }
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  return
}

// -----

// Two outermost loops in one region are each planned in turn, and both reach
// the same assignment. The launch is sized once for the whole region from a
// single representative loop, the last one found with par_dims, so only the
// second loop here sizes the grid from its own trip count and gets the
// marker. The first loop never reaches that sizing walk at all.

// CHECK-LABEL: func.func @two_outermost_loops_share_grid
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}

func.func @two_outermost_loops_share_grid() {
  acc.kernel_environment {
    acc.compute_region {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      scf.parallel (%i) = (%c0) to (%c64) step (%c1) {
        scf.reduce
      }
      scf.parallel (%j) = (%c0) to (%c64) step (%c1) {
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  return
}

// -----

// Inner scf.parallel bound depends on an enclosing scf.for IV, so it cannot be
// hoisted out of the compute region and falls back to the default grid width.
// CHECK-LABEL: @min_nonlaunch_blockarg_not_hoistable
// CHECK: acc.par_width %c1000{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %c128{{.*}} par_dim(#acc.par_dim<thread_x>)

func.func @min_nonlaunch_blockarg_not_hoistable() {
  acc.kernel_environment {
    acc.compute_region {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index

      scf.for %iv = %c0 to %c8 step %c1 {
        %ub = arith.addi %iv, %c1 : index
        scf.parallel (%j) = (%c0) to (%ub) step (%c1) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      }

      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  return
}
// -----

// Nested parallels with launch widths thread_y + thread_x.

// CHECK-LABEL: func.func @sibling_nest_default_assignment
// CHECK: acc.kernel_environment
// CHECK-DAG: par_dim(#acc.par_dim<thread_y>)
// CHECK-DAG: par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region
// CHECK-DAG: } {acc.par_dims = #acc<par_dims[thread_y, thread_x]>}
// CHECK-DAG: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK-DAG: } {acc.par_dims = #acc<par_dims[thread_y]>}
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x]>}
// CHECK: acc.yield

func.func @sibling_nest_default_assignment() {
  acc.kernel_environment {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %259 = acc.par_width %c1 par_dim(#acc.par_dim<thread_y>)
    %260 = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%arg17 = %259, %arg18 = %260) {
      %c0_5 = arith.constant 0 : index
      %c1_6 = arith.constant 1 : index
      %c1_10 = arith.constant 10 : index
      scf.parallel (%arg34) = (%c0_5) to (%c1_10) step (%c1_6) {
        scf.parallel (%arg35) = (%c0_5) to (%c1_10) step (%c1_6) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.parallel (%arg35) = (%c0_5) to (%c1_10) step (%c1_6) {
          scf.parallel (%arg36) = (%c0_5) to (%c1_10) step (%c1_6) {
            scf.reduce
          } {acc.par_dims = #acc<par_dims[thread_x]>}
          scf.reduce
        }
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// A worker-only block below the subgroup size keeps its single-thread rows: the
// workers are the subgroup lanes, so widening thread_x would only add lanes
// that redo the same work.
// CHECK-LABEL: @w_16_v_1_keeps_single_thread_rows
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: acc.par_width %[[C1]] par_dim(#acc.par_dim<thread_x>)
// CHECK-DAG: acc.par_width %[[C16]] par_dim(#acc.par_dim<thread_y>)
// CHECK: acc.compute_region
// CHECK-NOT: arith.constant 32 : index

func.func @w_16_v_1_keeps_single_thread_rows() {
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %0 = acc.par_width %c1 par_dim(#acc.par_dim<thread_x>)
  %1 = acc.par_width %c16 par_dim(#acc.par_dim<thread_y>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %0, %arg2 = %1) {
      %c256 = arith.constant 256 : index
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      scf.parallel (%arg3) = (%c0) to (%c256) step (%c1_0) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_y]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// A kernels loop that stays sequential still carries the gang(num) launch
// width. That dimension is unused (no scf.parallel / no gang-level routine),
// so collapse it to 1. A vector routine call still requires thread_x.

// CHECK-LABEL: func.func @kernels_unused_gang_with_vector_routine
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: acc.par_width %[[C1]] par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)

acc.routine @acc_routine_unused_gang func(@_QPunused_gang_callee) vector
func.func @kernels_unused_gang_with_vector_routine() {
  %c10 = arith.constant 10 : index
  %0 = acc.par_width %c10 par_dim(#acc.par_dim<block_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg0 = %0) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c100 = arith.constant 100 : index
      scf.for %i = %c0 to %c100 step %c1 {
        fir.call @_QPunused_gang_callee() : () -> ()
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  return
}
func.func private @_QPunused_gang_callee() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_unused_gang]>}

// -----

// A loop that already has a non-sequential par_dim is a given level, not a
// freeze: extra thread (worker) dimensions can still be added. Inner comes in
// as thread_x and outer as block_x; thread_y from the launch is attached to
// the inner loop. Sequential remains frozen and is not widened.
// CHECK-LABEL: @given_thread_x_gains_worker
// CHECK: acc.compute_region
// CHECK: scf.parallel
// CHECK: scf.parallel
// CHECK: acc.par_dims = #acc<par_dims[thread_y, thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
// CHECK: acc.par_dims = #acc<par_dims[sequential]>

func.func @given_thread_x_gains_worker() {
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %thread_y = acc.par_width %c4 par_dim(#acc.par_dim<thread_y>)
  %thread_x = acc.par_width %c1 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg0 = %thread_y, %arg1 = %thread_x) {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      scf.parallel (%j) = (%c0) to (%c32) step (%c1_0) {
        scf.parallel (%i) = (%c0) to (%c32) step (%c1_0) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      scf.parallel (%k) = (%c0) to (%c32) step (%c1_0) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// One gang (block_x) loop with two sibling nests: a 1d vector loop, then a 2d
// worker × vector nest. The vector sibling is a different branch than the
// worker nest, so getAvailableParallelism must walk the compute region and
// treat the worker dim as available. That lets the 1d vector loop also pick
// up thread_y.
// CHECK-LABEL: func.func @block_x_vector_and_worker_vector_siblings
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[thread_y, thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[thread_y]>}
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x]>}

func.func @block_x_vector_and_worker_vector_siblings() {
  acc.kernel_environment {
    acc.compute_region {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c256 = arith.constant 256 : index
      scf.parallel (%g) = (%c0) to (%c256) step (%c1) {
        scf.parallel (%v1) = (%c0) to (%c32) step (%c1) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.parallel (%w) = (%c0) to (%c32) step (%c1) {
          scf.parallel (%v2) = (%c0) to (%c32) step (%c1) {
            scf.reduce
          } {acc.par_dims = #acc<par_dims[thread_x]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_y]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

