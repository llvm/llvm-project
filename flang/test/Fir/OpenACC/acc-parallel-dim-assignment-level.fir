// RUN: fir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s

// CHECK-LABEL: @empty_par_dim_3d
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
// CHECK: acc.yield
func.func @empty_par_dim_3d() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
      scf.parallel (%arg8) = (%c1) to (%c4) step (%c1) {
        scf.parallel (%arg9) = (%c1) to (%c32) step (%c1) {
          scf.reduce
        }
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// partial loops marked as independent and others with explicit parallelism
// CHECK-LABEL: @partial
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[thread_y]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
// CHECK: acc.yield
func.func @partial() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
      scf.parallel (%arg8) = (%c1) to (%c4) step (%c1) {
        scf.parallel (%arg9) = (%c1) to (%c32) step (%c1) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_y]>}
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: @gv2
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
// CHECK: acc.yield
func.func @gv2() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c40 = arith.constant 40 : index
    %c128 = arith.constant 128 : index
    scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
      scf.parallel (%arg8) = (%c1) to (%c40) step (%c1) {
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: @gv1
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>
// CHECK: acc.yield
func.func @gv1() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----
// CHECK-LABEL: @empty_par_dim_4d
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
// CHECK: acc.yield
func.func @empty_par_dim_4d() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    scf.parallel (%arg6) = (%c1) to (%c256) step (%c1) {
      scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
        scf.parallel (%arg8) = (%c1) to (%c4) step (%c1) {
          scf.parallel (%arg9) = (%c1) to (%c32) step (%c1) {
            scf.reduce
          }
          scf.reduce
        }
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----
// CHECK-LABEL: @outer_seq_4d
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
// CHECK: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: acc.yield
func.func @outer_seq_4d() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    scf.parallel (%arg6) = (%c1) to (%c256) step (%c1) {
      scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
        scf.parallel (%arg8) = (%c1) to (%c4) step (%c1) {
          scf.parallel (%arg9) = (%c1) to (%c32) step (%c1) {
            scf.reduce
          }
          scf.reduce
        }
        scf.reduce
      }
      scf.reduce
    } {acc.par_dims = #acc<par_dims[sequential]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: @add_worker_4d
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[thread_y]>
// CHECK: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
// CHECK: acc.yield
func.func @add_worker_4d() {
  %c32_pw = arith.constant 32 : index
  %worker = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_y>)
  acc.compute_region launch(%arg1 = %worker) {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    scf.parallel (%arg6) = (%c1) to (%c256) step (%c1) {
      scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
        scf.parallel (%arg8) = (%c1) to (%c4) step (%c1) {
          scf.parallel (%arg9) = (%c1) to (%c32) step (%c1) {
            scf.reduce
          }
          scf.reduce
        }
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: @sibling_lp
// CHECK: acc.compute_region
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.par_dims = #acc<par_dims[block_x]>
func.func @sibling_lp() {
  %c1_pw = arith.constant 1 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_x>)
  %tx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%arg1 = %bx, %arg2 = %tx) {
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    scf.parallel (%arg6) = (%c1) to (%c256) step (%c1) {
      scf.parallel (%arg7) = (%c1) to (%c128) step (%c1) {
        scf.reduce
      }
      scf.parallel (%arg8) = (%c1) to (%c128) step (%c1) {
        scf.reduce
      }
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// Single parallel loop marked sequential only; pass adds a solo seq par_width.
// CHECK-LABEL: @kernel_seq_only
// CHECK: %[[SEQ_PW:.*]] = acc.par_width {{.*}} par_dim(#acc.par_dim<sequential>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[SEQ_PW]]) {
// CHECK: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: acc.yield
func.func @kernel_seq_only() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    scf.parallel (%arg0) = (%c0) to (%c32) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[sequential]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// Outer loop = vector (thread_x), inner = sequential. Pass keeps both par_dims
// on the loops; seq par_width is materialized but omitted from acc.compute_region launch args.
// CHECK-LABEL: @kernel_vector_then_seq
// CHECK-DAG: %[[VEC_PW:.*]] = acc.par_width {{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK-DAG: acc.par_width {{.*}} par_dim(#acc.par_dim<sequential>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[VEC_PW]]) {
// Inner sequential appears before outer thread_x in the nested region text.
// CHECK-DAG: acc.par_dims = #acc<par_dims[sequential]>
// CHECK-DAG: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK: acc.yield
func.func @kernel_vector_then_seq() {
  acc.compute_region {
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    scf.parallel (%arg0) = (%c1) to (%c128) step (%c1) {
      scf.parallel (%arg1) = (%c1) to (%c32) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// Seq acc routine called inside the parallel loop: pass records sequential
// parallelism from the callee (extra seq par_width; dropped from acc.compute_region
// when gang/vector launch sizes are also present).
// CHECK-LABEL: @kernel_calls_seq_routine
// CHECK-DAG: acc.par_width {{.*}} par_dim(#acc.par_dim<sequential>)
// CHECK-DAG: %[[BX_PW:.*]] = acc.par_width {{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK-DAG: %[[TX_PW:.*]] = acc.par_width {{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[BX_PW]], %{{.*}} = %[[TX_PW]]) {
// CHECK: fir.call @_QPpdlevelPseq_callee()
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>
// CHECK: acc.yield
acc.routine @acc_routine_seq_pdlevel func(@_QPpdlevelPseq_callee) seq
func.func @kernel_calls_seq_routine() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    scf.parallel (%arg0) = (%c0) to (%c64) step (%c1) {
      fir.call @_QPpdlevelPseq_callee() : () -> ()
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
func.func private @_QPpdlevelPseq_callee()
    attributes {acc.routine_info = #acc.routine_info<[@acc_routine_seq_pdlevel]>}

// -----

// Outer loop pre-marked block_x; two sibling inner scf.parallel loops (one
// with a nested parallel).

// CHECK-LABEL: @sibling_nest_with_block_x
// CHECK: acc.kernel_environment
// CHECK-DAG: par_dim(#acc.par_dim<thread_y>)
// CHECK-DAG: par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region
// CHECK-DAG: } {acc.par_dims = #acc<par_dims[thread_y, thread_x]>}
// CHECK-DAG: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK-DAG: } {acc.par_dims = #acc<par_dims[thread_y]>}
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x]>}
// CHECK: acc.yield

func.func @sibling_nest_with_block_x() {
  acc.kernel_environment {
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %ty = acc.par_width %c4 par_dim(#acc.par_dim<thread_y>)
    %tx = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%arg0 = %ty, %arg1 = %tx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c10 = arith.constant 10 : index
      scf.parallel (%i) = (%c0) to (%c10) step (%c1) {
        scf.parallel (%j) = (%c0) to (%c10) step (%c1) {
          scf.reduce
        }
        scf.parallel (%k) = (%c0) to (%c10) step (%c1) {
          scf.parallel (%m) = (%c0) to (%c10) step (%c1) {
            scf.reduce
          }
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

// Collapsed outer parallel with two inner size-2 loops.

// CHECK-LABEL: @collapsed_nest_small_inner
// CHECK-DAG: acc.par_width {{.*}} par_dim(#acc.par_dim<sequential>)
// CHECK-DAG: %[[BX_PW:.*]] = acc.par_width {{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK-DAG: %[[TX_PW:.*]] = acc.par_width {{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[BX_PW]], %{{.*}} = %[[TX_PW]]) {
// CHECK-DAG: acc.par_dims = #acc<par_dims[sequential]>
// CHECK-DAG: acc.par_dims = #acc<par_dims[sequential]>
// CHECK: } {acc.collapse_count = 2 : i64, acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: acc.yield
func.func @collapsed_nest_small_inner() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c10 = arith.constant 10 : index
    %trip = arith.muli %c10, %c10 : index
    scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
      %j = arith.remsi %i, %c10 : index
      %k = arith.divsi %i, %c10 : index
      scf.parallel (%m) = (%c0) to (%c2) step (%c1) {
        scf.parallel (%n) = (%c0) to (%c2) step (%c1) {
          scf.reduce
        }
        scf.reduce
      }
      scf.reduce
    } {acc.collapse_count = 2 : i64}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: @gang_for_reduction_nest
// CHECK: acc.kernel_environment
// CHECK-DAG: par_dim(#acc.par_dim<thread_x>)
// CHECK-DAG: par_dim(#acc.par_dim<block_x>)
// CHECK: acc.compute_region
// CHECK: scf.for
// CHECK-DAG: acc.par_dims = #acc<par_dims[thread_x]>
// CHECK-DAG: acc.par_dims = #acc<par_dims[sequential]>
// CHECK-DAG: acc.par_dims = #acc<par_dims[block_x]>
// CHECK-NOT: scf.for {{.*}}acc.par_dims
// CHECK: acc.yield
func.func @gang_for_reduction_nest() {
  %c32 = arith.constant 32 : index
  acc.kernel_environment {
    %tx = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%arg0 = %tx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c5 = arith.constant 5 : index
      %c30 = arith.constant 30 : index
      %c100 = arith.constant 100 : index
      scf.for %i = %c0 to %c30 step %c1 {
        scf.parallel (%j) = (%c0) to (%c5) step (%c1) {
          scf.parallel (%a) = (%c0) to (%c5) step (%c1) {
            scf.parallel (%b) = (%c0) to (%c5) step (%c1) {
              scf.parallel (%c) = (%c0) to (%c5) step (%c1) {
                scf.parallel (%d) = (%c0) to (%c100) step (%c1) {
                  scf.reduce
                } {acc.par_dims = #acc<par_dims[thread_x]>}
                scf.reduce
              }
              scf.reduce
            }
            scf.reduce
          }
          scf.reduce
        } {acc.par_dims = #acc<par_dims[sequential]>}
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  return
}

// -----

// The outer loop states its own gang level, so the thread level must reach the
// 4096-trip loop, not the 2-trip loop nested inside it.

// CHECK-LABEL: @given_block_x_small_tc_inner
// CHECK-DAG: acc.par_width {{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[block_x]>}
// CHECK: acc.yield
func.func @given_block_x_small_tc_inner() {
  acc.kernel_environment {
    %c128 = arith.constant 128 : index
    %bx = acc.par_width %c128 par_dim(#acc.par_dim<block_x>)
    acc.compute_region launch(%arg0 = %bx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c4096 = arith.constant 4096 : index
      %c128_0 = arith.constant 128 : index
      scf.parallel (%k) = (%c0) to (%c128_0) step (%c1) {
        scf.parallel (%j) = (%c0) to (%c4096) step (%c1) {
          scf.parallel (%jv) = (%c0) to (%c2) step (%c1) {
            scf.reduce
          }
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

// A loop given only a gang level also takes the thread level when nothing else
// in the nest uses it.

// CHECK-LABEL: @given_block_x_single_loop
// CHECK-DAG: acc.par_width {{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK-DAG: acc.par_width {{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: acc.yield
func.func @given_block_x_single_loop() {
  acc.kernel_environment {
    %c128 = arith.constant 128 : index
    %bx = acc.par_width %c128 par_dim(#acc.par_dim<block_x>)
    acc.compute_region launch(%arg0 = %bx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      scf.parallel (%i) = (%c0) to (%c4096) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// The gang loop must not take thread_x while handling the sequential branch:
// the other branch nested in it already uses thread_x.

// CHECK-LABEL: @given_block_x_sibling_thread_x_then_seq
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK: } {acc.par_dims = #acc<par_dims[block_x]>}
// CHECK: acc.yield
func.func @given_block_x_sibling_thread_x_then_seq() {
  acc.kernel_environment {
    %c128 = arith.constant 128 : index
    %bx = acc.par_width %c128 par_dim(#acc.par_dim<block_x>)
    acc.compute_region launch(%arg0 = %bx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      scf.parallel (%k) = (%c0) to (%c4096) step (%c1) {
        scf.parallel (%j) = (%c0) to (%c4096) step (%c1) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.parallel (%l) = (%c0) to (%c4096) step (%c1) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[sequential]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// Same nest with the branches swapped, so the thread_x branch is visited last.

// CHECK-LABEL: @given_block_x_sibling_seq_then_thread_x
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[block_x]>}
// CHECK: acc.yield
func.func @given_block_x_sibling_seq_then_thread_x() {
  acc.kernel_environment {
    %c128 = arith.constant 128 : index
    %bx = acc.par_width %c128 par_dim(#acc.par_dim<block_x>)
    acc.compute_region launch(%arg0 = %bx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      scf.parallel (%k) = (%c0) to (%c4096) step (%c1) {
        scf.parallel (%l) = (%c0) to (%c4096) step (%c1) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[sequential]>}
        scf.parallel (%j) = (%c0) to (%c4096) step (%c1) {
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// A loop given only a thread level also takes the grid level the launch
// carries; otherwise it runs its whole trip count in every block.

// CHECK-LABEL: @given_thread_x_covers_launch_block_x
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: acc.yield
func.func @given_thread_x_covers_launch_block_x() {
  acc.kernel_environment {
    %c2 = arith.constant 2 : index
    %bx = acc.par_width %c2 par_dim(#acc.par_dim<block_x>)
    acc.compute_region launch(%arg0 = %bx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      scf.parallel (%i) = (%c0) to (%c4096) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// No grid dimension in the launch, so there is nothing to cover and the stated
// thread level stands on its own.

// CHECK-LABEL: @given_thread_x_no_launch_block_x
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: acc.yield
func.func @given_thread_x_no_launch_block_x() {
  acc.kernel_environment {
    %c128 = arith.constant 128 : index
    %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%arg0 = %tx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      scf.parallel (%i) = (%c0) to (%c4096) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// A kernels region chooses its own mapping, so an unused grid dimension is
// pinned to one rather than handed to the loop.

// CHECK-LABEL: @given_thread_x_kernels_keeps_thread_level
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: acc.yield
func.func @given_thread_x_kernels_keeps_thread_level() {
  acc.kernel_environment {
    %c16 = arith.constant 16 : index
    %bx = acc.par_width %c16 par_dim(#acc.par_dim<block_x>)
    acc.compute_region launch(%arg0 = %bx) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      scf.parallel (%i) = (%c0) to (%c4096) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  return
}

// -----

// A gang routine body does not own the launch it sees, and runs in full in
// every gang. The grid level is legal here, so only that exemption applies.

// CHECK-LABEL: @given_thread_x_gang_routine_keeps_thread_level
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: acc.yield
acc.routine @acc_routine_gang_pdlevel func(@given_thread_x_gang_routine_keeps_thread_level) gang
func.func @given_thread_x_gang_routine_keeps_thread_level()
    attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_gang_pdlevel, <gang_dim1>, "gang_pdlevel_">} {
  %c2 = arith.constant 2 : index
  %bx = acc.par_width %c2 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%arg0 = %bx) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4096 = arith.constant 4096 : index
    scf.parallel (%i) = (%c0) to (%c4096) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
