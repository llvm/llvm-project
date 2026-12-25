// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s

// Non-power-of-two inner trip is rounded up for shuffle (20 -> 32).
// CHECK-LABEL: @array_gang_reduction_thread_x_pow2
// CHECK: acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
// CHECK-NOT: acc.par_width %c20 par_dim(#acc.par_dim<thread_x>)
// CHECK-NOT: acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)

func.func @array_gang_reduction_thread_x_pow2(%arg0: memref<20xf32>, %arg1: memref<20xf32>) {
  %copyin_red = acc.copyin varPtr(%arg0 : memref<20xf32>) dataClause(acc_reduction) -> memref<20xf32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<20xf32>) -> memref<20xf32>
  acc.kernel_environment dataOperands(%copyin_red, %copyin_data : memref<20xf32>, memref<20xf32>) {
    acc.compute_region ins(%arg10 = %copyin_red, %arg11 = %copyin_data) : (memref<20xf32>, memref<20xf32>) {
      %trip = arith.constant 1000 : index
      %inner = arith.constant 20 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        scf.parallel (%k) = (%c0) to (%inner) step (%c1) {
          %v = memref.load %arg11[%k] : memref<20xf32>
          memref.store %v, %arg10[%k] : memref<20xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  acc.copyout accPtr(%copyin_red : memref<20xf32>) to varPtr(%arg0 : memref<20xf32>) dataClause(acc_reduction)
  acc.copyout accPtr(%copyin_data : memref<20xf32>) to varPtr(%arg1 : memref<20xf32>)
  return
}

// -----

// Reduction copyin attached only via acc.data dataOperands (outside the region).
// The constant trip count folds, and block_x is capped at 65535.
// CHECK-LABEL: @data_op_gang_reduction_grid_cap
// CHECK-NOT: %c2147483647
// CHECK: acc.par_width %c65535{{.*}} par_dim(#acc.par_dim<block_x>)

func.func @data_op_gang_reduction_grid_cap(%arg0: memref<i32>, %arg1: memref<8388608xi32>) {
  %copyin_red = acc.copyin varPtr(%arg0 : memref<i32>) dataClause(acc_reduction) -> memref<i32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<8388608xi32>) -> memref<8388608xi32>
  acc.data dataOperands(%copyin_red, %copyin_data : memref<i32>, memref<8388608xi32>) {
    acc.compute_region ins(%arg11 = %copyin_data) : (memref<8388608xi32>) {
      %trip = arith.constant 8388608 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        %v = memref.load %arg11[%i] : memref<8388608xi32>
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
    acc.terminator
  }
  acc.copyout accPtr(%copyin_red : memref<i32>) to varPtr(%arg0 : memref<i32>) dataClause(acc_reduction)
  acc.copyout accPtr(%copyin_data : memref<8388608xi32>) to varPtr(%arg1 : memref<8388608xi32>)
  return
}

// -----

// Collapsed block_x+thread_y+thread_x keeps the 2D default dims (32x4) and does
// not overwrite thread_x with min(trip, 128).
// CHECK-LABEL: @collapsed_gwv_keeps_2d_thread_x
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %c4{{.*}} par_dim(#acc.par_dim<thread_y>)
// CHECK: acc.par_width %c32{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK-NOT: acc.par_width %c128{{.*}} par_dim(#acc.par_dim<thread_x>)

func.func @collapsed_gwv_keeps_2d_thread_x(%arg0: memref<1000000xf32>, %arg1: memref<1000000xf32>) {
  %copyin_out = acc.copyin varPtr(%arg0 : memref<1000000xf32>) -> memref<1000000xf32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<1000000xf32>) -> memref<1000000xf32>
  acc.kernel_environment dataOperands(%copyin_out, %copyin_data : memref<1000000xf32>, memref<1000000xf32>) {
    acc.compute_region ins(%arg10 = %copyin_out, %arg11 = %copyin_data) : (memref<1000000xf32>, memref<1000000xf32>) {
      %trip = arith.constant 1000000 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        %v = memref.load %arg11[%i] : memref<1000000xf32>
        memref.store %v, %arg10[%i] : memref<1000000xf32>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x, thread_y, thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  acc.copyout accPtr(%copyin_out : memref<1000000xf32>) to varPtr(%arg0 : memref<1000000xf32>)
  acc.copyout accPtr(%copyin_data : memref<1000000xf32>) to varPtr(%arg1 : memref<1000000xf32>)
  return
}

// -----

// An unrelated pure thread_x loop must not supply the thread_x width even when
// it is the last parallel in the region (kernelLoop handle). Infer from the
// vector loop under block_x (16).
// CHECK-LABEL: @thread_x_ignores_unrelated_vector
// CHECK: acc.par_width %c16 par_dim(#acc.par_dim<thread_x>)
// CHECK-NOT: acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
// CHECK-NOT: acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)

func.func @thread_x_ignores_unrelated_vector(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<4xf32>) {
  %copyin_red = acc.copyin varPtr(%arg0 : memref<16xf32>) dataClause(acc_reduction) -> memref<16xf32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<16xf32>) -> memref<16xf32>
  %copyin_other = acc.copyin varPtr(%arg2 : memref<4xf32>) -> memref<4xf32>
  acc.kernel_environment dataOperands(%copyin_red, %copyin_data, %copyin_other : memref<16xf32>, memref<16xf32>, memref<4xf32>) {
    acc.compute_region ins(%arg10 = %copyin_red, %arg11 = %copyin_data, %arg12 = %copyin_other) : (memref<16xf32>, memref<16xf32>, memref<4xf32>) {
      %trip = arith.constant 1000 : index
      %inner = arith.constant 16 : index
      %unrelated = arith.constant 4 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        scf.parallel (%k) = (%c0) to (%inner) step (%c1) {
          %v = memref.load %arg11[%k] : memref<16xf32>
          memref.store %v, %arg10[%k] : memref<16xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      // Unrelated vector loop last in the region; must not win thread_x inference.
      scf.parallel (%t) = (%c0) to (%unrelated) step (%c1) {
        %v = memref.load %arg12[%t] : memref<4xf32>
        memref.store %v, %arg12[%t] : memref<4xf32>
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  acc.copyout accPtr(%copyin_red : memref<16xf32>) to varPtr(%arg0 : memref<16xf32>) dataClause(acc_reduction)
  acc.copyout accPtr(%copyin_data : memref<16xf32>) to varPtr(%arg1 : memref<16xf32>)
  acc.copyout accPtr(%copyin_other : memref<4xf32>) to varPtr(%arg2 : memref<4xf32>)
  return
}

// -----

// Dynamic inner trip uses the runtime clamp path (minui with 128), not a
// folded power-of-two constant.
// CHECK-LABEL: @array_gang_reduction_dynamic_thread_x
// CHECK-DAG: %[[C128:.*]] = arith.constant 128 : index
// CHECK: %[[CLAMP:.*]] = arith.minui %{{.*}}, %[[C128]] : index
// CHECK: acc.par_width %[[CLAMP]] par_dim(#acc.par_dim<thread_x>)
// CHECK-NOT: acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)

func.func @array_gang_reduction_dynamic_thread_x(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %inner: index) {
  %copyin_red = acc.copyin varPtr(%arg0 : memref<?xf32>) dataClause(acc_reduction) -> memref<?xf32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<?xf32>) -> memref<?xf32>
  acc.kernel_environment dataOperands(%copyin_red, %copyin_data : memref<?xf32>, memref<?xf32>) {
    acc.compute_region ins(%arg10 = %copyin_red, %arg11 = %copyin_data, %arg12 = %inner) : (memref<?xf32>, memref<?xf32>, index) {
      %trip = arith.constant 1000 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        scf.parallel (%k) = (%c0) to (%arg12) step (%c1) {
          %v = memref.load %arg11[%k] : memref<?xf32>
          memref.store %v, %arg10[%k] : memref<?xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  acc.copyout accPtr(%copyin_red : memref<?xf32>) to varPtr(%arg0 : memref<?xf32>) dataClause(acc_reduction)
  acc.copyout accPtr(%copyin_data : memref<?xf32>) to varPtr(%arg1 : memref<?xf32>)
  return
}

// -----

// Negative chunk size is treated as 1, so divisor is block_size * 1.
// ThreadX=32, trip=1024, chunk=-1 => grid = 1024 / 32 = 32. Folding gives the
// grid its own constant, distinct from the thread width's constant.
// CHECK-LABEL: @chunk_size_negative
// CHECK: acc.par_width %c32{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: acc.par_width %c32{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.compute_region launch
// CHECK: acc.chunk_size = #acc.chunk_size<-1>

func.func @chunk_size_negative() {
  %c32 = arith.constant 32 : index
  %thread_x = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %thread_x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.reduce
      } {acc.chunk_size = #acc.chunk_size<-1>, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// A runtime trip count has no constant operand for the grid arithmetic to
// fold, so the comparison, select, division, and clamps stay.
// CHECK-LABEL: @dynamic_trip_does_not_fold
// CHECK: %[[CMP:.*]] = arith.cmpi slt, %{{.*}}, %{{.*}} : index
// CHECK: %[[TRIP:.*]] = arith.select %[[CMP]], %{{.*}}, %{{.*}} : index
// CHECK: %[[DIV:.*]] = arith.ceildivui %[[TRIP]], %{{.*}} : index
// CHECK: %[[MAX:.*]] = arith.maxui %[[DIV]], %{{.*}} : index
// CHECK: %[[GRID:.*]] = arith.minui %[[MAX]], %{{.*}} : index
// CHECK: acc.par_width %[[GRID]] par_dim(#acc.par_dim<block_x>)

func.func @dynamic_trip_does_not_fold(%n: index) {
  acc.kernel_environment {
    acc.compute_region ins(%arg0 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%arg0) step (%c1) {
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// Trip count 8388480 with a 128-wide thread block is exactly 65535 blocks, so
// the cap does not bind and the loop stays marked as covered by its grid.
// CHECK-LABEL: @no_gang_reduction_grid_fits
// CHECK: acc.par_width %c65535{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}

func.func @no_gang_reduction_grid_fits(%arg1: memref<8388480xi32>) {
  %copyin_data = acc.copyin varPtr(%arg1 : memref<8388480xi32>) -> memref<8388480xi32>
  acc.kernel_environment dataOperands(%copyin_data : memref<8388480xi32>) {
    acc.compute_region ins(%arg11 = %copyin_data) : (memref<8388480xi32>) {
      %trip = arith.constant 8388480 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        %v = memref.load %arg11[%i] : memref<8388480xi32>
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  acc.copyout accPtr(%copyin_data : memref<8388480xi32>) to varPtr(%arg1 : memref<8388480xi32>)
  return
}

// -----

// Block-level gang reduction: the 8388608-trip loop would need 65536 blocks of
// 128 threads, so gridDim.x is capped at 65535.
// CHECK-LABEL: @gang_reduction_grid_cap
// CHECK-NOT: %c2147483647
// CHECK: acc.par_width %c65535{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK-NOT: acc.par_width %c65536{{.*}} par_dim(#acc.par_dim<block_x>)

func.func @gang_reduction_grid_cap(%arg0: memref<i32>, %arg1: memref<8388608xi32>) {
  %copyin_red = acc.copyin varPtr(%arg0 : memref<i32>) dataClause(acc_reduction) -> memref<i32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<8388608xi32>) -> memref<8388608xi32>
  acc.kernel_environment dataOperands(%copyin_red, %copyin_data : memref<i32>, memref<8388608xi32>) {
    acc.compute_region ins(%arg11 = %copyin_data) : (memref<8388608xi32>) {
      %trip = arith.constant 8388608 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c0_i32 = arith.constant 0 : i32
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) init (%c0_i32) -> i32 {
        %v = memref.load %arg11[%i] : memref<8388608xi32>
        scf.reduce(%v : i32) {
        ^bb0(%lhs: i32, %rhs: i32):
          %sum = arith.addi %lhs, %rhs : i32
          scf.reduce.return %sum : i32
        }
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  acc.copyout accPtr(%copyin_red : memref<i32>) to varPtr(%arg0 : memref<i32>) dataClause(acc_reduction)
  acc.copyout accPtr(%copyin_data : memref<8388608xi32>) to varPtr(%arg1 : memref<8388608xi32>)
  return
}

// -----

// Implicit gang reduction: the accumulator is carried only by the scf.parallel
// init/reduce results, with no acc_reduction copyin. Gangs still accumulate
// across blocks, so gridDim.x is capped at 65535 as in the explicit case.
// CHECK-LABEL: @implicit_gang_reduction_grid_cap
// CHECK-NOT: %c2147483647
// CHECK: acc.par_width %c65535{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK-NOT: acc.par_width %c65536{{.*}} par_dim(#acc.par_dim<block_x>)

func.func @implicit_gang_reduction_grid_cap(%arg0: memref<i32>, %arg1: memref<8388608xi32>) {
  %copyin_red = acc.copyin varPtr(%arg0 : memref<i32>) -> memref<i32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<8388608xi32>) -> memref<8388608xi32>
  acc.kernel_environment dataOperands(%copyin_red, %copyin_data : memref<i32>, memref<8388608xi32>) {
    acc.compute_region ins(%arg11 = %copyin_data) : (memref<8388608xi32>) {
      %trip = arith.constant 8388608 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c0_i32 = arith.constant 0 : i32
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) init (%c0_i32) -> i32 {
        %v = memref.load %arg11[%i] : memref<8388608xi32>
        scf.reduce(%v : i32) {
        ^bb0(%lhs: i32, %rhs: i32):
          %sum = arith.addi %lhs, %rhs : i32
          scf.reduce.return %sum : i32
        }
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  acc.copyout accPtr(%copyin_red : memref<i32>) to varPtr(%arg0 : memref<i32>)
  acc.copyout accPtr(%copyin_data : memref<8388608xi32>) to varPtr(%arg1 : memref<8388608xi32>)
  return
}

// -----

// Array gang reduction without scf.parallel init/reduce results. The outer trip
// of 90000 is above the grid cap, so block_x is capped at 65535. The inner trip
// of 16 shrinks thread_x from the 128 default and stays 16 (already a power of
// two for shuffle reductions).
// CHECK-LABEL: @array_gang_reduction_grid_cap
// CHECK-NOT: %c2147483647
// CHECK: acc.par_width %c65535{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK-NOT: acc.par_width %c90000{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %c16{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK-NOT: acc.par_width %c128{{.*}} par_dim(#acc.par_dim<thread_x>)

func.func @array_gang_reduction_grid_cap(%arg0: memref<16xf32>, %arg1: memref<300x16xf32>) {
  %copyin_red = acc.copyin varPtr(%arg0 : memref<16xf32>) dataClause(acc_reduction) -> memref<16xf32>
  %copyin_data = acc.copyin varPtr(%arg1 : memref<300x16xf32>) -> memref<300x16xf32>
  acc.kernel_environment dataOperands(%copyin_red, %copyin_data : memref<16xf32>, memref<300x16xf32>) {
    acc.compute_region ins(%arg10 = %copyin_red, %arg11 = %copyin_data) : (memref<16xf32>, memref<300x16xf32>) {
      %trip = arith.constant 90000 : index
      %inner = arith.constant 16 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        scf.parallel (%k) = (%c0) to (%inner) step (%c1) {
          %v = memref.load %arg11[%i, %k] : memref<300x16xf32>
          memref.store %v, %arg10[%k] : memref<16xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  acc.copyout accPtr(%copyin_red : memref<16xf32>) to varPtr(%arg0 : memref<16xf32>) dataClause(acc_reduction)
  acc.copyout accPtr(%copyin_data : memref<300x16xf32>) to varPtr(%arg1 : memref<300x16xf32>)
  return
}

// -----

// CHECK-LABEL: @clamp_explicit_thread_x
// CHECK: acc.par_width %c1024{{.*}} par_dim(#acc.par_dim<thread_x>)

func.func @clamp_explicit_thread_x() {
  %c2000 = arith.constant 2000 : index
  %thread_x = acc.par_width %c2000 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg0 = %thread_x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %trip = arith.constant 4096 : index
      scf.parallel (%i) = (%c0) to (%trip) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "cuf.kernel", par_mapping = #acc.par_mapping<explicit>}>
  }
  return
}
