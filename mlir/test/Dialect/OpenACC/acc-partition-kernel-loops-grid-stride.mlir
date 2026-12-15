// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// A grid-stride loop whose grid was sized from its own trip count runs at most
// one iteration per lane. The loop carries acc.grid_covers_trip_count, and
// partitioning annotates the sequential loop to turn runtime unrolling off.
// Loops without the marker keep their unrolling.

// CHECK-DAG: #[[$UNROLL:.*]] = #llvm.loop_unroll<runtimeDisable = true>
// CHECK-DAG: #[[$ANNOT:.*]] = #llvm.loop_annotation<unroll = #[[$UNROLL]]>
// CHECK-DAG: #[[$KEPT:.*]] = #llvm.loop_annotation<vectorize =

// CHECK-LABEL: func.func @grid_sized_from_this_loop
// CHECK:         scf.parallel
// CHECK:           scf.parallel
// CHECK:             scf.parallel
// CHECK:               memref.store
// The marker is consumed, and the sequential loop opts out of runtime unrolling.
// CHECK:             } {acc.par_dims = #acc<par_dims[sequential]>, llvm.loop_annotation = #[[$ANNOT]]}
func.func @grid_sized_from_this_loop(%n: index, %x: memref<?xf32>, %y: memref<?xf32>) {
  %c128 = arith.constant 128 : index
  %grid = arith.ceildivui %n, %c128 : index
  %bx = acc.par_width %grid par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %bx, %arg1 = %tx) ins(%arg2 = %n, %arg3 = %x, %arg4 = %y) : (index, memref<?xf32>, memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%i) = (%c0) to (%arg2) step (%c1) {
      %v = memref.load %arg3[%i] : memref<?xf32>
      memref.store %v, %arg4[%i] : memref<?xf32>
      scf.reduce
    } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: func.func @grid_sized_elsewhere
// CHECK-NOT:     llvm.loop_annotation
// CHECK:       return
func.func @grid_sized_elsewhere(%n: index, %x: memref<?xf32>, %y: memref<?xf32>) {
  %c128 = arith.constant 128 : index
  %c1024 = arith.constant 1024 : index
  %bx = acc.par_width %c1024 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %bx, %arg1 = %tx) ins(%arg2 = %n, %arg3 = %x, %arg4 = %y) : (index, memref<?xf32>, memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%i) = (%c0) to (%arg2) step (%c1) {
      %v = memref.load %arg3[%i] : memref<?xf32>
      memref.store %v, %arg4[%i] : memref<?xf32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// An annotation already on the loop states an intent, so it is kept as found.

// CHECK-LABEL: func.func @keeps_existing_annotation
// CHECK:         llvm.loop_annotation = #[[$KEPT]]}
// CHECK-NOT:     runtimeDisable
func.func @keeps_existing_annotation(%n: index, %x: memref<?xf32>, %y: memref<?xf32>) {
  %c128 = arith.constant 128 : index
  %grid = arith.ceildivui %n, %c128 : index
  %bx = acc.par_width %grid par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %bx, %arg1 = %tx) ins(%arg2 = %n, %arg3 = %x, %arg4 = %y) : (index, memref<?xf32>, memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%i) = (%c0) to (%arg2) step (%c1) {
      %v = memref.load %arg3[%i] : memref<?xf32>
      memref.store %v, %arg4[%i] : memref<?xf32>
      scf.reduce
    } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>, llvm.loop_annotation = #llvm.loop_annotation<vectorize = <disable = true>>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
