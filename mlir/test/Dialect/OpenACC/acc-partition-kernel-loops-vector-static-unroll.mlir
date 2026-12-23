// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// Iteration assignment for vector(static:N) and vector(unroll:N), i.e. loops
// with acc.vector_chunk_size or acc.vector_unroll.

// CHECK-DAG: #[[$UNROLL2:.*]] = #llvm.loop_unroll<count = 2 : i32>
// CHECK-DAG: #[[$ANNOT2:.*]] = #llvm.loop_annotation<unroll = #[[$UNROLL2]]>
// CHECK-DAG: #[[$NORT:.*]] = #llvm.loop_unroll<runtimeDisable = true>
// CHECK-DAG: #[[$ANNOTNORT:.*]] = #llvm.loop_annotation<unroll = #[[$NORT]]>

// vector(static:2) gets the chunk loop of gang(static:2). 16 iterations and
// 4 lanes:
//   lane 0: 0 1 8 9    lane 1: 2 3 10 11    lane 2: 4 5 12 13    lane 3: 6 7 14 15
//
// CHECK-LABEL: func.func @vector_static_2
// CHECK:       acc.compute_region launch(%[[LANES:.*]] = %{{.*}}) ins(%[[LB:.*]] = %{{.*}}, %[[STEP:.*]] = %{{.*}}, %[[UB:.*]] = %{{.*}}, %[[ARR:.*]] = %{{.*}})
// CHECK-DAG:   %[[C2:.*]] = arith.constant 2 : index
// CHECK:       scf.parallel (%[[LANE:.*]]) = (%{{.*}}) to (%[[LANES]]) step (%{{.*}}) {
// CHECK:         scf.parallel (%[[POS:.*]]) = (%{{.*}}) to (%[[C2]]) step (%{{.*}}) {
// start = lb + pos * step + lane * (step * 2); new step = step * 2 * lanes
// CHECK:           %[[CW:.*]] = arith.muli %[[STEP]], %[[C2]]
// CHECK:           %[[POSOFF:.*]] = arith.muli %[[POS]], %[[STEP]]
// CHECK:           %[[S0:.*]] = arith.addi %[[LB]], %[[POSOFF]]
// CHECK:           %[[NEWSTEP:.*]] = arith.muli %[[CW]], %[[LANES]]
// CHECK:           %[[LANEOFF:.*]] = arith.muli %[[LANE]], %[[CW]]
// CHECK:           %[[START:.*]] = arith.addi %[[S0]], %[[LANEOFF]]
// CHECK:           scf.parallel (%[[IV:.*]]) = (%[[START]]) to (%[[UB]]) step (%[[NEWSTEP]]) {
// CHECK:             memref.store %{{.*}}, %[[ARR]][%[[IV]]]
// CHECK:           } {acc.par_dims = #acc<par_dims[sequential]>, acc.vector_chunk_size = #acc.vector_chunk_size<2>}
// CHECK-NEXT:      scf.reduce
// CHECK-NEXT:    } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:    scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[thread_x]>}
func.func @vector_static_2(%arr : memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %lanes = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%t = %lanes) ins(%lb = %c0, %st = %c1, %ub = %c16, %a = %arr) : (index, index, index, memref<16xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<16xi32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>, acc.vector_chunk_size = #acc.vector_chunk_size<2>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// A chunk is what one lane executes, so with gang(static:8) vector(static:2)
// the vector size is the width of the chunk loop.
//
// CHECK-LABEL: func.func @gang_static_8_vector_static_2
// CHECK:       acc.compute_region
// CHECK:       %[[C2:.*]] = arith.constant 2 : index
// CHECK:       scf.parallel
// CHECK:         scf.parallel
// CHECK:           scf.parallel (%{{.*}}) = (%{{.*}}) to (%[[C2]]) step (%{{.*}}) {
// CHECK:             scf.parallel
// CHECK:             } {acc.chunk_size = #acc.chunk_size<8>, acc.par_dims = #acc<par_dims[sequential]>, acc.vector_chunk_size = #acc.vector_chunk_size<2>}
// CHECK:           } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:         } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gang_static_8_vector_static_2(%arr : memref<32xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c32 = arith.constant 32 : index
  %gangs = acc.par_width %c2 par_dim(#acc.par_dim<block_x>)
  %lanes = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%g = %gangs, %t = %lanes) ins(%lb = %c0, %st = %c1, %ub = %c32, %a = %arr) : (index, index, index, memref<32xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<32xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<8>, acc.par_dims = #acc<par_dims[block_x, thread_x]>, acc.vector_chunk_size = #acc.vector_chunk_size<2>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// vector(static:*) leaves the size to the implementation: the gang chunk size
// applies.
//
// CHECK-LABEL: func.func @gang_static_8_vector_static_star
// CHECK-DAG:   %[[C8:.*]] = arith.constant 8 : index
// CHECK:       scf.parallel
// CHECK:         scf.parallel
// CHECK:           scf.parallel (%{{.*}}) = (%{{.*}}) to (%[[C8]]) step (%{{.*}}) {
// CHECK:       return
func.func @gang_static_8_vector_static_star(%arr : memref<32xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c32 = arith.constant 32 : index
  %gangs = acc.par_width %c2 par_dim(#acc.par_dim<block_x>)
  %lanes = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%g = %gangs, %t = %lanes) ins(%lb = %c0, %st = %c1, %ub = %c32, %a = %arr) : (index, index, index, memref<32xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<32xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<8>, acc.par_dims = #acc<par_dims[block_x, thread_x]>, acc.vector_chunk_size = #acc.vector_chunk_size<-1>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// A vector chunk size on a loop without vector lanes is ignored.
//
// CHECK-LABEL: func.func @vector_static_2_block_x
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @vector_static_2_block_x(%arr : memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c16, %a = %arr) : (index, index, index, memref<16xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<16xi32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>, acc.vector_chunk_size = #acc.vector_chunk_size<2>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// vector(unroll:2) keeps the cyclic schedule, and the loop of a lane is
// annotated to be unrolled by 2.
//
// CHECK-LABEL: func.func @vector_unroll_2
// CHECK:       scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK-NOT:     scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {{{$}}
// CHECK:         scf.parallel
// CHECK:           memref.store
// CHECK:         } {acc.par_dims = #acc<par_dims[sequential]>, acc.vector_unroll = #acc.vector_unroll<2>, llvm.loop_annotation = #[[$ANNOT2]]}
// CHECK-NEXT:    scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[thread_x]>}
func.func @vector_unroll_2(%arr : memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %lanes = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%t = %lanes) ins(%lb = %c0, %st = %c1, %ub = %c16, %a = %arr) : (index, index, index, memref<16xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<16xi32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>, acc.vector_unroll = #acc.vector_unroll<2>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// The unroll factor wins over the hint that turns runtime unrolling off.
//
// CHECK-LABEL: func.func @vector_unroll_2_grid_covers_trip_count
// CHECK:       } {acc.par_dims = #acc<par_dims[sequential]>, acc.vector_unroll = #acc.vector_unroll<2>, llvm.loop_annotation = #[[$ANNOT2]]}
func.func @vector_unroll_2_grid_covers_trip_count(%arr : memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %lanes = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%t = %lanes) ins(%lb = %c0, %st = %c1, %ub = %c16, %a = %arr) : (index, index, index, memref<16xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<16xi32>
      scf.reduce
    } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[thread_x]>, acc.vector_unroll = #acc.vector_unroll<2>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// vector(unroll:*) leaves the factor to the implementation: no unroll count,
// and the grid hint still applies.
//
// CHECK-LABEL: func.func @vector_unroll_star
// CHECK:       } {acc.par_dims = #acc<par_dims[sequential]>, acc.vector_unroll = #acc.vector_unroll<-1>, llvm.loop_annotation = #[[$ANNOTNORT]]}
func.func @vector_unroll_star(%arr : memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %lanes = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%t = %lanes) ins(%lb = %c0, %st = %c1, %ub = %c16, %a = %arr) : (index, index, index, memref<16xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<16xi32>
      scf.reduce
    } {acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[thread_x]>, acc.vector_unroll = #acc.vector_unroll<-1>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
