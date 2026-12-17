// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// Iteration assignment for gang(static:N), i.e. loops with acc.chunk_size.
// The sequential loop gets an extra "chunk loop" of width N around it, so
// each gang walks N consecutive iterations of a chunk and then jumps to the
// chunk that follows the last chunk of the other gangs.

// 12 iterations, 4 gangs, no vector lanes, chunk size 2:
//   gang 0: 0 1 8 9    gang 1: 2 3 10 11    gang 2: 4 5    gang 3: 6 7
//
// CHECK-LABEL: func.func @gang_static_2
// CHECK:       acc.compute_region launch(%[[GANGS:.*]] = %{{.*}}) ins(%[[LB:.*]] = %{{.*}}, %[[STEP:.*]] = %{{.*}}, %[[UB:.*]] = %{{.*}}, %[[ARR:.*]] = %{{.*}})
// CHECK-DAG:   %[[C2:.*]] = arith.constant 2 : index
// CHECK:       scf.parallel (%[[GANG:.*]]) = (%{{.*}}) to (%[[GANGS]]) step (%{{.*}}) {
// Chunk loop: iterates over the position inside a chunk, width == chunk size.
// CHECK:         scf.parallel (%[[POS:.*]]) = (%{{.*}}) to (%[[C2]]) step (%{{.*}}) {
// start = lb + pos * step + gang * (step * 2); new step = step * 2 * gangs
// CHECK:           %[[CW:.*]] = arith.muli %[[STEP]], %[[C2]]
// CHECK:           %[[POSOFF:.*]] = arith.muli %[[POS]], %[[STEP]]
// CHECK:           %[[S0:.*]] = arith.addi %[[LB]], %[[POSOFF]]
// CHECK:           %[[NEWSTEP:.*]] = arith.muli %[[CW]], %[[GANGS]]
// CHECK:           %[[GANGOFF:.*]] = arith.muli %[[GANG]], %[[CW]]
// CHECK:           %[[START:.*]] = arith.addi %[[S0]], %[[GANGOFF]]
// CHECK:           scf.parallel (%[[IV:.*]]) = (%[[START]]) to (%[[UB]]) step (%[[NEWSTEP]]) {
// CHECK:             memref.store %{{.*}}, %[[ARR]][%[[IV]]]
// CHECK:           } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:      scf.reduce
// CHECK-NEXT:    } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:    scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gang_static_2(%arr : memref<12xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr) : (index, index, index, memref<12xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<12xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// With vector lanes the chunk strip is applied first (innermost), so a lane
// takes N consecutive iterations of its gang's chunk. 2 gangs x 4 lanes,
// chunk size 2, 32 iterations:
//   gang 0 lane 0: 0 1 16 17     gang 0 lane 1: 2 3 18 19
//   gang 1 lane 2: 12 13 28 29   gang 1 lane 3: 14 15 30 31
//
// CHECK-LABEL: func.func @gang_static_2_vector
// CHECK:       acc.compute_region launch(%[[GANGS:.*]] = %{{.*}}, %[[LANES:.*]] = %{{.*}}) ins(%[[LB:.*]] = %{{.*}}, %[[STEP:.*]] = %{{.*}}, %[[UB:.*]] = %{{.*}}, %[[ARR:.*]] = %{{.*}})
// CHECK-DAG:   %[[C2:.*]] = arith.constant 2 : index
// CHECK:       scf.parallel (%[[GANG:.*]]) = (%{{.*}}) to (%[[GANGS]]) step (%{{.*}}) {
// CHECK:         scf.parallel (%[[LANE:.*]]) = (%{{.*}}) to (%[[LANES]]) step (%{{.*}}) {
// CHECK:           scf.parallel (%[[POS:.*]]) = (%{{.*}}) to (%[[C2]]) step (%{{.*}}) {
// start = lb + pos * step + lane * (step * 2) + gang * (step * 2 * lanes);
// new step = step * 2 * lanes * gangs
// CHECK:             %[[CW:.*]] = arith.muli %[[STEP]], %[[C2]]
// CHECK:             %[[POSOFF:.*]] = arith.muli %[[POS]], %[[STEP]]
// CHECK:             %[[S0:.*]] = arith.addi %[[LB]], %[[POSOFF]]
// CHECK:             %[[LW:.*]] = arith.muli %[[CW]], %[[LANES]]
// CHECK:             %[[LANEOFF:.*]] = arith.muli %[[LANE]], %[[CW]]
// CHECK:             %[[S1:.*]] = arith.addi %[[S0]], %[[LANEOFF]]
// CHECK:             %[[NEWSTEP:.*]] = arith.muli %[[LW]], %[[GANGS]]
// CHECK:             %[[GANGOFF:.*]] = arith.muli %[[GANG]], %[[LW]]
// CHECK:             %[[START:.*]] = arith.addi %[[S1]], %[[GANGOFF]]
// CHECK:             scf.parallel (%[[IV:.*]]) = (%[[START]]) to (%[[UB]]) step (%[[NEWSTEP]]) {
// CHECK:               memref.store %{{.*}}, %[[ARR]][%[[IV]]]
// CHECK:             } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:           } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:         } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gang_static_2_vector(%arr : memref<32xi32>) {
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
    } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// Chunk size 1 is the plain cyclic schedule: no chunk loop.
//
// CHECK-LABEL: func.func @gang_static_1
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       } {acc.chunk_size = #acc.chunk_size<1>, acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:  scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gang_static_1(%arr : memref<12xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr) : (index, index, index, memref<12xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<12xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<1>, acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// A non-positive chunk, including static:*, keeps the cyclic schedule.
// The recorded size is left as written.
//
// CHECK-LABEL: func.func @gang_static_star
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       } {acc.chunk_size = #acc.chunk_size<-1>, acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:  scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gang_static_star(%arr : memref<12xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr) : (index, index, index, memref<12xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<12xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<-1>, acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// No acc.chunk_size (plain gang): unchanged, no chunk loop.
//
// CHECK-LABEL: func.func @gang_no_chunk
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK-NOT:   acc.chunk_size
// CHECK:       } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:  scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gang_no_chunk(%arr : memref<12xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr) : (index, index, index, memref<12xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<12xi32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// Chunking is not yet combined with reductions: fall back to the cyclic
// schedule (no chunk loop).
//
// CHECK-LABEL: func.func @gang_static_2_reduction
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       %{{.*}} = scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       } {{.*}}acc.par_dims = #acc<par_dims[sequential]>}
func.func @gang_static_2_reduction(%arr : memref<12xf32>, %r : memref<f32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr, %res = %r) : (index, index, index, memref<12xf32>, memref<f32>) {
    %cst = arith.constant 0.000000e+00 : f32
    %sum = scf.parallel (%i) = (%lb) to (%ub) step (%st) init (%cst) -> f32 {
      %v = memref.load %a[%i] : memref<12xf32>
      scf.reduce(%v : f32) {
      ^bb0(%x: f32, %y: f32):
        %s = arith.addf %x, %y : f32
        scf.reduce.return %s : f32
      }
    } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[block_x]>}
    acc.reduction_accumulate %sum to %res <add> par_dims(#acc<par_dims[block_x]>) : f32 -> memref<f32>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// A reduction on a sibling loop in the same region does not disable chunking
// for a loop that has no reduction.
//
// CHECK-LABEL: func.func @chunked_loop_next_to_reduction
// CHECK:       acc.compute_region
// CHECK-DAG:   %[[C2:.*]] = arith.constant 2 : index
// CHECK:       scf.parallel (%[[GANG:.*]]) = {{.*}} {
// CHECK:         scf.parallel (%[[POS:.*]]) = (%{{.*}}) to (%[[C2]]) step (%{{.*}}) {
// CHECK:           scf.parallel
// CHECK:           } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:         } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x]>}
// The loop with the reduction keeps the cyclic schedule: no chunk loop.
// CHECK:       %{{.*}} = scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       } {{.*}}acc.par_dims = #acc<par_dims[sequential]>}
func.func @chunked_loop_next_to_reduction(%arr : memref<12xi32>, %farr : memref<12xf32>, %r : memref<f32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr, %fa = %farr, %res = %r) : (index, index, index, memref<12xi32>, memref<12xf32>, memref<f32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<12xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[block_x]>}
    %cst = arith.constant 0.000000e+00 : f32
    %sum = scf.parallel (%j) = (%lb) to (%ub) step (%st) init (%cst) -> f32 {
      %x = memref.load %fa[%j] : memref<12xf32>
      scf.reduce(%x : f32) {
      ^bb0(%p: f32, %q: f32):
        %s = arith.addf %p, %q : f32
        scf.reduce.return %s : f32
      }
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.reduction_accumulate %sum to %res <add> par_dims(#acc<par_dims[block_x]>) : f32 -> memref<f32>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// Chunking applies only to a gang loop mapped to block_x: a loop on block_y
// keeps the cyclic schedule.
//
// CHECK-LABEL: func.func @gang_static_2_block_y
// CHECK:       scf.parallel
// CHECK:       scf.parallel
// CHECK-NOT:   scf.parallel
// CHECK:       } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:  scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_y]>}
func.func @gang_static_2_block_y(%arr : memref<12xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_y>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr) : (index, index, index, memref<12xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<12xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[block_y]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// Chunking gives each lane several iterations, so the sequential loop is not
// annotated to disable runtime unrolling. The grid-sizing marker is consumed.
//
// CHECK-LABEL: func.func @gang_static_2_grid_covers_trip_count
// CHECK:       scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:         scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:           scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:             memref.store
// CHECK:           } {acc.chunk_size = #acc.chunk_size<2>, acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NOT:       llvm.loop_annotation
// CHECK-NOT:       acc.grid_covers_trip_count
// CHECK:       return
func.func @gang_static_2_grid_covers_trip_count(%arr : memref<12xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c12 = arith.constant 12 : index
  %gangs = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%g = %gangs) ins(%lb = %c0, %st = %c1, %ub = %c12, %a = %arr) : (index, index, index, memref<12xi32>) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      %v = arith.index_cast %i : index to i32
      memref.store %v, %a[%i] : memref<12xi32>
      scf.reduce
    } {acc.chunk_size = #acc.chunk_size<2>, acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
