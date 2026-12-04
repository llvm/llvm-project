// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-mark-barrier-free-loops))" --split-input-file | FileCheck %s --check-prefix=MARK
// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-cg-to-gpu{device-type=nvidia}))" --split-input-file | FileCheck %s --check-prefix=LOWER

// The pass marks the loops whose lanes need no barrier after them and leaves
// the rest of the region as it is. Without the pass the lowering keeps the
// barrier.

// Each lane updates its own element.
// MARK-LABEL: func.func @own_element
// MARK:         acc.compute_region
// MARK:         {acc.no_barrier_after, acc.par_dims = #acc<par_dims[thread_x]>}
// LOWER-LABEL: func.func @own_element
// LOWER:         memref.store
// LOWER:         {{(nvvm|gpu)\.barrier}}
// LOWER:         gpu.terminator
func.func @own_element(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %v = memref.load %ma[%i] : memref<256xf32>
          %s = arith.addf %v, %one : f32
          memref.store %s, %ma[%i] : memref<256xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
      }
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.kernels"}>
  return
}

// -----

// The load names the element of the next lane.
// MARK-LABEL: func.func @neighbour_element
// MARK-NOT:     acc.no_barrier_after
// MARK:         return
func.func @neighbour_element(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %n = arith.addi %i, %c1 : index
          %v = memref.load %ma[%n] : memref<256xf32>
          %s = arith.addf %v, %one : f32
          memref.store %s, %ma[%i] : memref<256xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
      }
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.kernels"}>
  return
}
