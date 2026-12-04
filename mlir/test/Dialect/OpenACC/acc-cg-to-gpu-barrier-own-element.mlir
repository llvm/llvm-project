// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-mark-barrier-free-loops,acc-cg-to-gpu{device-type=nvidia}),gpu.module(gpu.func(acc-cg-to-gpu{device-type=nvidia})))" --split-input-file | FileCheck %s

// The barrier after a loop partitioned across the lanes of a row orders the
// accesses of different lanes that run before it and after it. It is not
// emitted when all of them are to elements that the accessing lane owns: the
// same memref, indexed by the lane's induction variable plus or minus values
// that all threads of the block share.

// Each lane updates its own element in every iteration of the sequential loop:
// no thread reads or overwrites what another thread stored.
// CHECK-LABEL: func.func @own_element
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK-NOT:     {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @own_element(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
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
// CHECK-LABEL: func.func @neighbour_element
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @neighbour_element(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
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

// -----

// The lane index has the same block-invariant offset on both sides, computed
// twice; the other index does not matter.
// CHECK-LABEL: func.func @own_element_offset
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK-NOT:     {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @own_element_offset(%a: memref<256x256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256x256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %l0 = arith.addi %i, %mk : index
          %l1 = arith.subi %l0, %c2 : index
          %s0 = arith.addi %i, %mk : index
          %s1 = arith.subi %s0, %c2 : index
          %p = arith.addi %it, %c1 : index
          %v = memref.load %ma[%l1, %it] : memref<256x256xf32>
          %s = arith.addf %v, %one : f32
          memref.store %s, %ma[%s1, %p] : memref<256x256xf32>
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

// The element moves with the sequential loop, so the next iteration accesses
// the element another lane had in this one.
// CHECK-LABEL: func.func @offset_by_sequential_iv
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @offset_by_sequential_iv(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %n = arith.addi %i, %it : index
          %v = memref.load %ma[%n] : memref<256xf32>
          %s = arith.addf %v, %one : f32
          memref.store %s, %ma[%n] : memref<256xf32>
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

// The loop stores a second element per lane, the own element of the next one.
// CHECK-LABEL: func.func @two_elements
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @two_elements(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %n = arith.addi %i, %c1 : index
          memref.store %one, %ma[%n] : memref<256xf32>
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

// The view is recomputed in each iteration of the sequential loop: the same
// index names the element another lane had in the previous one.
// CHECK-LABEL: func.func @moving_view
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @moving_view(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        %view = memref.subview %ma[%it] [%c4] [1] : memref<256xf32> to memref<?xf32, strided<[1], offset: ?>>
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %v = memref.load %view[%i] : memref<?xf32, strided<[1], offset: ?>>
          %s = arith.addf %v, %one : f32
          memref.store %s, %view[%i] : memref<?xf32, strided<[1], offset: ?>>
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

// Two views of the same storage are not compared.
// CHECK-LABEL: func.func @other_view
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @other_view(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    %cast = memref.cast %ma : memref<256xf32> to memref<?xf32>
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %v = memref.load %ma[%i] : memref<256xf32>
          %s = arith.addf %v, %one : f32
          memref.store %s, %cast[%i] : memref<?xf32>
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

// Every thread reads an element before the sequential loop. The barrier keeps
// the lane that owns the element from storing to it in a later iteration
// before the other threads have read it.
// CHECK-LABEL: func.func @earlier_read
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @earlier_read(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      %r = memref.load %ma[%c2] : memref<256xf32>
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

// An earlier loop stores other elements than the ones its lanes own; the
// barrier orders those stores before the loads of the later iterations.
// CHECK-LABEL: func.func @earlier_loop
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @earlier_loop(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%i0) = (%c0) to (%ktx) step (%c1) {
        %n0 = arith.addi %i0, %c1 : index
        memref.store %one, %ma[%n0] : memref<256xf32>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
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

// All lanes of a row run the same iteration of a worker loop.
// CHECK-LABEL: func.func @worker_loop
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @worker_loop(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_y>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %v = memref.load %ma[%i] : memref<256xf32>
          %s = arith.addf %v, %one : f32
          memref.store %s, %ma[%i] : memref<256xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_y]>}
      }
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.kernels"}>
  return
}

// -----

// Gang and vector loops: a grid-stride loop starts at the lane and steps by a
// multiple of the number of lanes, so its induction variable names the lane,
// in the loop that initializes the elements and in the one that updates them.
// CHECK-LABEL: func.func @grid_stride
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK-NOT:     {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @grid_stride(%a: memref<256x256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256x256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%i0) = (%c0) to (%ktx) step (%c1) {
        %t0 = arith.muli %i0, %c1 : index
        %b0 = arith.muli %g, %ktx : index
        %lb0 = arith.addi %t0, %b0 : index
        %st0 = arith.muli %ktx, %kbx : index
        scf.parallel (%j0) = (%lb0) to (%c4) step (%st0) {
          %f0 = arith.addi %j0, %c2 : index
          memref.store %one, %ma[%c1, %f0] : memref<256x256xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[sequential]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %t = arith.muli %i, %c1 : index
          %b = arith.muli %g, %ktx : index
          %lb = arith.addi %t, %b : index
          %st = arith.muli %ktx, %kbx : index
          scf.parallel (%j) = (%lb) to (%c4) step (%st) {
            %e = arith.addi %j, %c2 : index
            %f = arith.addi %j, %c2 : index
            %v = memref.load %ma[%c1, %e] : memref<256x256xf32>
            %s = arith.addf %v, %one : f32
            memref.store %s, %ma[%c1, %f] : memref<256x256xf32>
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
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

// The first loop stores the elements with another offset.
// CHECK-LABEL: func.func @grid_stride_other_offset
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @grid_stride_other_offset(%a: memref<256x256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256x256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%i0) = (%c0) to (%ktx) step (%c1) {
        %t0 = arith.muli %i0, %c1 : index
        %b0 = arith.muli %g, %ktx : index
        %lb0 = arith.addi %t0, %b0 : index
        %st0 = arith.muli %ktx, %kbx : index
        scf.parallel (%j0) = (%lb0) to (%c4) step (%st0) {
          %f0 = arith.addi %j0, %c4 : index
          memref.store %one, %ma[%c1, %f0] : memref<256x256xf32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[sequential]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %t = arith.muli %i, %c1 : index
          %b = arith.muli %g, %ktx : index
          %lb = arith.addi %t, %b : index
          %st = arith.muli %ktx, %kbx : index
          scf.parallel (%j) = (%lb) to (%c4) step (%st) {
            %e = arith.addi %j, %c2 : index
            %f = arith.addi %j, %c2 : index
            %v = memref.load %ma[%c1, %e] : memref<256x256xf32>
            %s = arith.addf %v, %one : f32
            memref.store %s, %ma[%c1, %f] : memref<256x256xf32>
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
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

// The step is not a multiple of the number of lanes.
// CHECK-LABEL: func.func @grid_stride_other_step
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @grid_stride_other_step(%a: memref<256x256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256x256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %t = arith.muli %i, %c1 : index
          %b = arith.muli %g, %ktx : index
          %lb = arith.addi %t, %b : index
          %st = arith.muli %c2, %kbx : index
          scf.parallel (%j) = (%lb) to (%c4) step (%st) {
            %e = arith.addi %j, %c2 : index
            %f = arith.addi %j, %c2 : index
            %v = memref.load %ma[%c1, %e] : memref<256x256xf32>
            %s = arith.addf %v, %one : f32
            memref.store %s, %ma[%c1, %f] : memref<256x256xf32>
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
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

// A loop that is not inside a sequential loop stores the own elements of its
// lanes; a later loop reads them from other lanes.
// CHECK-LABEL: func.func @later_loop_other_lane
// CHECK:         memref.store
// CHECK:         {{(nvvm|gpu)\.barrier}}
// CHECK:         scf.for
func.func @later_loop_other_lane(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    %flag = arith.cmpi ule, %c4, %ktx : index
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%i0) = (%c0) to (%ktx) step (%c1) {
        scf.if %flag {
          memref.store %one, %ma[%i0] : memref<256xf32>
        }
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %r = arith.addi %i, %c1 : index
          %v = memref.load %ma[%r] : memref<256xf32>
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

// The later loop reads the element its lane stored.
// CHECK-LABEL: func.func @later_loop_same_lane
// CHECK:         memref.store
// CHECK-NOT:     {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @later_loop_same_lane(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    %flag = arith.cmpi ule, %c4, %ktx : index
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%i0) = (%c0) to (%ktx) step (%c1) {
        scf.if %flag {
          memref.store %one, %ma[%i0] : memref<256xf32>
        }
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %v = memref.load %ma[%i] : memref<256xf32>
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

// An operation after the loop writes memory that is not identified.
// CHECK-LABEL: func.func @later_unknown_write
// CHECK:         memref.store
// CHECK:         {{(nvvm|gpu)\.barrier}}
// CHECK:         test.side_effect_op
func.func @later_unknown_write(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%i0) = (%c0) to (%ktx) step (%c1) {
        memref.store %one, %ma[%i0] : memref<256xf32>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      %e = "test.side_effect_op"() {effects = [{effect="write"}]} : () -> i32
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %v = memref.load %ma[%i] : memref<256xf32>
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

// An effect on a resource that is not addressable memory is not an access.
// CHECK-LABEL: func.func @later_non_memory_effect
// CHECK:         memref.store
// CHECK-NOT:     {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @later_non_memory_effect(%a: memref<256xf32>) {
  %c1_pw = arith.constant 1 : index
  %c128_pw = arith.constant 128 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mk = %c1_pw) : (memref<256xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    scf.parallel (%g) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%i0) = (%c0) to (%ktx) step (%c1) {
        memref.store %one, %ma[%i0] : memref<256xf32>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      %e = "test.side_effect_op"() {effects = [{effect="write", test_nonaddressable_resource}]} : () -> i32
      scf.for %it = %c0 to %c4 step %c1 {
        scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
          %v = memref.load %ma[%i] : memref<256xf32>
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

// The caller of a routine may access the elements of other lanes after the
// call, which the barrier orders too.
// CHECK-LABEL: gpu.func @vector_routine
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK:           {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.return
module attributes {gpu.container_module} {
  acc.routine @routine_vec func(@vector_routine) vector
  gpu.module @device_mod {
    gpu.func @vector_routine(%a: memref<256xf32>) attributes {acc.specialized_routine =
        #acc.specialized_routine<@routine_vec, <vector>, "vector_routine">} {
      %c128_pw = arith.constant 128 : index
      %tx = acc.par_width %c128_pw par_dim(#acc.par_dim<thread_x>)
      acc.compute_region launch(%ktx = %tx) ins(%ma = %a) : (memref<256xf32>) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %one = arith.constant 1.0 : f32
        scf.for %it = %c0 to %c4 step %c1 {
          scf.parallel (%i) = (%c0) to (%ktx) step (%c1) {
            %v = memref.load %ma[%i] : memref<256xf32>
            %s = arith.addf %v, %one : f32
            memref.store %s, %ma[%i] : memref<256xf32>
            scf.reduce
          } {acc.par_dims = #acc<par_dims[thread_x]>}
        }
        acc.yield
      } <{origin = "acc.routine"}>
      gpu.return
    }
  }
}

// -----

// The decision is carried by the loop: a loop that is already marked gets no
// barrier, whatever its accesses are.
// CHECK-LABEL: func.func @marked_loop
// CHECK:         scf.for
// CHECK:           memref.store
// CHECK-NOT:     {{(nvvm|gpu)\.barrier}}
// CHECK:         gpu.terminator
func.func @marked_loop(%a: memref<256xf32>) {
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
        } {acc.no_barrier_after, acc.par_dims = #acc<par_dims[thread_x]>}
      }
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.kernels"}>
  return
}
