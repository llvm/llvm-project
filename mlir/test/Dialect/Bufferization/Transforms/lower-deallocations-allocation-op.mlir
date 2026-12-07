// RUN: mlir-opt -bufferization-lower-deallocations=allocation-op=test.alloc_buffer \
// RUN:   -split-input-file %s | FileCheck %s

// CHECK-LABEL: func @one_memref
//  CHECK-SAME: (%[[M:.*]]: memref<2xf32>, %[[COND:.*]]: i1)
//       CHECK: scf.if %[[COND]] {
//  CHECK-NEXT:   test.dealloc_buffer %[[M]] : memref<2xf32>
//  CHECK-NEXT: }
func.func @one_memref(%m: memref<2xf32>, %c: i1) {
  bufferization.dealloc (%m : memref<2xf32>) if (%c)
  return
}

// -----

// The buffers are freed by `test.dealloc_buffer`; the lowering's own lists
// come from `memref.alloc` and are freed by `memref.dealloc`.

// CHECK-LABEL: func @two_memrefs
//  CHECK-SAME: (%[[M0:.*]]: memref<2xf32>, %[[M1:.*]]: memref<5xf32>
//       CHECK: call @dealloc_helper
//       CHECK: scf.if
//  CHECK-NEXT:   test.dealloc_buffer %[[M0]] : memref<2xf32>
//       CHECK: scf.if
//  CHECK-NEXT:   test.dealloc_buffer %[[M1]] : memref<5xf32>
//   CHECK-NOT: test.dealloc_buffer
// CHECK-COUNT-5: memref.dealloc
func.func @two_memrefs(%m0: memref<2xf32>, %m1: memref<5xf32>, %c0: i1, %c1: i1) {
  bufferization.dealloc (%m0, %m1 : memref<2xf32>, memref<5xf32>) if (%c0, %c1)
  return
}
