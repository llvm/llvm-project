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

// -----

// The id of a deallocated buffer that is not a memref, retained against one
// memref, is built by its type.

// CHECK-LABEL: func @one_buffer_like_retained_memref
//  CHECK-SAME: (%[[O:.*]]: !test.test_memref<[4], f32>, %[[C:.*]]: i1, %[[R:.*]]: memref<2xf32>)
//       CHECK: %[[OID:.*]] = builtin.unrealized_conversion_cast %[[O]] : !test.test_memref<[4], f32> to index
//       CHECK: %[[RID:.*]] = memref.extract_aligned_pointer_as_index %[[R]]
//       CHECK: arith.cmpi ne, %[[OID]], %[[RID]]
//       CHECK: test.dealloc_buffer %[[O]] : !test.test_memref<[4], f32>
func.func @one_buffer_like_retained_memref(%o: !test.test_memref<[4], f32>,
                                           %c: i1, %r: memref<2xf32>) -> i1 {
  %0 = bufferization.dealloc (%o : !test.test_memref<[4], f32>) if (%c)
    retain (%r : memref<2xf32>)
  return %0 : i1
}

// -----

// The id of a deallocated buffer that is not a memref, in the general case, is
// built by its type and stored into the deallocated ids.

// CHECK-LABEL: func @two_buffers_one_buffer_like
//  CHECK-SAME: (%[[M:.*]]: memref<2xf32>, %[[O:.*]]: !test.test_memref<[4], f32>, %[[C:.*]]: i1)
//       CHECK: %[[IDS:.*]] = memref.alloc() : memref<2xindex>
//       CHECK: %[[OID:.*]] = builtin.unrealized_conversion_cast %[[O]] : !test.test_memref<[4], f32> to index
//       CHECK: memref.store %[[OID]], %[[IDS]][%c1]
//       CHECK: %[[IDS_CAST:.*]] = memref.cast %[[IDS]]
//       CHECK: call @dealloc_helper(%[[IDS_CAST]],
//       CHECK: test.dealloc_buffer %[[O]] : !test.test_memref<[4], f32>
func.func @two_buffers_one_buffer_like(%m: memref<2xf32>,
                                       %o: !test.test_memref<[4], f32>,
                                       %c: i1) {
  bufferization.dealloc (%m, %o : memref<2xf32>, !test.test_memref<[4], f32>)
    if (%c, %c)
  return
}
