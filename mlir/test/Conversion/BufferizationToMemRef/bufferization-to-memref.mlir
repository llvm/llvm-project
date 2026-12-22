// RUN: mlir-opt -verify-diagnostics -convert-bufferization-to-memref -split-input-file %s | FileCheck %s

// Test: check that the dealloc lowering pattern is registered.

// CHECK-NOT: func @deallocHelper
// CHECK-LABEL: func @conversion_dealloc_simple
// CHECK-SAME: [[ARG0:%.+]]: memref<2xf32>
// CHECK-SAME: [[ARG1:%.+]]: i1
func.func @conversion_dealloc_simple(%arg0: memref<2xf32>, %arg1: i1) {
  bufferization.dealloc (%arg0 : memref<2xf32>) if (%arg1)
  return
}

//      CHECK: scf.if [[ARG1]] {
// CHECK-NEXT:   memref.dealloc [[ARG0]] : memref<2xf32>
// CHECK-NEXT: }
// CHECK-NEXT: return

// -----

// A dealloc of a buffer-like value that is not a memref is not lowered:
// `memref.alloc` builds no deallocation of it.

func.func @conversion_buffer_like_dealloc(%arg0: !test.test_memref<[4], f32>,
                                          %arg1: i1) {
  // expected-error@+2 {{the allocation operation builds no deallocation of a value of type '!test.test_memref<[4], f32>'}}
  // expected-error@+1 {{failed to legalize operation 'bufferization.dealloc' that was explicitly marked illegal}}
  bufferization.dealloc (%arg0 : !test.test_memref<[4], f32>) if (%arg1)
  return
}

// -----

// The id of a retained buffer that is not a memref is built by its type.

// CHECK-LABEL: func @conversion_buffer_like_retained
//  CHECK-SAME: %[[r:[^:]*]]: !test.test_memref<[4], f32>)
//       CHECK: builtin.unrealized_conversion_cast %[[r]] : !test.test_memref<[4], f32> to index
//   CHECK-NOT: bufferization.dealloc
func.func @conversion_buffer_like_retained(%m: memref<2xf32>, %c: i1,
                                           %r: !test.test_memref<[4], f32>)
    -> i1 {
  %0 = bufferization.dealloc (%m : memref<2xf32>) if (%c)
    retain (%r : !test.test_memref<[4], f32>)
  return %0 : i1
}
