// RUN: mlir-opt -verify-diagnostics -ownership-based-buffer-deallocation \
// RUN:   -canonicalize -split-input-file %s | FileCheck %s

// `memref.alloc` builds a clone as `memref.alloc` and `memref.copy`
// operations.

// CHECK-LABEL: func @clone_static(
//  CHECK-SAME:     %[[ARG:.*]]: memref<2xf32>)
//       CHECK:   %[[ALLOC:.*]] = memref.alloc() : memref<2xf32>
//  CHECK-NEXT:   memref.copy %[[ARG]], %[[ALLOC]]
//       CHECK:   return %[[ALLOC]]
func.func @clone_static(%arg0: memref<2xf32>) -> memref<2xf32> {
  return %arg0 : memref<2xf32>
}

// -----

// CHECK-LABEL: func @clone_dynamic(
//  CHECK-SAME:     %[[ARG:.*]]: memref<?xf32>)
//       CHECK:   %[[C0:.*]] = arith.constant 0 : index
//       CHECK:   %[[DIM:.*]] = memref.dim %[[ARG]], %[[C0]]
//  CHECK-NEXT:   %[[ALLOC:.*]] = memref.alloc(%[[DIM]]) : memref<?xf32>
//  CHECK-NEXT:   memref.copy %[[ARG]], %[[ALLOC]]
//       CHECK:   return %[[ALLOC]]
func.func @clone_dynamic(%arg0: memref<?xf32>) -> memref<?xf32> {
  return %arg0 : memref<?xf32>
}

// -----

// CHECK-LABEL: func @clone_unranked(
//  CHECK-SAME:     %[[ARG:.*]]: memref<*xf32>)
//   CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
//       CHECK:   %[[RANK:.*]] = memref.rank %[[ARG]]
//  CHECK-NEXT:   %[[ALLOCA:.*]] = memref.alloca(%[[RANK]])
//  CHECK-NEXT:   %[[FOR:.*]] = scf.for %{{.*}} = %[[C0]] to %[[RANK]] step %[[C1]] iter_args(%{{.*}} = %[[C1]])
//  CHECK-NEXT:     %[[DIM:.*]] = memref.dim %[[ARG]]
//  CHECK-NEXT:     memref.store %[[DIM]], %[[ALLOCA]][
//  CHECK-NEXT:     %[[MUL:.*]] = arith.muli %{{.*}}, %[[DIM]]
//  CHECK-NEXT:     scf.yield %[[MUL]]
//       CHECK:   %[[ALLOC:.*]] = memref.alloc(%[[FOR]])
//  CHECK-NEXT:   %[[RESHAPE:.*]] = memref.reshape %[[ALLOC]](%[[ALLOCA]])
//  CHECK-NEXT:   memref.copy %[[ARG]], %[[RESHAPE]]
//       CHECK:   return %[[RESHAPE]]
func.func @clone_unranked(%arg0: memref<*xf32>) -> memref<*xf32> {
  return %arg0 : memref<*xf32>
}

// -----

// CHECK-LABEL: func @clone_with_layout_map(
//  CHECK-SAME:     %[[ARG:.*]]: memref<?xf32, strided<[?], offset: ?>>
//       CHECK:   %[[C0:.*]] = arith.constant 0 : index
//       CHECK:   %[[DIM:.*]] = memref.dim %[[ARG]], %[[C0]]
//       CHECK:   %[[ALLOC:.*]] = memref.alloc(%[[DIM]]) : memref<?xf32>
//       CHECK:   %[[CASTED:.*]] = memref.cast %[[ALLOC]] : memref<?xf32> to memref<?xf32, strided<[?], offset: ?>>
//       CHECK:   memref.copy %[[ARG]], %[[ALLOC]]
//       CHECK:   return %[[CASTED]]
func.func @clone_with_layout_map(%arg0: memref<?xf32, strided<[?], offset: ?>>)
    -> memref<?xf32, strided<[?], offset: ?>> {
  return %arg0 : memref<?xf32, strided<[?], offset: ?>>
}

// -----

// A clone of a subview has the type of the subview.

// CHECK-LABEL: func @clone_subview(
//  CHECK-SAME:     %[[ARG:.*]]: memref<?x?xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
//       CHECK:   %[[SUBVIEW:.*]] = memref.subview %[[ARG]]
//       CHECK:   %[[ALLOC:.*]] = memref.alloc(%[[SIZE]], %[[SIZE]]) : memref<?x?xf32>
//       CHECK:   %[[CASTED:.*]] = memref.cast %[[ALLOC]] : memref<?x?xf32> to memref<?x?xf32, strided<[?, 1], offset: ?>>
//       CHECK:   memref.copy %[[SUBVIEW]], %[[ALLOC]] :
//       CHECK:   return %[[CASTED]]
func.func @clone_subview(%arg0: memref<?x?xf32>, %offset: index, %size: index)
    -> memref<?x?xf32, strided<[?, 1], offset: ?>> {
  %0 = memref.subview %arg0[%offset, %offset][%size, %size][1, 1]
      : memref<?x?xf32> to memref<?x?xf32, strided<[?, 1], offset: ?>>
  return %0 : memref<?x?xf32, strided<[?, 1], offset: ?>>
}

// -----

// A buffer with this layout map cannot be cloned: the clone is allocated with
// the identity layout, which cannot be cast to this type.

// expected-error @below {{unable to build a clone for a buffer of type 'memref<?xf32, strided<[10], offset: ?>>'}}
func.func @clone_with_invalid_layout_map(%arg0: memref<?xf32, strided<[10], offset: ?>>)
    -> memref<?xf32, strided<[10], offset: ?>> {
  return %arg0 : memref<?xf32, strided<[10], offset: ?>>
}
