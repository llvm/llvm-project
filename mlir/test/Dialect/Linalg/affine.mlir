// RUN: mlir-opt %s -convert-linalg-to-affine-loops | FileCheck %s

// Test that we can lower all the way to LLVM without crashing, don't check results here.
// RUN: mlir-opt %s -convert-linalg-to-affine-loops -test-lower-to-llvm -o=/dev/null 2>&1

func.func @matmul(%arg0: memref<?xi8>, %M: index, %N: index, %K: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %A = memref.view %arg0[%c0][%M, %K] : memref<?xi8> to memref<?x?xf32>
  %B = memref.view %arg0[%c0][%K, %N] : memref<?xi8> to memref<?x?xf32>
  %C = memref.view %arg0[%c0][%M, %N] : memref<?xi8> to memref<?x?xf32>
  linalg.matmul ins(%A, %B: memref<?x?xf32>, memref<?x?xf32>)
               outs(%C: memref<?x?xf32>)
  return
}

//----------------------------------------------------------------------------//
// Named ops to loops.
//----------------------------------------------------------------------------//
func.func @named_batch_matmul(%A: memref<?x?x?xf32>, %B: memref<?x?x?xf32>, %C: memref<?x?x?xf32>) {
  linalg.batch_matmul ins(%A, %B: memref<?x?x?xf32>, memref<?x?x?xf32>)
                     outs(%C : memref<?x?x?xf32>)
  return
}
// CHECK-LABEL: @named_batch_matmul
//  CHECK-SAME: %[[mA:[a-zA-Z0-9]+]]: memref<?x?x?xf32>
//  CHECK-SAME: %[[mB:[a-zA-Z0-9]+]]: memref<?x?x?xf32>
//  CHECK-SAME: %[[mC:[a-zA-Z0-9]+]]: memref<?x?x?xf32>
//       CHECK: %[[B:.*]] = memref.dim %[[mA]], %c0 : memref<?x?x?xf32>
//       CHECK: %[[M:.*]] = memref.dim %[[mA]], %c1 : memref<?x?x?xf32>
//       CHECK: %[[K:.*]] = memref.dim %[[mA]], %c2 : memref<?x?x?xf32>
//       CHECK: %[[N:.*]] = memref.dim %[[mB]], %c2 : memref<?x?x?xf32>
//       CHECK: affine.for %[[b:.*]] = {{.*}}0 to %[[B]] {
//       CHECK:   affine.for %[[m:.*]] = {{.*}}0 to %[[M]] {
//       CHECK:     affine.for %[[n:.*]] = {{.*}}0 to %[[N]] {
//       CHECK:       affine.for %[[k:.*]] = {{.*}}0 to %[[K]] {
//       CHECK:       %[[va:.*]] = affine.load %[[mA]][%[[b]], %[[m]], %[[k]]] : memref<?x?x?xf32>
//       CHECK:       %[[vb:.*]] = affine.load %[[mB]][%[[b]], %[[k]], %[[n]]] : memref<?x?x?xf32>
//       CHECK:       %[[vc:.*]] = affine.load %[[mC]][%[[b]], %[[m]], %[[n]]] : memref<?x?x?xf32>
//       CHECK:       %[[inc:.*]] = arith.mulf %[[va]], %[[vb]] : f32
//       CHECK:       %[[res:.*]] = arith.addf %[[vc]], %[[inc]] : f32
//       CHECK:       affine.store %[[res]], %[[mC]][%[[b]], %[[m]], %[[n]]] : memref<?x?x?xf32>

//----------------------------------------------------------------------------//
// Loop bounds that are not valid affine dims.
//----------------------------------------------------------------------------//

// The bound is an scf.for induction variable, which is not a valid affine dim.
func.func @negative_fill_bound_scf_for_iv(%n: index, %cst: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %buf = memref.alloc(%i) : memref<?xf32>
    linalg.fill ins(%cst : f32) outs(%buf : memref<?xf32>)
  }
  return
}
// CHECK-LABEL: @negative_fill_bound_scf_for_iv
//       CHECK:   scf.for
//       CHECK:     linalg.fill
//   CHECK-NOT:   affine.for

// The bound is the size of an scf.for iter_arg, which is not a valid affine dim
// either. The ops created to compute it must be erased.
func.func @negative_fill_bound_scf_for_iter_arg(%n: index, %cst: f32,
                                                %init: memref<?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0 to %n step %c1
      iter_args(%buf = %init) -> memref<?xf32> {
    linalg.fill ins(%cst : f32) outs(%buf : memref<?xf32>)
    scf.yield %buf : memref<?xf32>
  }
  return
}
// CHECK-LABEL: @negative_fill_bound_scf_for_iter_arg
//       CHECK:   scf.for
//  CHECK-NEXT:     linalg.fill
//  CHECK-NEXT:     scf.yield
//   CHECK-NOT:   affine.for

// The bound is a function argument, which is a valid affine symbol.
func.func @fill_bound_func_arg_in_scf_for(%n: index, %m: index, %cst: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %buf = memref.alloc(%m) : memref<?xf32>
    linalg.fill ins(%cst : f32) outs(%buf : memref<?xf32>)
  }
  return
}
// CHECK-LABEL: @fill_bound_func_arg_in_scf_for
//  CHECK-SAME:   %{{.*}}: index, %[[M:.*]]: index, %[[CST:.*]]: f32
//       CHECK:   scf.for
//       CHECK:     %[[BUF:.*]] = memref.alloc(%[[M]])
//       CHECK:     affine.for %[[J:.*]] = 0 to %[[M]] {
//       CHECK:       affine.store %[[CST]], %[[BUF]][%[[J]]]
//   CHECK-NOT:   linalg.fill
