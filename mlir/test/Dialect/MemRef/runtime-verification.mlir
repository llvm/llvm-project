// RUN: mlir-opt %s -generate-runtime-verification -cse -split-input-file | FileCheck %s
// RUN: mlir-opt %s -generate-runtime-verification -expand-strided-metadata -convert-scf-to-cf -convert-to-llvm -reconcile-unrealized-casts -split-input-file | mlir-translate --mlir-to-llvmir --split-input-file | FileCheck %s --check-prefix=LLVMIR

// CHECK-LABEL: func @expand_shape(
//  CHECK-SAME:     %[[m:.*]]: memref<?xf32>
//  CHECK-SAME:     %[[sz0:.*]]: index
//       CHECK:   %[[c0:.*]] = arith.constant 0 : index
//       CHECK:   %[[dim:.*]] = memref.dim %[[m]], %[[c0]]
//       CHECK:   %[[c5:.*]] = arith.constant 5 : index
//       CHECK:   %[[prod:.*]] = arith.muli %[[sz0]], %[[c5]]
//       CHECK:   %[[cmpi:.*]] = arith.cmpi eq, %[[prod]], %[[dim]]
//       CHECK:   cf.assert %[[cmpi]], "ERROR: Runtime op verification failed
func.func @expand_shape(%m: memref<?xf32>, %sz0: index) -> memref<?x5xf32> {
  %0 = memref.expand_shape %m [[0, 1]] output_shape [%sz0, 5] : memref<?xf32> into memref<?x5xf32>
  return %0 : memref<?x5xf32>
}

// -----

// Ensure the SCF dialect is loaded.

// CHECK-LABEL: func @subview(
// CHECK:       scf.if
func.func @subview(%memref: memref<1xf32>, %offset: index) {
  memref.subview %memref[%offset] [1] [1] : 
      memref<1xf32> to 
      memref<1xf32, strided<[1], offset: ?>>
  return
}

// -----

// CHECK-LABEL: func @cast_strided_to_identity(
//       CHECK:   %{{.*}}, %{{.*}}, %[[sizes:.*]]:2, %[[strides:.*]]:2 = memref.extract_strided_metadata
//       CHECK:   %[[c0:.*]] = arith.constant 0 : index
//       CHECK:   %[[s0_eq:.*]] = arith.cmpi eq, %[[strides]]#0, %[[sizes]]#1
//       CHECK:   %[[c1:.*]] = arith.constant 1 : index
//       CHECK:   %[[is_unit0:.*]] = arith.cmpi eq, %[[sizes]]#0, %[[c1]]
//       CHECK:   %[[s0_or_u:.*]] = arith.ori %[[s0_eq]], %[[is_unit0]]
//       CHECK:   %[[z0:.*]] = arith.cmpi eq, %[[sizes]]#0, %[[c0]]
//       CHECK:   %[[z1:.*]] = arith.cmpi eq, %[[sizes]]#1, %[[c0]]
//       CHECK:   %[[empty:.*]] = arith.ori %[[z0]], %[[z1]]
//       CHECK:   %[[s0_ok:.*]] = arith.ori %[[s0_or_u]], %[[empty]]
//       CHECK:   cf.assert %[[s0_ok]], "{{.*}}stride mismatch of dim 0
//       CHECK:   %[[s1_eq:.*]] = arith.cmpi eq, %[[strides]]#1, %[[c1]]
//       CHECK:   %[[is_unit1:.*]] = arith.cmpi eq, %[[sizes]]#1, %[[c1]]
//       CHECK:   %[[s1_or_u:.*]] = arith.ori %[[s1_eq]], %[[is_unit1]]
//       CHECK:   %[[s1_ok:.*]] = arith.ori %[[s1_or_u]], %[[empty]]
//       CHECK:   cf.assert %[[s1_ok]], "{{.*}}stride mismatch of dim 1
//
// LLVMIR-DAG:   @[[$DIM0_MSG:assert_msg[0-9_]*]] = private constant {{.*}}stride mismatch of dim 0
// LLVMIR-LABEL: define {{.*}} @cast_strided_to_identity(
// LLVMIR:         %[[SIZE0:.*]] = extractvalue {{.*}} %[[DESC:.*]], 3, 0
// LLVMIR:         %[[SIZE1:.*]] = extractvalue {{.*}} %[[DESC]], 3, 1
// LLVMIR:         %[[STRIDE0:.*]] = extractvalue {{.*}} %[[DESC]], 4, 0
// LLVMIR:         %[[S0_EQ:.*]] = icmp eq i64 %[[STRIDE0]], %[[SIZE1]]
// LLVMIR:         %[[IS_UNIT:.*]] = icmp eq i64 %[[SIZE0]], 1
// LLVMIR:         %[[S0_OR_U:.*]] = or i1 %[[S0_EQ]], %[[IS_UNIT]]
// LLVMIR:         %[[Z0:.*]] = icmp eq i64 %[[SIZE0]], 0
// LLVMIR:         %[[Z1:.*]] = icmp eq i64 %[[SIZE1]], 0
// LLVMIR:         %[[EMPTY:.*]] = or i1 %[[Z0]], %[[Z1]]
// LLVMIR:         %[[S0_OK:.*]] = or i1 %[[S0_OR_U]], %[[EMPTY]]
// LLVMIR:         br i1 %[[S0_OK]], label %{{.*}}, label %[[ABORT:.*]]
// LLVMIR:       [[ABORT]]:
// LLVMIR:         call void @puts(ptr @[[$DIM0_MSG]])
// LLVMIR:         call void @abort()
func.func @cast_strided_to_identity(%m: memref<?x?xf32, strided<[?, 1]>>) -> memref<?x?xf32> {
  %0 = memref.cast %m : memref<?x?xf32, strided<[?, 1]>> to memref<?x?xf32>
  return %0 : memref<?x?xf32>
}

// -----

// CHECK-LABEL: func @cast_empty_to_identity(
//   CHECK-NOT:   stride mismatch
func.func @cast_empty_to_identity(%m: memref<4x0xf32, strided<[?, 1]>>) -> memref<4x0xf32> {
  %0 = memref.cast %m : memref<4x0xf32, strided<[?, 1]>> to memref<4x0xf32>
  return %0 : memref<4x0xf32>
}
