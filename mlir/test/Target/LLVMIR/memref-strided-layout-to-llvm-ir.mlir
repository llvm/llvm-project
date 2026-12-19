// RUN: mlir-opt %s \
// RUN:   --expand-strided-metadata \
// RUN:   --lower-affine \
// RUN:   --finalize-memref-to-llvm \
// RUN:   --convert-arith-to-llvm \
// RUN:   --convert-func-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN: | mlir-translate --mlir-to-llvmir | FileCheck %s

// Transposing `memref<?x?x128xf32, strided<[128, ?, 1]>>` preserves its dynamic
// stride in slot [4, 0], so `memref.copy` lowers to `@memrefCopy`.
// CHECK-LABEL: define void @copy_transposed_strided(
//  CHECK-SAME:   ptr %{{[^,]+}}, ptr %{{[^,]+}}, i64 %{{[^,]+}}, i64 %{{[^,]+}}, i64 %{{[^,]+}}, i64 %{{[^,]+}}, i64 %{{[^,]+}}, i64 %[[STRIDE1:[^,]+]], i64 %{{[^,]+}},
//       CHECK:   insertvalue { ptr, ptr, i64, [3 x i64], [3 x i64] } %{{.*}}, i64 %[[STRIDE1]], 4, 1
//       CHECK:   %[[PERM_STRIDE:.*]] = extractvalue { ptr, ptr, i64, [3 x i64], [3 x i64] } %{{.*}}, 4, 1
//       CHECK:   insertvalue { ptr, ptr, i64, [3 x i64], [3 x i64] } %{{.*}}, i64 %[[PERM_STRIDE]], 4, 0
//   CHECK-NOT:   call void @llvm.memcpy
//       CHECK:   call void @memrefCopy(i64 4, ptr %{{.*}}, ptr %{{.*}})
//       CHECK:   ret void
func.func @copy_transposed_strided(
    %src: memref<?x?x128xf32, strided<[128, ?, 1]>>,
    %dst: memref<?x?x128xf32>) {
  %t = memref.transpose %src (i, j, k) -> (j, i, k)
      : memref<?x?x128xf32, strided<[128, ?, 1]>>
      to memref<?x?x128xf32, strided<[?, 128, 1]>>
  memref.copy %t, %dst
      : memref<?x?x128xf32, strided<[?, 128, 1]>> to memref<?x?x128xf32>
  return
}

// Permuting contiguous unit dims of a dynamic identity memref keeps the
// identity layout, so `memref.copy` lowers to `@llvm.memcpy`.
// CHECK-LABEL: define void @copy_identity_transpose(
//   CHECK-NOT:   call void @memrefCopy
//       CHECK:   call void @llvm.memcpy.p0.p0.i64(ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i1 false)
//       CHECK:   ret void
func.func @copy_identity_transpose(
    %src: memref<?x?x1x1xf32>,
    %dst: memref<?x?x1x1xf32>) {
  %t = memref.transpose %src (i, j, k, l) -> (i, j, l, k)
      : memref<?x?x1x1xf32> to memref<?x?x1x1xf32>
  memref.copy %t, %dst : memref<?x?x1x1xf32> to memref<?x?x1x1xf32>
  return
}

// Expanding `collapse_shape` into a dynamic identity memref keeps the identity
// layout, so `memref.copy` lowers to `@llvm.memcpy`.
// CHECK-LABEL: define void @copy_collapsed_identity(
//   CHECK-NOT:   call void @memrefCopy
//       CHECK:   call void @llvm.memcpy.p0.p0.i64(ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i1 false)
//       CHECK:   ret void
func.func @copy_collapsed_identity(
    %src: memref<?x?x4x?x6x7xi32>,
    %dst: memref<?x?x42xi32>) {
  %c = memref.collapse_shape %src [[0], [1, 2, 3], [4, 5]]
      : memref<?x?x4x?x6x7xi32> into memref<?x?x42xi32>
  memref.copy %c, %dst : memref<?x?x42xi32> to memref<?x?x42xi32>
  return
}
