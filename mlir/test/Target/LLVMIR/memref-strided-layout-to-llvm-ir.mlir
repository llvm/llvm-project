// RUN: mlir-opt %s \
// RUN:   --expand-strided-metadata \
// RUN:   --lower-affine \
// RUN:   --finalize-memref-to-llvm \
// RUN:   --convert-arith-to-llvm \
// RUN:   --convert-func-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN: | mlir-translate --mlir-to-llvmir | FileCheck %s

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
