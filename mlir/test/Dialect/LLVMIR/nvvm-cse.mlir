// RUN: mlir-opt %s -cse | FileCheck %s

llvm.func @use(i64, i64)

// CHECK-LABEL: llvm.func @smem_desc_cse(
// CHECK-NEXT: %[[DESC:.*]] = nvvm.tcgen05.mma_smem_desc
// CHECK-NEXT: llvm.call @use(%[[DESC]], %[[DESC]])
// CHECK-NEXT: llvm.return
llvm.func @smem_desc_cse(
    %addr: i32, %ld: i32, %stride: i32,
    %base: i8, %mode: i1, %swizzle: i8) {
  %0 = nvvm.tcgen05.mma_smem_desc
    (%addr, %ld, %stride, %base, %mode, %swizzle)
    : (i32, i32, i32, i8, i1, i8) -> i64
  %1 = nvvm.tcgen05.mma_smem_desc
    (%addr, %ld, %stride, %base, %mode, %swizzle)
    : (i32, i32, i32, i8, i1, i8) -> i64
  llvm.call @use(%0, %1) : (i64, i64) -> ()
  llvm.return
}
