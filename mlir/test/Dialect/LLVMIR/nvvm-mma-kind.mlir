// RUN: mlir-opt %s -split-input-file | mlir-opt -split-input-file | FileCheck %s

// Round-trip tests for dense mma.sync with kind::f8f6f4 (m16n8k32) and f64 at
// M = 16.

// CHECK-LABEL: @mma_kind_e4m3_e2m1
llvm.func @mma_kind_e4m3_e2m1(%a0 : i32, %a1 : i32, %a2 : i32, %a3 : i32, %b0 : i32, %b1 : i32, %c0 : f32, %c1 : f32, %c2 : f32, %c3 : f32) -> !llvm.struct<(f32, f32, f32, f32)> {
  // CHECK: nvvm.mma.sync A[{{.*}}] B[{{.*}}] C[{{.*}}] shape = <m = 16, n = 8, k = 32>, layout_a = row, layout_b = col, multiplicand_a_ptx_type = e4m3, multiplicand_b_ptx_type = e2m1, kind = f8f6f4 : (i32, i32, f32) -> !llvm.struct<(f32, f32, f32, f32)>
  %0 = nvvm.mma.sync A[%a0, %a1, %a2, %a3] B[%b0, %b1] C[%c0, %c1, %c2, %c3]
     shape = <m = 16, n = 8, k = 32>, layout_a = row, layout_b = col, multiplicand_a_ptx_type = e4m3, multiplicand_b_ptx_type = e2m1, kind = f8f6f4 : (i32, i32, f32) -> !llvm.struct<(f32, f32, f32, f32)>
  llvm.return %0 : !llvm.struct<(f32, f32, f32, f32)>
}

// -----

// CHECK-LABEL: @mma_e3m2_no_kind
llvm.func @mma_e3m2_no_kind(%a0 : i32, %a1 : i32, %a2 : i32, %a3 : i32, %b0 : i32, %b1 : i32, %c0 : vector<2xf16>, %c1 : vector<2xf16>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)> {
  // CHECK: nvvm.mma.sync A[{{.*}}] B[{{.*}}] C[{{.*}}] shape = <m = 16, n = 8, k = 32>, layout_a = row, layout_b = col, multiplicand_a_ptx_type = e3m2, multiplicand_b_ptx_type = e3m2 : (i32, i32, vector<2xf16>)
  %0 = nvvm.mma.sync A[%a0, %a1, %a2, %a3] B[%b0, %b1] C[%c0, %c1]
     shape = <m = 16, n = 8, k = 32>, layout_a = row, layout_b = col, multiplicand_a_ptx_type = e3m2, multiplicand_b_ptx_type = e3m2 : (i32, i32, vector<2xf16>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>
  llvm.return %0 : !llvm.struct<(vector<2xf16>, vector<2xf16>)>
}

// -----

// CHECK-LABEL: @mma_m16n8k8_f64
llvm.func @mma_m16n8k8_f64(%a0 : f64, %a1 : f64, %a2 : f64, %a3 : f64, %b0 : f64, %b1 : f64, %c0 : f64, %c1 : f64, %c2 : f64, %c3 : f64) -> !llvm.struct<(f64, f64, f64, f64)> {
  // CHECK: nvvm.mma.sync A[{{.*}}] B[{{.*}}] C[{{.*}}] shape = <m = 16, n = 8, k = 8>, layout_a = row, layout_b = col : (f64, f64, f64) -> !llvm.struct<(f64, f64, f64, f64)>
  %0 = nvvm.mma.sync A[%a0, %a1, %a2, %a3] B[%b0, %b1] C[%c0, %c1, %c2, %c3]
     shape = <m = 16, n = 8, k = 8>, layout_a = row, layout_b = col : (f64, f64, f64) -> !llvm.struct<(f64, f64, f64, f64)>
  llvm.return %0 : !llvm.struct<(f64, f64, f64, f64)>
}
