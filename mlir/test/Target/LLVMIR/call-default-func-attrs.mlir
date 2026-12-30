// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// Discardable OpenMP assumptions on a call (default_func_attrs) are translated
// to call-site attributes in LLVM IR, for both direct and indirect callees.

llvm.func @callee(f32) -> f32

// CHECK-LABEL: define float @direct_assume(
llvm.func @direct_assume(%arg: f32) -> f32 {
  // CHECK: call contract float @callee(
  // CHECK-SAME: ) #[[$ASSUME:[0-9]+]]
  %0 = llvm.call @callee(%arg) {default_func_attrs = {llvm.assume = "omp_no_openmp"}, fastmathFlags = #llvm.fastmath<contract>} : (f32) -> f32
  llvm.return %0 : f32
}

// CHECK-LABEL: define float @indirect_assume(
llvm.func @indirect_assume(%callee: !llvm.ptr, %arg: f32) -> f32 {
  // CHECK: call contract float %{{[^ (]+}}(
  // CHECK-SAME: ) #[[$ASSUME]]
  %0 = llvm.call %callee(%arg) {default_func_attrs = {llvm.assume = "omp_no_openmp"}, fastmathFlags = #llvm.fastmath<contract>} : !llvm.ptr, (f32) -> f32
  llvm.return %0 : f32
}

// CHECK: attributes #[[$ASSUME]] = { "llvm.assume"="omp_no_openmp" }
