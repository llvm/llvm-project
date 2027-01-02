// RUN: fir-opt --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s | FileCheck %s

// OpenMP assumption attributes (default_func_attrs) on fir.call must survive
// conversion to LLVM dialect calls, for both direct and indirect callees.
// The translation of these attributes to LLVM IR is tested in
// mlir/test/Target/LLVMIR/call-default-func-attrs.mlir.
func.func private @callee(f32) -> f32

func.func @direct_assume(%arg: f32) -> f32 {
  %result = fir.call @callee(%arg) fastmath<contract> {default_func_attrs = {llvm.assume = "omp_no_openmp"}} : (f32) -> f32
  return %result : f32
}

// CHECK-LABEL: llvm.func @direct_assume(
// CHECK: llvm.call @callee(
// CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}{{.*}}fastmathFlags = #llvm.fastmath<contract>

func.func @indirect_assume(%callee: (f32) -> f32, %arg: f32) -> f32 {
  %result = fir.call %callee(%arg) fastmath<contract> {default_func_attrs = {llvm.assume = "omp_no_openmp"}} : (f32) -> f32
  return %result : f32
}

// CHECK-LABEL: llvm.func @indirect_assume(
// CHECK: llvm.call %{{[^ (]+}}(
// CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}{{.*}}fastmathFlags = #llvm.fastmath<contract>
