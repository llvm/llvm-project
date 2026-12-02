// RUN: fir-opt --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s | FileCheck %s
// RUN: fir-opt --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

// Preserve the direct callee alongside converted fast-math properties and
// discardable attributes. An indirect call must keep its function operand.
func.func private @callee(f32) -> f32

func.func @direct(%arg: f32) -> f32 {
  %result = fir.call @callee(%arg) fastmath<contract> {test.tag = "direct"} : (f32) -> f32
  return %result : f32
}

// CHECK-LABEL: llvm.func @direct(
// CHECK: llvm.call @callee({{.*}}) {{.*}}fastmathFlags = #llvm.fastmath<contract>{{.*}}test.tag = "direct"

func.func @indirect(%callee: (f32) -> f32, %arg: f32) -> f32 {
  %result = fir.call %callee(%arg) fastmath<contract> {test.tag = "indirect"} : (f32) -> f32
  return %result : f32
}

// CHECK-LABEL: llvm.func @indirect(
// CHECK: llvm.call %{{.*}}({{.*}}) {{.*}}fastmathFlags = #llvm.fastmath<contract>{{.*}}test.tag = "indirect"

func.func @direct_assume(%arg: f32) -> f32 {
  %result = fir.call @callee(%arg) fastmath<contract> {default_func_attrs = {llvm.assume = "omp_no_openmp"}} : (f32) -> f32
  return %result : f32
}

// CHECK-LABEL: llvm.func @direct_assume(
// CHECK: llvm.call @callee(
// CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}{{.*}}fastmathFlags = #llvm.fastmath<contract>
// LLVM-LABEL: define float @direct_assume(
// LLVM: call contract float @callee(
// LLVM-SAME: ) #[[ASSUMPTIONS:[0-9]+]]

func.func @indirect_assume(%callee: (f32) -> f32, %arg: f32) -> f32 {
  %result = fir.call %callee(%arg) fastmath<contract> {default_func_attrs = {llvm.assume = "omp_no_openmp"}} : (f32) -> f32
  return %result : f32
}

// CHECK-LABEL: llvm.func @indirect_assume(
// CHECK: llvm.call %{{[^ (]+}}(
// CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}{{.*}}fastmathFlags = #llvm.fastmath<contract>
// LLVM-LABEL: define float @indirect_assume(
// LLVM: call contract float %{{[^ (]+}}(
// LLVM-SAME: ) #[[ASSUMPTIONS]]
// LLVM: attributes #[[ASSUMPTIONS]] = { "llvm.assume"="omp_no_openmp" }
