// RUN: mlir-opt --no-implicit-module --spirv-update-vce %s | FileCheck %s
// RUN: %if spirv-tools %{ mlir-opt --no-implicit-module --spirv-update-vce %s | mlir-translate --no-implicit-module --serialize-spirv | spirv-val %}

// CHECK: requires #spirv.vce<v1.0, [FunctionPointersINTEL, Kernel, Addresses], [SPV_INTEL_function_pointers]>
spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Kernel, Addresses, FunctionPointersINTEL], [SPV_INTEL_function_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @function_pointer_arg(%arg0: !spirv.ptr<() -> (), Function>) "None" {
    spirv.Return
  }
  spirv.func @kernel() "None" {
    spirv.Return
  }
  spirv.EntryPoint "Kernel" @kernel
}
