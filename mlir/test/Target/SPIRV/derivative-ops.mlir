// RUN: mlir-translate --no-implicit-module --split-input-file --test-spirv-roundtrip %s | FileCheck %s

// RUN: %if spirv-tools %{ rm -rf %t %}
// RUN: %if spirv-tools %{ mkdir %t %}
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv --split-input-file --spirv-save-validation-files-with-prefix=%t/module %s %}
// RUN: %if spirv-tools %{ spirv-val %t %}

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {
  spirv.func @derivatives(%p : f32, %uv : vector<2xf32>) "None" {
    // CHECK: spirv.DPdx %arg0 : f32
    %dx_p = spirv.DPdx %p : f32
    // CHECK: spirv.DPdx %arg1 : vector<2xf32>
    %dx_uv = spirv.DPdx %uv : vector<2xf32>
    // CHECK: spirv.DPdy %arg0 : f32
    %dy_p = spirv.DPdy %p : f32
    // CHECK: spirv.DPdy %arg1 : vector<2xf32>
    %dy_uv = spirv.DPdy %uv : vector<2xf32>
    spirv.Return
  }
}
