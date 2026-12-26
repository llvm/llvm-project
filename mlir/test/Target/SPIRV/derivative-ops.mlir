// RUN: mlir-translate --no-implicit-module --split-input-file --test-spirv-roundtrip %s | FileCheck %s

// RUN: %if spirv-tools %{ rm -rf %t %}
// RUN: %if spirv-tools %{ mkdir %t %}
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv --split-input-file --spirv-save-validation-files-with-prefix=%t/module %s %}
// RUN: %if spirv-tools %{ spirv-val %t %}

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {
  spirv.func @fwidth(%p : f32, %uv : vector<2xf32>) "None" {
    // CHECK: spirv.Fwidth %arg0 : f32
    %width_p = spirv.Fwidth %p : f32
    // CHECK: spirv.Fwidth %arg1 : vector<2xf32>
    %width_uv = spirv.Fwidth %uv : vector<2xf32>
    spirv.Return
  }
}
