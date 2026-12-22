// RUN: mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

func.func @fwidth(%p : f32, %uv : vector<2xf32>) {
  // CHECK: spirv.Fwidth %arg0 : f32
  %width_p = spirv.Fwidth %p : f32
  // CHECK: spirv.Fwidth %arg1 : vector<2xf32>
  %width_uv = spirv.Fwidth %uv : vector<2xf32>
  return
}

// -----

func.func @invalid_width(%p : vector<2xf64>) {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values}}
  %width = spirv.Fwidth %p : vector<2xf64>
  return
}
