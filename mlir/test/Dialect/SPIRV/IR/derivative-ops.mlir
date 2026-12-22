// RUN: mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

func.func @derivatives(%p : f32, %uv : vector<2xf32>) {
  // CHECK: spirv.DPdx %arg0 : f32
  %dx = spirv.DPdx %p : f32
  // CHECK: spirv.DPdy %arg1 : vector<2xf32>
  %dy = spirv.DPdy %uv : vector<2xf32>
  // CHECK: spirv.Fwidth %arg1 : vector<2xf32>
  %width = spirv.Fwidth %uv : vector<2xf32>
  return
}

// -----

func.func @invalid_derivative(%p : i32) {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values}}
  %dx = spirv.DPdx %p : i32
  return
}

// -----

func.func @invalid_width(%p : vector<2xf64>) {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values}}
  %width = spirv.Fwidth %p : vector<2xf64>
  return
}
