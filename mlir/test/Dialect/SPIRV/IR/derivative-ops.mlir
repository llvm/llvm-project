// RUN: mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

func.func @derivatives(%p : f32, %uv : vector<2xf32>) {
  // CHECK: spirv.DPdx %arg0 : f32
  %dx_p = spirv.DPdx %p : f32
  // CHECK: spirv.DPdx %arg1 : vector<2xf32>
  %dx_uv = spirv.DPdx %uv : vector<2xf32>
  // CHECK: spirv.DPdy %arg0 : f32
  %dy_p = spirv.DPdy %p : f32
  // CHECK: spirv.DPdy %arg1 : vector<2xf32>
  %dy_uv = spirv.DPdy %uv : vector<2xf32>
  return
}

// -----

func.func @invalid_dpdx(%p : i32) {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values}}
  %dx = spirv.DPdx %p : i32
  return
}

// -----

func.func @invalid_dpdy(%p : vector<2xf64>) {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values}}
  %dy = spirv.DPdy %p : vector<2xf64>
  return
}
