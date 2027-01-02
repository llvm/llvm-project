// RUN: mlir-opt %s -split-input-file -canonicalize | FileCheck %s --check-prefix=CANON
// RUN: mlir-opt %s -split-input-file -cse | FileCheck %s --check-prefix=CSE

// CANON-LABEL: @addf_commutative_constant
// CANON-SAME: %[[A:.+]]: vector<4xf32>
func.func @addf_commutative_constant(%a : vector<4xf32>) -> vector<4xf32> {
  // CANON: %[[CST:.+]] = arith.constant dense<2.000000e+00> : vector<4xf32>
  // CANON: %[[R:.+]] = nvgpu.addf %[[A]], %[[CST]] <rnd = rz> : vector<4xf32>
  // CANON: return %[[R]]
  %cst = arith.constant dense<2.0> : vector<4xf32>
  %r = nvgpu.addf %cst, %a <{rnd = #nvvm.fp_rnd_mode<rz>}> : vector<4xf32>
  return %r : vector<4xf32>
}

// -----

// CSE-LABEL: @addf_cse_swapped_operands
// CSE-SAME: %[[A:.+]]: vector<2x3xbf16>, %[[B:.+]]: vector<2x3xbf16>
func.func @addf_cse_swapped_operands(%a : vector<2x3xbf16>, %b : vector<2x3xbf16>)
    -> (vector<2x3xbf16>, vector<2x3xbf16>) {
  // CSE: %[[R:.+]] = nvgpu.addf %[[A]], %[[B]] : vector<2x3xbf16>
  // CSE-NOT: nvgpu.addf
  // CSE: return %[[R]], %[[R]]
  %0 = nvgpu.addf %a, %b : vector<2x3xbf16>
  %1 = nvgpu.addf %b, %a : vector<2x3xbf16>
  return %0, %1 : vector<2x3xbf16>, vector<2x3xbf16>
}

// -----

// CSE-LABEL: @addf_cse_different_properties
// CSE-SAME: %[[A:.+]]: vector<4xf16>, %[[B:.+]]: vector<4xf16>
func.func @addf_cse_different_properties(%a : vector<4xf16>, %b : vector<4xf16>)
    -> (vector<4xf16>, vector<4xf16>, vector<4xf16>) {
  // CSE: %[[R0:.+]] = nvgpu.addf %[[A]], %[[B]] : vector<4xf16>
  // CSE: %[[R1:.+]] = nvgpu.addf %[[B]], %[[A]] <ftz = true> : vector<4xf16>
  // CSE: %[[R2:.+]] = nvgpu.addf %[[A]], %[[B]] <sat = sat> : vector<4xf16>
  // CSE: return %[[R0]], %[[R1]], %[[R2]]
  %0 = nvgpu.addf %a, %b : vector<4xf16>
  %1 = nvgpu.addf %b, %a <{ftz = true}> : vector<4xf16>
  %2 = nvgpu.addf %a, %b <{sat = #nvvm.sat_mode<sat>}> : vector<4xf16>
  return %0, %1, %2 : vector<4xf16>, vector<4xf16>, vector<4xf16>
}

// -----

// CANON-LABEL: @addf_dead
// CANON-NOT: nvgpu.addf
// CANON: return
// CSE-LABEL: @addf_dead
// CSE-NOT: nvgpu.addf
// CSE: return
func.func @addf_dead(%a : vector<3xf64>) {
  %0 = nvgpu.addf %a, %a : vector<3xf64>
  return
}
