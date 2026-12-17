// RUN: mlir-opt %s -split-input-file -verify-diagnostics

func.func @avx512_vp2intersect_1024_bit(%a: vector<16xi64>)
    -> (vector<16xi1>, vector<16xi1>) {
  // expected-error @+1 {{custom op 'x86.avx512.vp2intersect' 'a' must be vector<16xi32>, vector<8xi32> or vector<8xi64>, but got 'vector<16xi64>'}}
  %0, %1 = x86.avx512.vp2intersect %a, %a : vector<16xi64>
  return %0, %1 : vector<16xi1>, vector<16xi1>
}
