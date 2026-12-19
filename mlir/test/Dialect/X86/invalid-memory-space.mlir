// RUN: mlir-opt %s -convert-vector-to-llvm=enable-x86 -verify-diagnostics

// A GS-relative address cannot be used as a flat pointer.
func.func @gs_broadcast(%a: memref<1xbf16, 256>) -> vector<4xf32> {
  // expected-error @+1 {{failed to legalize operation 'x86.avx.bcst_to_f32.packed'}}
  %v = x86.avx.bcst_to_f32.packed %a : memref<1xbf16, 256> -> vector<4xf32>
  return %v : vector<4xf32>
}
