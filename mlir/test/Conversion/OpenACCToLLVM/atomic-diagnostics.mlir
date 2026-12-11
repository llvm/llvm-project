// RUN: mlir-opt %s -acc-to-llvm -verify-diagnostics -split-input-file

// Reading a `complex<f32>` into a `complex<f64>` converts each part from `f32`
// to `f64`. memref's `genCast` does not generate scalar conversions, so the
// read cannot be lowered.
func.func @convert_read_complex_unsupported(%v: memref<complex<f64>>, %x: memref<complex<f32>>) {
  // expected-error @below {{failed to legalize operation 'acc.atomic.read'}}
  acc.atomic.read %v = %x : memref<complex<f64>>, memref<complex<f32>>, complex<f32>
  return
}
