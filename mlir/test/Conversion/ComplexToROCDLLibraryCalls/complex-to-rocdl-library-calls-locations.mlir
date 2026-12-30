// RUN: mlir-opt %s -convert-complex-to-rocdl-library-calls \
// RUN:   -mlir-print-debuginfo -mlir-print-local-scope | FileCheck %s

// The library declaration takes the module's location.
// CHECK-LABEL: func.func private @__ocml_cabs_f32(complex<f32>) -> f32
// CHECK-SAME:    loc("module.py":1:1)
module {
  func.func @f(%x: complex<f32>) -> f32 {
    %0 = complex.abs %x : complex<f32> loc("abs.py":2:3)
    return %0 : f32
  }
} loc("module.py":1:1)
