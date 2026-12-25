// RUN: mlir-opt %s -convert-math-to-libm -mlir-print-debuginfo \
// RUN:   -mlir-print-local-scope | FileCheck %s

// The libm declaration takes the module's location.
// CHECK-LABEL: func.func private @erff(f32) -> f32
// CHECK-SAME:    loc("module.py":1:1)
module {
  func.func @f(%x: f32) -> f32 {
    %0 = math.erf %x : f32 loc("erf.py":2:3)
    return %0 : f32
  }
} loc("module.py":1:1)
