// RUN: mlir-opt -ownership-based-buffer-deallocation=allocation-op=memref.alloca \
// RUN:   -split-input-file -verify-diagnostics %s

// The pass fails where the `buildClone` of its allocation operation builds
// nothing, as `memref.alloca`'s does.

// expected-error @below {{the allocation operation builds no clone of a value of type 'memref<4xf32>'}}
func.func @argument_returned(%arg0: memref<4xf32>) -> memref<4xf32> {
  return %arg0 : memref<4xf32>
}

// -----

func.func private @callee() -> memref<4xf32>

func.func @unknown_ownership_returned(%arg0: memref<4xf32>) -> memref<4xf32> {
  %0 = call @callee() : () -> memref<4xf32>
  // expected-error @below {{the allocation operation builds no clone of a value of type 'memref<4xf32>'}}
  %1 = builtin.unrealized_conversion_cast %0, %arg0
    : memref<4xf32>, memref<4xf32> to memref<4xf32>
  return %1 : memref<4xf32>
}
