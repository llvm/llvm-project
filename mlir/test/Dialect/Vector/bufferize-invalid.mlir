// RUN: mlir-opt %s --one-shot-bufferize="dialect-filter=vector,bufferization copy-before-write unknown-type-conversion=identity-layout-map allow-unknown-ops" -split-input-file -verify-diagnostics

// CHECK-LABEL: func @mask(
func.func @mask(%t0: tensor<?xf32>, %val: vector<16xf32>, %idx: index, %m0: vector<16xi1>) -> tensor<?xf32> {
  // expected-error @+1 {{'vector.mask' op body must bufferize in-place}}
  %0 = vector.mask %m0 { vector.transfer_write %val, %t0[%idx] : vector<16xf32>, tensor<?xf32> } : vector<16xi1> -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

// The passthru has the type of the first result, so a vector is yielded first.
// The tensor gives the op tensor semantics, otherwise it is not bufferized.
func.func @empty_mask_passthru(%v: vector<16xf32>, %t0: tensor<?xf32>, %m0: vector<16xi1>, %pt: vector<16xf32>) -> (vector<16xf32>, tensor<?xf32>) {
  // expected-error @+2 {{'vector.mask' op cannot bufferize an empty mask with a passthru}}
  // expected-error @+1 {{failed to bufferize op}}
  %0, %1 = vector.mask %m0, %pt { vector.yield %v, %t0 : vector<16xf32>, tensor<?xf32> } : vector<16xi1> -> (vector<16xf32>, tensor<?xf32>)
  return %0, %1 : vector<16xf32>, tensor<?xf32>
}
