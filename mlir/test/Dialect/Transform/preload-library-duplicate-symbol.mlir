// RUN: split-file %s %t
// RUN: not mlir-opt %t/main.mlir \
// RUN:   -transform-preload-library=transform-library-paths=%t/first.mlir,%t/second.mlir \
// RUN:   2>&1 | FileCheck %s

// This test checks that the preload mechanism fails gracefully when two library
// files define the same public symbol and thus cannot be merged.

// CHECK: first.mlir:2:{{[0-9]+}}: error: doubly defined symbol @same_name
// CHECK: second.mlir:2:{{[0-9]+}}: note: previously defined here
// CHECK: second.mlir:1:{{[0-9]+}}: error: failed to merge symbols into shared library module

//--- main.mlir
module {}

//--- first.mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @same_name(%arg0: !transform.any_op {transform.readonly}) {
    transform.yield
  }
}

//--- second.mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @same_name(%arg0: !transform.any_op {transform.readonly}) {
    transform.yield
  }
}
