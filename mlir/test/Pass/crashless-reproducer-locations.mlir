// RUN: rm -f %t
// RUN: mlir-opt %s --mlir-generate-reproducer=%t -o %t.output
// RUN: mlir-opt %t -run-reproducer --mlir-print-debuginfo | FileCheck %s
// The reproducer never uses the pretty form of the locations, which can't be
// parsed back.
// RUN: mlir-opt %s --mlir-pretty-debuginfo --mlir-print-debuginfo --mlir-generate-reproducer=%t -o %t.pretty
// RUN: mlir-opt %t -run-reproducer --mlir-print-debuginfo | FileCheck %s

// CHECK: loc("original.mlir":15:4)
module @original {} loc("original.mlir":15:4)
