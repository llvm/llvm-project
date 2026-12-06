// RUN: mlir-opt -convert-spirv-to-llvm -mlir-print-debuginfo \
// RUN:   -mlir-print-local-scope %s | FileCheck %s

// The global that replaces spirv.ExecutionMode takes its location.
// CHECK-LABEL: llvm.mlir.global external constant @__spv__empty_execution_mode_info_
// CHECK-NEXT:    llvm.mlir.poison {{.*}} loc("mode.py":7:1)
// CHECK:         llvm.return {{.*}} loc("mode.py":7:1)
// CHECK-NEXT:  } loc("mode.py":7:1)
spirv.module Logical OpenCL {
  spirv.func @empty() "None" {
    spirv.Return
  }
  spirv.EntryPoint "Kernel" @empty
  spirv.ExecutionMode @empty "ContractionOff" loc("mode.py":7:1)
}
