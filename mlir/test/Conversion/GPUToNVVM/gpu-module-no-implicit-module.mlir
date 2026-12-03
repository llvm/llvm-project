// RUN: mlir-opt %s --no-implicit-module \
// RUN:   --pass-pipeline='gpu.module(convert-gpu-to-nvvm)' | FileCheck %s

// Lower a top-level gpu.module without an enclosing builtin.module.
// CHECK: gpu.module @g
gpu.module @g {
  // CHECK-LABEL: llvm.func @f
  gpu.func @f(%i: index) {
    gpu.return
  }
}
