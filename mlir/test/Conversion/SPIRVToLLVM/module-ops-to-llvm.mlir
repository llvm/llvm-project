// RUN: mlir-opt --convert-spirv-to-llvm %s | FileCheck %s
// RUN: mlir-opt --convert-spirv-to-llvm='allow-pattern-rollback=0' %s | FileCheck %s

//===----------------------------------------------------------------------===//
// spirv.module
//===----------------------------------------------------------------------===//

// CHECK: module
spirv.module Logical GLSL450 {}

// CHECK: module @foo
spirv.module @foo Logical GLSL450 {}

// CHECK: module
spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader], [SPV_KHR_16bit_storage]> {}

// CHECK: module attributes
// CHECK-SAME: i64 = dense<64>
// CHECK-SAME: !llvm.ptr = dense<32>
// CHECK-SAME: llvm.data_layout = "e-p:32:32-i64:64-
// CHECK-SAME: llvm.target_triple = "spirv32-unknown-unknown"
spirv.module Physical32 OpenCL {}

// CHECK: module @physical64 attributes
// CHECK-SAME: i64 = dense<64>
// CHECK-SAME: llvm.data_layout = "e-i64:64-
// CHECK-SAME: llvm.target_triple = "spirv64-unknown-unknown"
spirv.module @physical64 Physical64 OpenCL {}

// CHECK: module @host attributes
module @host attributes {dlti.dl_spec = #dlti.dl_spec<"dlti.legal_int_widths" = array<i32: 32, 64>, i64 = dense<32> : vector<2xi64>>} {
  // CHECK: module @kernels attributes
  // CHECK-SAME: i64 = dense<64>
  spirv.module @kernels Physical64 OpenCL {}
}

// CHECK: module
spirv.module Logical GLSL450 {
	// CHECK-LABEL: llvm.func @empty()
  spirv.func @empty() -> () "None" {
		// CHECK: llvm.return
    spirv.Return
  }
}
