// RUN: mlir-opt %s -split-input-file -test-acc-allocation-escape | FileCheck %s
// RUN: mlir-opt %s -split-input-file -pass-pipeline='builtin.module(test-acc-allocation-escape{follow-compute-region-inputs})' | FileCheck %s --check-prefix=FOLLOW

// Without the option, an acc.compute_region input is an unknown use of the
// address. With it, the input is followed to the block argument and the load
// of that argument is a read.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end
// FOLLOW: candidate: memref.alloca
// FOLLOW-NEXT: tracked: yes
// FOLLOW-NEXT: access: Ref func.func
// FOLLOW-NEXT: access: Ref acc.compute_region
// FOLLOW-NEXT: access: Ref memref.load
// FOLLOW-NEXT: end

func.func @compute_region_input() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  acc.compute_region ins(%arg = %a) : (memref<f32>) {
    %v = memref.load %arg[] : memref<f32>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// acc.kernel_environment writes a resource of its own. Without the option
// that write is an unknown store of the address. With the option the
// environment is a consumer, and the load inside it is a read.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end
// FOLLOW: candidate: memref.alloca
// FOLLOW-NEXT: tracked: yes
// FOLLOW-NEXT: access: Ref func.func
// FOLLOW-NEXT: access: Ref acc.kernel_environment
// FOLLOW-NEXT: access: Ref memref.load
// FOLLOW-NEXT: end

func.func @kernel_environment_operand() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  acc.kernel_environment dataOperands(%a : memref<f32>) {
    %v = memref.load %a[] : memref<f32>
  }
  return
}
