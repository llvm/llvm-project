// RUN: mlir-opt %s --transform-interpreter | FileCheck %s

// Default vector memory ops must use the memref element ABI alignment, not
// preferred. With data layout i16:16:32 (ABI=2, preferred=4), overstating
// align is UB.

// CHECK-LABEL: func @load_i16_abi_alignment
// CHECK: llvm.load %{{.*}} <alignment = 2> : !llvm.ptr -> vector<1xi16>
func.func @load_i16_abi_alignment(%base: memref<2xi16>) -> vector<1xi16> {
  %c1 = arith.constant 1 : index
  %0 = vector.load %base[%c1] : memref<2xi16>, vector<1xi16>
  return %0 : vector<1xi16>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_conversion_patterns to %f {
      transform.apply_conversion_patterns.vector.vector_to_llvm
    } with type_converter {
      transform.apply_conversion_patterns.memref.memref_to_llvm_type_converter
          data_layout = "e-i16:16:32"
    } <legal_dialects = ["llvm", "builtin", "func", "arith", "memref"],
       partial_conversion> : !transform.any_op
    transform.yield
  }
}
