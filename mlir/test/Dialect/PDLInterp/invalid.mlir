// RUN: mlir-opt %s -split-input-file -verify-diagnostics

//===----------------------------------------------------------------------===//
// pdl_interp::CreateOperationOp
//===----------------------------------------------------------------------===//

pdl_interp.func @rewriter() {
  // expected-error@+1 {{op has inferred results, but the created operation 'foo.op' does not support result type inference}}
  %op = pdl_interp.create_operation "foo.op" -> <inferred>
  pdl_interp.finalize
}

// -----

pdl_interp.func @rewriter() {
  %type = pdl_interp.create_type i32
  // expected-error@+1 {{op with inferred results cannot also have explicit result types}}
  %op = "pdl_interp.create_operation"(%type) {
    inferredResultTypes,
    inputAttributeNames = [],
    name = "foo.op",
    operandSegmentSizes = array<i32: 0, 0, 1, 0>
  } : (!pdl.type) -> (!pdl.operation)
  pdl_interp.finalize
}

// -----

//===----------------------------------------------------------------------===//
// pdl_interp::CreateRangeOp
//===----------------------------------------------------------------------===//

pdl_interp.func @rewriter(%value: !pdl.value, %type: !pdl.type) {
  // expected-error @below {{expected operand to have element type '!pdl.value', but got '!pdl.type'}}
  %range = pdl_interp.create_range %value, %type : !pdl.value, !pdl.type
  pdl_interp.finalize
}

// -----

pdl_interp.func @rewriter(%region: !pdl.region) {
  // expected-error @below {{expected element of pdl.range to be one of [!pdl.attribute, !pdl.operation, !pdl.type, !pdl.value], but got '!pdl.region'}}
  %range = pdl_interp.create_range %region : !pdl.region
  pdl_interp.finalize
}

// -----

//===----------------------------------------------------------------------===//
// pdl_interp::ForEachOp
//===----------------------------------------------------------------------===//

pdl_interp.func @matcher(%ops: !pdl.range<operation>) {
  // expected-error @below {{expected element of pdl.range to be one of [!pdl.attribute, !pdl.operation, !pdl.type, !pdl.value], but got '!pdl.region'}}
  pdl_interp.foreach %r : !pdl.region in %ops {
    pdl_interp.continue
  } -> ^end
^end:
  pdl_interp.finalize
}

// -----

pdl_interp.func @matcher(%ops: !pdl.range<operation>) {
  // expected-error @below {{operand must be a range of loop variable type}}
  "pdl_interp.foreach"(%ops)[^end] ({
  ^bb0(%r: !pdl.region):
    pdl_interp.continue
  }) : (!pdl.range<operation>) -> ()
^end:
  pdl_interp.finalize
}

// -----

//===----------------------------------------------------------------------===//
// pdl_interp::GetBlockArgumentsOp
//===----------------------------------------------------------------------===//

pdl_interp.func @matcher(%block: !pdl.block) {
  // expected-error @below {{expected `pdl.range<value>` result type when no index is specified, but got: '!pdl.value'}}
  %arg = pdl_interp.get_block_arguments of %block : !pdl.value
  pdl_interp.finalize
}
