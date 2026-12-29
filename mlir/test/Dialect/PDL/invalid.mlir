// RUN: mlir-opt %s -split-input-file -verify-diagnostics

//===----------------------------------------------------------------------===//
// pdl::ApplyNativeConstraintOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %op = operation "foo.op"

  // expected-error@below {{expected at least one argument}}
  "pdl.apply_native_constraint"() {name = "foo"} : () -> ()
  rewrite %op with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::ApplyNativeRewriteOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %op = operation "foo.op"
  rewrite %op {
    // expected-error@below {{expected at least one argument}}
    "pdl.apply_native_rewrite"() {name = "foo"} : () -> ()
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::AttributeOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %type = type

  // expected-error@below {{expected only one of [`type`, `value`] to be set}}
  %attr = attribute : %type = 10

  %op = operation "foo.op" {"attr" = %attr} -> (%type : !pdl.type)
  rewrite %op with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %op = operation "foo.op"
  rewrite %op {
    %type = type

    // expected-error@below {{expected constant value when specified within a `pdl.rewrite`}}
    %attr = attribute : %type
  }
}

// -----

pdl.pattern : benefit(1) {
  %op = operation "foo.op"
  rewrite %op {
    // expected-error@below {{expected constant value when specified within a `pdl.rewrite`}}
    %attr = attribute
  }
}

// -----

pdl.pattern : benefit(1) {
  // expected-error@below {{expected a bindable user when defined in the matcher body of a `pdl.pattern`}}
  %unused = attribute

  %op = operation "foo.op"
  rewrite %op with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::OperandOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  // expected-error@below {{expected a bindable user when defined in the matcher body of a `pdl.pattern`}}
  %unused = operand

  %op = operation "foo.op"
  rewrite %op with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::OperandsOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  // expected-error@below {{expected a bindable user when defined in the matcher body of a `pdl.pattern`}}
  %unused = operands

  %op = operation "foo.op"
  rewrite %op with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::OperationOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %op = operation "foo.op"
  rewrite %op {
    // expected-error@below {{must have an operation name when nested within a `pdl.rewrite`}}
    %newOp = operation
  }
}

// -----

pdl.pattern : benefit(1) {
  // expected-error@below {{expected the same number of attribute values and attribute names, got 1 names and 0 values}}
  %op = "pdl.operation"() {
    attributeValueNames = ["attr"],
    operandSegmentSizes = array<i32: 0, 0, 0>
  } : () -> (!pdl.operation)
  rewrite %op with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %op = operation "foo.op"
  rewrite %op {
    %type = type

    // expected-error@below {{op must have inferable or constrained result types when nested within `pdl.rewrite`}}
    // expected-note@below {{result type #0 was not constrained}}
    %newOp = operation "builtin.unrealized_conversion_cast" -> (%type : !pdl.type)
  }
}

// -----

// Unused operation only necessary to ensure the func dialect is loaded.
func.func private @unusedOpToLoadFuncDialect()

pdl.pattern : benefit(1) {
  %op = operation "foo.op"
  rewrite %op {
    // expected-error@below {{op must have inferable or constrained result types when nested within `pdl.rewrite`}}
    // expected-note@below {{operation is created in a non-inferrable context, but 'func.constant' does not implement InferTypeOpInterface}}
    %newOp = operation "func.constant"
  }
}

// -----

pdl.pattern : benefit(1) {
  // expected-error@below {{expected a bindable user when defined in the matcher body of a `pdl.pattern`}}
  %unused = operation "foo.op"

  %op = operation "foo.op"
  rewrite %op with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  rewrite %root {
    // expected-error@below {{cannot specify a parent block when nested within a `pdl.rewrite`}}
    %inner = operation "test.inner" in %block
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.root"
  // expected-error@below {{expected a bindable user when defined in the matcher body of a `pdl.pattern`}}
  %other = operation "test.other"
  %region = pdl.region 0 of %other
  rewrite %root with "rewriter"
}

// -----

// An op placed in a block binds the op holding the block, but the pair must
// still be connected to the rest of the pattern.
// expected-error@below {{the operations must form a connected component}}
pdl.pattern : benefit(1) {
  %root = operation "test.root"
  // expected-note@below {{see a disconnected value / operation here}}
  %other = operation "test.other"
  %region = pdl.region 0 of %other
  %block = pdl.block 0 of %region
  %inner = operation "test.inner" in %block
  rewrite %root with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::PatternOp
//===----------------------------------------------------------------------===//

// expected-error@below {{expected body to terminate with `pdl.rewrite`}}
pdl.pattern : benefit(1) {
  // expected-note@below {{see terminator defined here}}
  "test.finish" () : () -> ()
}

// -----

// expected-error@below {{the pattern must contain at least one `pdl.operation`}}
pdl.pattern : benefit(1) {
  rewrite with "foo"
}

// -----
// expected-error@below {{expected only `pdl` operations within the pattern body}}
pdl.pattern : benefit(1) {
  // expected-note@below {{see non-`pdl` operation defined here}}
  "test.foo.other_op"() : () -> ()

  %root = operation "foo.op"
  rewrite %root with "foo"
}

// -----
// expected-error@below {{the operations must form a connected component}}
pdl.pattern : benefit(1) {
  %op1 = operation "foo.op"
  %op2 = operation "bar.op"
  // expected-note@below {{see a disconnected value / operation here}}
  %val = result 0 of %op2
  rewrite %op1 with "foo"(%val : !pdl.value)
}

// -----
// expected-error@below {{the operations must form a connected component}}
pdl.pattern : benefit(1) {
  %type = type
  %op1 = operation "foo.op" -> (%type : !pdl.type)
  %val = result 0 of %op1
  %op2 = operation "bar.op"(%val : !pdl.value)
  // expected-note@below {{see a disconnected value / operation here}}
  %op3 = operation "baz.op"
  rewrite {
    erase %op1
    erase %op2
    erase %op3
  }
}

// -----

// expected-error@below {{the operations must form a connected component}}
pdl.pattern : benefit(1) {
  %root = operation "test.root"
  // expected-note@below {{see a disconnected value / operation here}}
  %other = operation "test.other"
  %region = pdl.region 0 of %other
  %block = pdl.block 0 of %region
  %inner1 = operation "test.inner1" in %block
  %res = result 0 of %inner1
  %inner2 = operation "test.inner2"(%res : !pdl.value) in %block
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %type = type : i32
  %root = operation "foo.op" -> (%type : !pdl.type)
  rewrite %root {
    %newOp = operation "foo.op" -> (%type : !pdl.type)
    %newResult = result 0 of %newOp

    // expected-error@below {{expected no replacement values to be provided when the replacement operation is present}}
    "pdl.replace"(%root, %newOp, %newResult) {
      operandSegmentSizes = array<i32: 1, 1, 1>
    } : (!pdl.operation, !pdl.operation, !pdl.value) -> ()
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::RangeOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %operand = pdl.operand
  %resultType = pdl.type
  %root = pdl.operation "baz.op"(%operand : !pdl.value) -> (%resultType : !pdl.type)

  rewrite %root {
    // expected-error @below {{expected operand to have element type '!pdl.value', but got '!pdl.type'}}
    %range = pdl.range %operand, %resultType : !pdl.value, !pdl.type
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = pdl.operation "test.op"
  %region = pdl.region 0 of %root

  rewrite %root {
    // expected-error @below {{expected element of pdl.range to be one of [!pdl.attribute, !pdl.operation, !pdl.type, !pdl.value], but got '!pdl.region'}}
    %range = pdl.range %region : !pdl.region
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = pdl.operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region

  rewrite %root {
    // expected-error @below {{expected element of pdl.range to be one of [!pdl.attribute, !pdl.operation, !pdl.type, !pdl.value], but got '!pdl.block'}}
    %range = pdl.range %block : !pdl.block
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::ResultsOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %root = operation "foo.op"
  // expected-error@below {{expected `pdl.range<value>` result type when no index is specified, but got: '!pdl.value'}}
  %results = "pdl.results"(%root) : (!pdl.operation) -> !pdl.value
  rewrite %root with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::RewriteOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %op = operation "foo.op"

  // expected-error@below {{expected rewrite region to be non-empty if external name is not specified}}
  "pdl.rewrite"(%op) ({}) {
    operandSegmentSizes = array<i32: 1,0>
  } : (!pdl.operation) -> ()
}

// -----

pdl.pattern : benefit(1) {
  %op = operation "foo.op"

  // expected-error@below {{expected no external arguments when the rewrite is specified inline}}
  "pdl.rewrite"(%op, %op) ({
    ^bb1:
  }) {
    operandSegmentSizes = array<i32: 1, 1>
  }: (!pdl.operation, !pdl.operation) -> ()
}

// -----

pdl.pattern : benefit(1) {
  %op = operation "foo.op"

  // expected-error@below {{expected rewrite region to be empty when rewrite is external}}
  "pdl.rewrite"(%op) ({
    ^bb1:
  }) {
    name = "foo",
    operandSegmentSizes = array<i32: 1,0>
  } : (!pdl.operation) -> ()
}

// -----

//===----------------------------------------------------------------------===//
// pdl::TypeOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  // expected-error@below {{expected a bindable user when defined in the matcher body of a `pdl.pattern`}}
  %unused = type

  %op = operation "foo.op"
  rewrite %op with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::TypesOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  // expected-error@below {{expected a bindable user when defined in the matcher body of a `pdl.pattern`}}
  %unused = types

  %op = operation "foo.op"
  rewrite %op with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::BlockArgsOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  // expected-error@below {{expected `pdl.range<value>` result type when no index is specified, but got: '!pdl.value'}}
  %arg = "pdl.block_args"(%block) : (!pdl.block) -> !pdl.value
  %op = operation "foo.op"(%arg : !pdl.value)
  rewrite %op with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %types = pdl.types : [i32]
  // expected-error@below {{expected `pdl.range<value>` result type when a value type range constraint is specified, but got: '!pdl.value'}}
  %arg = pdl.block_args 0 of %block : %types -> !pdl.value
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region args(2)
  // expected-error@below {{index 2 is out of range for a block with exactly 2 argument(s)}}
  %arg = pdl.block_args 2 of %block -> !pdl.value
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region args(2)
  // expected-error@below {{index 3 is out of range for a block with exactly 2 argument(s)}}
  %args = pdl.block_args 3 of %block -> !pdl.range<value>
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  rewrite %root {
    // expected-error@below {{cannot be used within a `pdl.rewrite`}}
    // expected-note@below {{extract block arguments in the matcher}}
    %args = pdl.block_args of %block
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::BlockArgOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region args(1)
  // expected-error@below {{index 1 is out of range for a block with exactly 1 argument(s)}}
  %arg = pdl.block_arg 1 of %block
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  rewrite %root {
    // expected-error@below {{cannot be used within a `pdl.rewrite`}}
    // expected-note@below {{extract block arguments in the matcher}}
    %arg = pdl.block_arg 0 of %block
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::BlockOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  // expected-error@below {{expected an argument count when `at_least` is set}}
  %block = "pdl.block"(%region) <{index = 0 : i32, argCountAtLeast}> : (!pdl.region) -> !pdl.block
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  // expected-note@below {{see region defined here}}
  %region = pdl.region 0 of %root empty
  // expected-error@below {{cannot navigate into a region that is required to be empty}}
  %block = pdl.block 0 of %region
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  rewrite %root {
    // expected-error@below {{cannot be used within a `pdl.rewrite`}}
    // expected-note@below {{navigate blocks in the matcher}}
    %block = pdl.block 0 of %region
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::MoveBlockOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  rewrite %root {
    %other = apply_native_rewrite "getBlock"(%root : !pdl.operation) : !pdl.block
    // expected-error@below {{expected the source block to be defined in the matcher}}
    move_block %other before %block
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  rewrite %root {
    %other = apply_native_rewrite "getBlock"(%root : !pdl.operation) : !pdl.block
    // expected-error@below {{expected the destination block to be defined in the matcher}}
    move_block %block before %other
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::OperationOp (rewrite-only parts)
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  // expected-error@below {{can only specify a region count when nested within a `pdl.rewrite`}}
  %root = operation "test.op" regions(1)
  rewrite %root with "rewriter"
}

// -----

pdl.pattern : benefit(1) {
  %other = operation "test.other"
  // expected-error@below {{can only specify an insertion point when nested within a `pdl.rewrite`}}
  %root = operation "test.op" before %other
  rewrite %root with "rewriter"
}

// -----

//===----------------------------------------------------------------------===//
// pdl::RegionOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  rewrite %root {
    // expected-error@below {{within a `pdl.rewrite`, expected the parent to be a `pdl.operation` created in the rewrite}}
    // expected-note@below {{navigate regions of matched operations in the matcher}}
    %region = pdl.region 0 of %root
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  rewrite %root {
    %new = operation "test.new" regions(1)
    // expected-error@below {{index 1 is out of range for an operation created with 1 region(s)}}
    %region = pdl.region 1 of %new
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  rewrite %root {
    %new = operation "test.new"
    // expected-error@below {{index 0 is out of range for an operation created with 0 region(s)}}
    %region = pdl.region 0 of %new
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  rewrite %root {
    %new = operation "test.new" regions(1)
    // expected-error@below {{cannot require an empty region within a `pdl.rewrite`}}
    %region = pdl.region 0 of %new empty
  }
}

// -----

//===----------------------------------------------------------------------===//
// pdl::TakeRegionOp
//===----------------------------------------------------------------------===//

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  rewrite %root {
    %new = operation "test.new" regions(1)
    %newRegion = pdl.region 0 of %new
    // expected-error@below {{expected the source region to be defined in the matcher}}
    take_region %newRegion before %region
  }
}

// -----

pdl.pattern : benefit(1) {
  %root = operation "test.op"
  %region = pdl.region 0 of %root
  rewrite %root {
    %other = apply_native_rewrite "getRegion"(%root : !pdl.operation) : !pdl.region
    // expected-error@below {{expected the destination region to be defined in the matcher or to be a region of an operation created in the rewrite}}
    take_region %region before %other
  }
}
