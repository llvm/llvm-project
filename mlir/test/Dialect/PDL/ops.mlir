// RUN: mlir-opt -split-input-file %s | mlir-opt
// RUN: mlir-opt -split-input-file %s | FileCheck %s
// RUN: mlir-opt -split-input-file -mlir-print-op-generic -mlir-print-local-scope %s | FileCheck %s --check-prefix=CHECK-GENERIC

// -----

pdl.pattern @operations : benefit(1) {
  // Operation with attributes and results.
  %attribute = attribute
  %type = type
  %op0 = operation {"attr" = %attribute} -> (%type : !pdl.type)
  %op0_result = pdl.result 0 of %op0

  // Operation with input.
  %input = operand
  %root = operation(%op0_result, %input : !pdl.value, !pdl.value)
  rewrite %root with "rewriter"
}

// -----

pdl.pattern @rewrite_with_args : benefit(1) {
  %input = operand
  %root = operation(%input : !pdl.value)
  rewrite %root with "rewriter"(%input : !pdl.value)
}

// -----

pdl.pattern @rewrite_multi_root_optimal : benefit(2) {
  %input1 = operand
  %input2 = operand
  %type = type
  %op1 = operation(%input1 : !pdl.value) -> (%type : !pdl.type)
  %val1 = result 0 of %op1
  %root1 = operation(%val1 : !pdl.value)
  %op2 = operation(%input2 : !pdl.value) -> (%type : !pdl.type)
  %val2 = result 0 of %op2
  %root2 = operation(%val1, %val2 : !pdl.value, !pdl.value)
  rewrite with "rewriter"(%root1, %root2 : !pdl.operation, !pdl.operation)
}

// -----

pdl.pattern @rewrite_multi_root_forced : benefit(2) {
  %input1 = operand
  %input2 = operand
  %type = type
  %op1 = operation(%input1 : !pdl.value) -> (%type : !pdl.type)
  %val1 = result 0 of %op1
  %root1 = operation(%val1 : !pdl.value)
  %op2 = operation(%input2 : !pdl.value) -> (%type : !pdl.type)
  %val2 = result 0 of %op2
  %root2 = operation(%val1, %val2 : !pdl.value, !pdl.value)
  rewrite %root1 with "rewriter"(%root2 : !pdl.operation)
}

// -----

// Check that the result type of an operation within a rewrite can be inferred
// from a pdl.replace.
pdl.pattern @infer_type_from_operation_replace : benefit(1) {
  %type1 = type : i32
  %type2 = type
  %root = operation -> (%type1, %type2 : !pdl.type, !pdl.type)
  rewrite %root {
    %type3 = type
    %newOp = operation "foo.op" -> (%type1, %type3 : !pdl.type, !pdl.type)
    replace %root with %newOp
  }
}

// -----

// Check that the result type of an operation within a rewrite can be inferred
// from the result types of an operation within the match block.
pdl.pattern @infer_type_from_type_used_in_match : benefit(1) {
  %type1 = type : i32
  %type2 = type
  %root = operation -> (%type1, %type2 : !pdl.type, !pdl.type)
  rewrite %root {
    %newOp = operation "foo.op" -> (%type1, %type2 : !pdl.type, !pdl.type)
  }
}

// -----

// Check that the result type of an operation within a rewrite can be inferred
// from the result types of an operation within the match block.
pdl.pattern @infer_type_from_type_used_in_match : benefit(1) {
  %types = types
  %root = operation -> (%types : !pdl.range<type>)
  rewrite %root {
    %otherTypes = types : [i32, i64]
    %newOp = operation "foo.op" -> (%types, %otherTypes : !pdl.range<type>, !pdl.range<type>)
  }
}

// -----

// Check that the result type of an operation within a rewrite can be inferred
// from the type of an operand within the match block.
pdl.pattern @infer_type_from_type_used_in_match : benefit(1) {
  %type1 = type
  %type2 = type
  %operand1 = operand : %type1
  %operand2 = operand : %type2
  %root = operation (%operand1, %operand2 : !pdl.value, !pdl.value)
  rewrite %root {
    %newOp = operation "foo.op" -> (%type1, %type2 : !pdl.type, !pdl.type)
  }
}

// -----

// Check that the result type of an operation within a rewrite can be inferred
// from the types of operands within the match block.
pdl.pattern @infer_type_from_type_used_in_match : benefit(1) {
  %types = types
  %operands = operands : %types
  %root = operation (%operands : !pdl.range<value>)
  rewrite %root {
    %newOp = operation "foo.op" -> (%types : !pdl.range<type>)
  }
}

// -----

pdl.pattern @apply_rewrite_with_no_results : benefit(1) {
  %root = operation
  rewrite %root {
    apply_native_rewrite "NativeRewrite"(%root : !pdl.operation)
  }
}

// -----

pdl.pattern @apply_constraint_with_no_results : benefit(1) {
  %root = operation
  apply_native_constraint "NativeConstraint"(%root : !pdl.operation)
  rewrite %root with "rewriter"
}

// -----

pdl.pattern @apply_constraint_with_results : benefit(1) {
  %root = operation
  %attr = apply_native_constraint "NativeConstraint"(%root : !pdl.operation) : !pdl.attribute
  rewrite %root {
    apply_native_rewrite "NativeRewrite"(%attr : !pdl.attribute)
  }
}

// -----

pdl.pattern @attribute_with_dict : benefit(1) {
  %root = operation
  rewrite %root {
    %attr = attribute = {some_unit_attr} attributes {pdl.special_attribute}
    apply_native_rewrite "NativeRewrite"(%attr : !pdl.attribute)
  }
}

// -----

// Check that we don't treat the trailing location of a pdl.attribute as the
// attribute value.

pdl.pattern @attribute_with_loc : benefit(1) {
  // CHECK-GENERIC: "pdl.attribute"
  // CHECK-GENERIC-NOT: value = loc
  %attr = attribute loc("bar")

  %root = operation {"attribute" = %attr}
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @region
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[REGION:.*]] = region 0 of %[[OP]]
pdl.pattern @region : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @block
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[REGION:.*]] = region 0 of %[[OP]]
// CHECK: %[[BLOCK:.*]] = block 0 of %[[REGION]]{{$}}
// CHECK: %[[BLOCK_EMPTY:.*]] = block 1 of %[[REGION]] args(0)
// CHECK: %[[BLOCK_AT_LEAST:.*]] = block 2 of %[[REGION]] args(at_least 1)
pdl.pattern @block : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %blockEmpty = pdl.block 1 of %region args(0)
  %blockAtLeast = pdl.block 2 of %region args(at_least 1)
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @block_arg
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[REGION:.*]] = region 0 of %[[OP]]
// CHECK: %[[BLOCK:.*]] = block 0 of %[[REGION]]
// CHECK: %[[TYPE:.*]] = type : i32
// CHECK: %[[ARG0:.*]] = block_arg 0 of %[[BLOCK]]
// CHECK: %[[ARG1:.*]] = block_arg 1 of %[[BLOCK]] : %[[TYPE]]
pdl.pattern @block_arg : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %type = pdl.type : i32
  %arg0 = pdl.block_arg 0 of %block
  %arg1 = pdl.block_arg 1 of %block : %type
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @multi_region
// CHECK: %[[OP:.*]] = operation "test.op_with_two_regions"
// CHECK: %[[R0:.*]] = region 0 of %[[OP]]
// CHECK: %[[R1:.*]] = region 1 of %[[OP]]
pdl.pattern @multi_region : benefit(1) {
  %root = operation "test.op_with_two_regions"
  %region0 = pdl.region 0 of %root
  %region1 = pdl.region 1 of %root
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @deep_navigation
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[R:.*]] = region 0 of %[[OP]]
// CHECK: %[[B:.*]] = block 0 of %[[R]]
// CHECK: %[[A0:.*]] = block_arg 0 of %[[B]]
// CHECK: %[[A1:.*]] = block_arg 1 of %[[B]]
pdl.pattern @deep_navigation : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %arg0 = pdl.block_arg 0 of %block
  %arg1 = pdl.block_arg 1 of %block
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @block_args_range
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[REGION:.*]] = region 0 of %[[OP]]
// CHECK: %[[BLOCK:.*]] = block 0 of %[[REGION]]
// CHECK: %[[ARGS:.*]] = block_args 1 of %[[BLOCK]] -> !pdl.range<value>
pdl.pattern @block_args_range : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %rest = pdl.block_args 1 of %block -> !pdl.range<value>
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @block_args_all
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[REGION:.*]] = region 0 of %[[OP]]
// CHECK: %[[BLOCK:.*]] = block 0 of %[[REGION]]
// CHECK: %[[ARGS:.*]] = block_args of %[[BLOCK]]
pdl.pattern @block_args_all : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %allArgs = pdl.block_args of %block
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @block_args_scalar_and_typed
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[REGION:.*]] = region 0 of %[[OP]]
// CHECK: %[[BLOCK:.*]] = block 0 of %[[REGION]]
// CHECK: %[[TYPES:.*]] = types : [i32, i64]
// CHECK: %[[SCALAR:.*]] = block_args 1 of %[[BLOCK]] -> !pdl.value
// CHECK: %[[TYPED_SLICE:.*]] = block_args 1 of %[[BLOCK]] : %[[TYPES]] -> !pdl.range<value>
// CHECK: %[[TYPED_ALL:.*]] = block_args of %[[BLOCK]] : %[[TYPES]]
pdl.pattern @block_args_scalar_and_typed : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %types = pdl.types : [i32, i64]
  %scalar = pdl.block_args 1 of %block -> !pdl.value
  %typedSlice = pdl.block_args 1 of %block : %types -> !pdl.range<value>
  %typedAll = pdl.block_args of %block : %types
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @mixed_block_arg_and_args
// CHECK: %[[OP:.*]] = operation "test.op_with_region"
// CHECK: %[[REGION:.*]] = region 0 of %[[OP]]
// CHECK: %[[BLOCK:.*]] = block 0 of %[[REGION]]
// CHECK: %[[FIRST:.*]] = block_arg 0 of %[[BLOCK]]
// CHECK: %[[REST:.*]] = block_args 1 of %[[BLOCK]] -> !pdl.range<value>
pdl.pattern @mixed_block_arg_and_args : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %first = pdl.block_arg 0 of %block
  %rest = pdl.block_args 1 of %block -> !pdl.range<value>
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @take_region_and_move_block
// CHECK: take_region %[[R0:.*]] before %[[R1:.*]]
// CHECK: move_block %[[B0:.*]] before %[[B1:.*]]
pdl.pattern @take_region_and_move_block : benefit(1) {
  %root = operation "test.op_with_two_regions"
  %r0 = pdl.region 0 of %root
  %r1 = pdl.region 1 of %root
  %b0 = pdl.block 0 of %r0
  %b1 = pdl.block 0 of %r1
  rewrite %root {
    take_region %r0 before %r1
    move_block %b0 before %b1
  }
}

// -----

// CHECK-LABEL: pdl.pattern @empty_region
// CHECK: %[[OP:.*]] = operation "test.op_with_two_regions"
// CHECK: region 1 of %[[OP]] empty
pdl.pattern @empty_region : benefit(1) {
  %root = operation "test.op_with_two_regions"
  %else = pdl.region 1 of %root empty
  rewrite %root with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @operation_in_block
// CHECK: %[[BLOCK:.*]] = block 0 of
// CHECK: operation "test.inner" in %[[BLOCK]]
pdl.pattern @operation_in_block : benefit(1) {
  %root = operation "test.op_with_region"
  %region = pdl.region 0 of %root
  %block = pdl.block 0 of %region
  %inner = operation "test.inner" in %block
  rewrite %root with "rewriter"
}

// -----

// An op used only through a block that holds another op is bound by that op,
// even when the nested op is connected through its operands rather than users.
// CHECK-LABEL: pdl.pattern @operation_bound_by_nested_op
// CHECK: %[[GUARD:.*]] = operation "test.guard"
// CHECK: operation "test.use"
pdl.pattern @operation_bound_by_nested_op : benefit(1) {
  %loop = operation "test.loop"
  %lr = pdl.region 0 of %loop
  %lb = pdl.block 0 of %lr
  %iv = pdl.block_arg 0 of %lb
  %guard = operation "test.guard"
  %gr = pdl.region 0 of %guard
  %gb = pdl.block 0 of %gr
  %use = operation "test.use"(%iv : !pdl.value) in %gb
  rewrite %loop with "rewriter"
}

// -----

// CHECK-LABEL: pdl.pattern @create_with_regions_before_anchor
// CHECK: %[[ROOT:.*]] = operation "test.op_with_region"
// CHECK: %[[SRC:.*]] = region 0 of %[[ROOT]]
// CHECK: rewrite %[[ROOT]]
// CHECK:   %[[NEW:.*]] = operation "test.wrapper" regions(2) before %[[ROOT]]
// CHECK:   %[[DEST:.*]] = region 1 of %[[NEW]]
// CHECK:   take_region %[[SRC]] before %[[DEST]]
// CHECK-GENERIC: "pdl.operation"(%{{.*}}) <{attributeValueNames = [], opName = "test.wrapper", operandSegmentSizes = array<i32: 0, 0, 0, 0, 1>, regionCount = 2 : i32}>
pdl.pattern @create_with_regions_before_anchor : benefit(1) {
  %root = operation "test.op_with_region"
  %src = pdl.region 0 of %root
  rewrite %root {
    %new = operation "test.wrapper" regions(2) before %root
    %dest = pdl.region 1 of %new
    take_region %src before %dest
    erase %root
  }
}
