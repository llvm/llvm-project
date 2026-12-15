// RUN: mlir-opt -split-input-file -convert-pdl-to-pdl-interp %s | FileCheck %s

// CHECK-LABEL: module @empty_module
module @empty_module {
// CHECK: func @matcher(%{{.*}}: !pdl.operation)
// CHECK-NEXT: pdl_interp.finalize
}

// -----

// CHECK-LABEL: module @simple
module @simple {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:   pdl_interp.check_operation_name of %[[ROOT]] is "foo.op" -> ^bb2, ^bb1
  // CHECK: ^bb1:
  // CHECK:   pdl_interp.finalize
  // CHECK: ^bb2:
  // CHECK:   pdl_interp.check_operand_count of %[[ROOT]] is 0 -> ^bb3, ^bb1
  // CHECK: ^bb3:
  // CHECK:   pdl_interp.check_result_count of %[[ROOT]] is 0 -> ^bb4, ^bb1
  // CHECK: ^bb4:
  // CHECK:   pdl_interp.record_match @rewriters::@pdl_generated_rewriter
  // CHECK-SAME: benefit(1), loc([%[[ROOT]]]), root("foo.op") -> ^bb1

  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[REWRITE_ROOT:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.apply_rewrite "rewriter"(%[[REWRITE_ROOT]]
  // CHECK:     pdl_interp.finalize
  pdl.pattern : benefit(1) {
    %root = operation "foo.op"
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @attributes
module @attributes {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // Check the value of "attr".
  // CHECK-DAG:   %[[ATTR:.*]] = pdl_interp.get_attribute "attr" of %[[ROOT]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[ATTR]] : !pdl.attribute
  // CHECK-DAG:   pdl_interp.check_attribute %[[ATTR]] is 10 : i64

  // Check the type of "attr1".
  // CHECK-DAG:   %[[ATTR1:.*]] = pdl_interp.get_attribute "attr1" of %[[ROOT]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[ATTR1]] : !pdl.attribute
  // CHECK-DAG:   %[[ATTR1_TYPE:.*]] = pdl_interp.get_attribute_type of %[[ATTR1]]
  // CHECK-DAG:   pdl_interp.check_type %[[ATTR1_TYPE]] is i64
  pdl.pattern : benefit(1) {
    %type = type : i64
    %attr = attribute = 10 : i64
    %attr1 = attribute : %type
    %root = operation {"attr" = %attr, "attr1" = %attr1}
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @constraints
module @constraints {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG:   %[[INPUT:.*]] = pdl_interp.get_operand 0 of %[[ROOT]]
  // CHECK-DAG:   %[[INPUT1:.*]] = pdl_interp.get_operand 1 of %[[ROOT]]
  // CHECK-DAG:   %[[RESULT:.*]] = pdl_interp.get_result 0 of %[[ROOT]]
  // CHECK:       pdl_interp.apply_constraint "multi_constraint"(%[[INPUT]], %[[INPUT1]], %[[RESULT]]

  pdl.pattern : benefit(1) {
    %input0 = operand
    %input1 = operand
    %root = operation(%input0, %input1 : !pdl.value, !pdl.value)
    %result0 = result 0 of %root

    pdl.apply_native_constraint "multi_constraint"(%input0, %input1, %result0 : !pdl.value, !pdl.value, !pdl.value)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @constraint_with_result
module @constraint_with_result {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK: %[[ATTR:.*]] = pdl_interp.apply_constraint "check_op_and_get_attr_constr"(%[[ROOT]]
  // CHECK: pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[ROOT]], %[[ATTR]] : !pdl.operation, !pdl.attribute)
  pdl.pattern : benefit(1) {
    %root = operation
    %attr = pdl.apply_native_constraint "check_op_and_get_attr_constr"(%root : !pdl.operation) : !pdl.attribute
    rewrite %root with "rewriter"(%attr : !pdl.attribute)
  }
}

// -----

// CHECK-LABEL: module @constraint_with_unused_result
module @constraint_with_unused_result {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK: %[[ATTR:.*]] = pdl_interp.apply_constraint "check_op_and_get_attr_constr"(%[[ROOT]]
  // CHECK: pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[ROOT]] : !pdl.operation)
  pdl.pattern : benefit(1) {
    %root = operation
    %attr = pdl.apply_native_constraint "check_op_and_get_attr_constr"(%root : !pdl.operation) : !pdl.attribute
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @constraint_with_result_multiple
module @constraint_with_result_multiple {
  // check that native constraints work as expected even when multiple identical constraints are fused

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK: %[[ATTR:.*]] = pdl_interp.apply_constraint "check_op_and_get_attr_constr"(%[[ROOT]]
  // CHECK-NOT: pdl_interp.apply_constraint "check_op_and_get_attr_constr"
  // CHECK: pdl_interp.record_match @rewriters::@pdl_generated_rewriter_0(%[[ROOT]], %[[ATTR]]  : !pdl.operation, !pdl.attribute)
  // CHECK: pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[ROOT]], %[[ATTR]] : !pdl.operation, !pdl.attribute)
  pdl.pattern : benefit(1) {
    %root = operation
    %attr = pdl.apply_native_constraint "check_op_and_get_attr_constr"(%root : !pdl.operation) : !pdl.attribute
    rewrite %root with "rewriter"(%attr : !pdl.attribute)
  }
  pdl.pattern : benefit(1) {
    %root = operation
    %attr = pdl.apply_native_constraint "check_op_and_get_attr_constr"(%root : !pdl.operation) : !pdl.attribute
    rewrite %root with "rewriter"(%attr : !pdl.attribute)
  }
}

// -----

// CHECK-LABEL: module @constraint_with_result_in_sibling_branches
module @constraint_with_result_in_sibling_branches {
  // Check that when the same constraint is generated in sibling branches of the
  // matcher tree, each branch uses the result of its own apply_constraint.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK: pdl_interp.switch_operation_name of %[[ROOT]] to ["test.a", "test.b"](^[[A:.*]], ^[[B:.*]]) -> ^{{.*}}
  // CHECK: ^[[A]]:
  // CHECK: %[[ATTR_A:.*]] = pdl_interp.apply_constraint "get_attr"(%[[ROOT]]
  // CHECK: pdl_interp.record_match @rewriters::@rewrite_a(%[[ROOT]], %[[ATTR_A]] : !pdl.operation, !pdl.attribute)
  // CHECK: ^[[B]]:
  // CHECK: %[[ATTR_B:.*]] = pdl_interp.apply_constraint "get_attr"(%[[ROOT]]
  // CHECK: pdl_interp.record_match @rewriters::@rewrite_b(%[[ROOT]], %[[ATTR_B]] : !pdl.operation, !pdl.attribute)
  pdl.pattern @rewrite_a : benefit(1) {
    %root = operation "test.a"
    %attr = apply_native_constraint "get_attr"(%root : !pdl.operation) : !pdl.attribute
    rewrite %root with "rewriter"(%attr : !pdl.attribute)
  }
  pdl.pattern @rewrite_b : benefit(1) {
    %root = operation "test.b"
    %attr = apply_native_constraint "get_attr"(%root : !pdl.operation) : !pdl.attribute
    rewrite %root with "rewriter"(%attr : !pdl.attribute)
  }
}

// -----

// CHECK-LABEL: module @negated_constraint
module @negated_constraint {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK: pdl_interp.apply_constraint "constraint"(%[[ROOT]] : !pdl.operation) is_negated = true
  // CHECK: pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[ROOT]] : !pdl.operation)
  pdl.pattern : benefit(1) {
    %root = operation
    pdl.apply_native_constraint "constraint"(%root : !pdl.operation) is_negated = true
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @inputs
module @inputs {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG: pdl_interp.check_operand_count of %[[ROOT]] is 2

  // Get the input and check the type.
  // CHECK-DAG:   %[[INPUT:.*]] = pdl_interp.get_operand 0 of %[[ROOT]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[INPUT]] : !pdl.value
  // CHECK-DAG:   %[[INPUT_TYPE:.*]] = pdl_interp.get_value_type of %[[INPUT]]
  // CHECK-DAG:   pdl_interp.check_type %[[INPUT_TYPE]] is i64

  // Get the second operand and check that it is equal to the first.
  // CHECK-DAG:  %[[INPUT1:.*]] = pdl_interp.get_operand 1 of %[[ROOT]]
  // CHECK-DAG:  pdl_interp.are_equal %[[INPUT]], %[[INPUT1]] : !pdl.value
  pdl.pattern : benefit(1) {
    %type = type : i64
    %input = operand : %type
    %root = operation(%input, %input : !pdl.value, !pdl.value)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @variadic_inputs
module @variadic_inputs {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG: pdl_interp.check_operand_count of %[[ROOT]] is at_least 2

  // The first operand has a known index.
  // CHECK-DAG:   %[[INPUT:.*]] = pdl_interp.get_operand 0 of %[[ROOT]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[INPUT]] : !pdl.value

  // The second operand is a group of unknown size, with a type constraint.
  // CHECK-DAG:   %[[VAR_INPUTS:.*]] = pdl_interp.get_operands 1 of %[[ROOT]] : !pdl.range<value>
  // CHECK-DAG:   pdl_interp.is_not_null %[[VAR_INPUTS]] : !pdl.range<value>

  // CHECK-DAG:   %[[INPUT_TYPE:.*]] = pdl_interp.get_value_type of %[[VAR_INPUTS]] : !pdl.range<type>
  // CHECK-DAG:   pdl_interp.check_types %[[INPUT_TYPE]] are [i64]

  // The third operand is at an unknown offset due to operand 2, but is expected
  // to be of size 1.
  // CHECK-DAG:  %[[INPUT2:.*]] = pdl_interp.get_operands 2 of %[[ROOT]] : !pdl.value
  // CHECK-DAG:  pdl_interp.are_equal %[[INPUT2]], %[[INPUT]] : !pdl.value
  pdl.pattern : benefit(1) {
    %types = types : [i64]
    %inputs = operands : %types
    %input = operand
    %root = operation(%input, %inputs, %input : !pdl.value, !pdl.range<value>, !pdl.value)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @single_operand_range
module @single_operand_range {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)

  // Check that the operand range is treated as all of the operands of the
  // operation.
  // CHECK-DAG:   %[[RESULTS:.*]] = pdl_interp.get_operands of %[[ROOT]]
  // CHECK-DAG:   %[[RESULT_TYPES:.*]] = pdl_interp.get_value_type of %[[RESULTS]] : !pdl.range<type>
  // CHECK-DAG:   pdl_interp.check_types %[[RESULT_TYPES]] are [i64]

  // The operand count is unknown, so there is no need to check for it.
  // CHECK-NOT: pdl_interp.check_operand_count
  pdl.pattern : benefit(1) {
    %types = types : [i64]
    %operands = operands : %types
    %root = operation(%operands : !pdl.range<value>)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @results
module @results {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:   pdl_interp.check_result_count of %[[ROOT]] is 2

  // Get the result and check the type.
  // CHECK-DAG:   %[[RESULT:.*]] = pdl_interp.get_result 0 of %[[ROOT]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[RESULT]] : !pdl.value
  // CHECK-DAG:   %[[RESULT_TYPE:.*]] = pdl_interp.get_value_type of %[[RESULT]]
  // CHECK-DAG:   pdl_interp.check_type %[[RESULT_TYPE]] is i32

  // The second result doesn't have any constraints, so we don't generate an
  // access for it.
  // CHECK-NOT:   pdl_interp.get_result 1 of %[[ROOT]]
  pdl.pattern : benefit(1) {
    %type1 = type : i32
    %type2 = type
    %root = operation -> (%type1, %type2 : !pdl.type, !pdl.type)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @variadic_results
module @variadic_results {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG: pdl_interp.check_result_count of %[[ROOT]] is at_least 2

  // The first result has a known index.
  // CHECK-DAG:   %[[RESULT:.*]] = pdl_interp.get_result 0 of %[[ROOT]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[RESULT]] : !pdl.value

  // The second result is a group of unknown size, with a type constraint.
  // CHECK-DAG:   %[[VAR_RESULTS:.*]] = pdl_interp.get_results 1 of %[[ROOT]] : !pdl.range<value>
  // CHECK-DAG:   pdl_interp.is_not_null %[[VAR_RESULTS]] : !pdl.range<value>

  // CHECK-DAG:   %[[RESULT_TYPE:.*]] = pdl_interp.get_value_type of %[[VAR_RESULTS]] : !pdl.range<type>
  // CHECK-DAG:   pdl_interp.check_types %[[RESULT_TYPE]] are [i64]

  // The third result is at an unknown offset due to result 1, but is expected
  // to be of size 1.
  // CHECK-DAG:  %[[RESULT2:.*]] = pdl_interp.get_results 2 of %[[ROOT]] : !pdl.value
  // CHECK-DAG:   pdl_interp.is_not_null %[[RESULT2]] : !pdl.value
  pdl.pattern : benefit(1) {
    %types = types : [i64]
    %type = type
    %root = operation -> (%type, %types, %type : !pdl.type, !pdl.range<type>, !pdl.type)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @single_result_range
module @single_result_range {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)

  // Check that the result range is treated as all of the results of the
  // operation.
  // CHECK-DAG:   %[[RESULTS:.*]] = pdl_interp.get_results of %[[ROOT]]
  // CHECK-DAG:   %[[RESULT_TYPES:.*]] = pdl_interp.get_value_type of %[[RESULTS]] : !pdl.range<type>
  // CHECK-DAG:   pdl_interp.check_types %[[RESULT_TYPES]] are [i64]

  // The result count is unknown, so there is no need to check for it.
  // CHECK-NOT: pdl_interp.check_result_count
  pdl.pattern : benefit(1) {
    %types = types : [i64]
    %root = operation -> (%types : !pdl.range<type>)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @results_as_operands
module @results_as_operands {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)

  // Get the first result and check it matches the first operand.
  // CHECK-DAG:   %[[OPERAND_0:.*]] = pdl_interp.get_operand 0 of %[[ROOT]]
  // CHECK-DAG:   %[[DEF_OP_0:.*]] = pdl_interp.get_defining_op of %[[OPERAND_0]]
  // CHECK-DAG:   %[[RESULT_0:.*]] = pdl_interp.get_result 0 of %[[DEF_OP_0]]
  // CHECK-DAG:   pdl_interp.are_equal %[[RESULT_0]], %[[OPERAND_0]]

  // Get the second result and check it matches the second operand.
  // CHECK-DAG:   %[[OPERAND_1:.*]] = pdl_interp.get_operand 1 of %[[ROOT]]
  // CHECK-DAG:   %[[DEF_OP_1:.*]] = pdl_interp.get_defining_op of %[[OPERAND_1]]
  // CHECK-DAG:   %[[RESULT_1:.*]] = pdl_interp.get_result 1 of %[[DEF_OP_1]]
  // CHECK-DAG:   pdl_interp.are_equal %[[RESULT_1]], %[[OPERAND_1]]

  // Check that the parent operation of both results is the same.
  // CHECK-DAG:   pdl_interp.are_equal %[[DEF_OP_0]], %[[DEF_OP_1]]

  pdl.pattern : benefit(1) {
    %type1 = type : i32
    %type2 = type
    %inputOp = operation -> (%type1, %type2 : !pdl.type, !pdl.type)
    %result1 = result 0 of %inputOp
    %result2 = result 1 of %inputOp

    %root = operation(%result1, %result2 : !pdl.value, !pdl.value)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @single_result_range_as_operands
module @single_result_range_as_operands {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG:  %[[OPERANDS:.*]] = pdl_interp.get_operands of %[[ROOT]] : !pdl.range<value>
  // CHECK-DAG:  %[[OP:.*]] = pdl_interp.get_defining_op of %[[OPERANDS]] : !pdl.range<value>
  // CHECK-DAG:  pdl_interp.is_not_null %[[OP]]
  // CHECK-DAG:  %[[RESULTS:.*]] = pdl_interp.get_results of %[[OP]] : !pdl.range<value>
  // CHECK-DAG:  pdl_interp.are_equal %[[RESULTS]], %[[OPERANDS]] : !pdl.range<value>

  pdl.pattern : benefit(1) {
    %types = types
    %inputOp = operation -> (%types : !pdl.range<type>)
    %results = results of %inputOp

    %root = operation(%results : !pdl.range<value>)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @switch_single_result_type
module @switch_single_result_type {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:   %[[RESULT:.*]] = pdl_interp.get_result 0 of %[[ROOT]]
  // CHECK:   %[[RESULT_TYPE:.*]] = pdl_interp.get_value_type of %[[RESULT]]
  // CHECK:   pdl_interp.switch_type %[[RESULT_TYPE]] to [i32, i64]
  pdl.pattern : benefit(1) {
    %type = type : i32
    %root = operation -> (%type : !pdl.type)
    rewrite %root with "rewriter"
  }
  pdl.pattern : benefit(1) {
    %type = type : i64
    %root = operation -> (%type : !pdl.type)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @switch_result_types
module @switch_result_types {
  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:   %[[RESULTS:.*]] = pdl_interp.get_results of %[[ROOT]]
  // CHECK:   %[[RESULT_TYPES:.*]] = pdl_interp.get_value_type of %[[RESULTS]]
  // CHECK:   pdl_interp.switch_types %[[RESULT_TYPES]] to {{\[\[}}i32], [i64, i32]]
  pdl.pattern : benefit(1) {
    %types = types : [i32]
    %root = operation -> (%types : !pdl.range<type>)
    rewrite %root with "rewriter"
  }
  pdl.pattern : benefit(1) {
    %types = types : [i64, i32]
    %root = operation -> (%types : !pdl.range<type>)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @switch_operand_count_at_least
module @switch_operand_count_at_least {
  // Check that when there are multiple "at_least" checks, the failure branch
  // goes to the next one in increasing order.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK: pdl_interp.check_operand_count of %[[ROOT]] is at_least 1 -> ^[[PATTERN_1_NEXT_BLOCK:.*]],
  // CHECK: ^bb2:
  // CHECK-NEXT: pdl_interp.check_operand_count of %[[ROOT]] is at_least 2
  // CHECK: ^[[PATTERN_1_NEXT_BLOCK]]:
  // CHECK-NEXT: {{.*}} -> ^{{.*}}, ^bb2
  pdl.pattern : benefit(1) {
    %operand = operand
    %operands = operands
    %root = operation(%operand, %operands : !pdl.value, !pdl.range<value>)
    rewrite %root with "rewriter"
  }
  pdl.pattern : benefit(1) {
    %operand = operand
    %operand2 = operand
    %operands = operands
    %root = operation(%operand, %operand2, %operands : !pdl.value, !pdl.value, !pdl.range<value>)
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @switch_result_count_at_least
module @switch_result_count_at_least {
  // Check that when there are multiple "at_least" checks, the failure branch
  // goes to the next one in increasing order.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK: pdl_interp.check_result_count of %[[ROOT]] is at_least 1 -> ^[[PATTERN_1_NEXT_BLOCK:.*]],
  // CHECK: ^[[PATTERN_2_BLOCK:[a-zA-Z_0-9]*]]:
  // CHECK: pdl_interp.check_result_count of %[[ROOT]] is at_least 2
  // CHECK: ^[[PATTERN_1_NEXT_BLOCK]]:
  // CHECK-NEXT: pdl_interp.get_result
  // CHECK-NEXT: pdl_interp.is_not_null {{.*}} -> ^{{.*}}, ^[[PATTERN_2_BLOCK]]
  pdl.pattern : benefit(1) {
    %type = type
    %types = types
    %root = operation -> (%type, %types : !pdl.type, !pdl.range<type>)
    rewrite %root with "rewriter"
  }
  pdl.pattern : benefit(1) {
    %type = type
    %type2 = type
    %types = types
    %root = operation -> (%type, %type2, %types : !pdl.type, !pdl.type, !pdl.range<type>)
    rewrite %root with "rewriter"
  }
}


// -----

// CHECK-LABEL: module @predicate_ordering
module @predicate_ordering {
  // Check that the result is checked for null first, before applying the
  // constraint. The null check is prevalent in both patterns, so should be
  // prioritized first.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:   %[[RESULT:.*]] = pdl_interp.get_result 0 of %[[ROOT]]
  // CHECK-NEXT: pdl_interp.is_not_null %[[RESULT]]
  // CHECK:   %[[RESULT_TYPE:.*]] = pdl_interp.get_value_type of %[[RESULT]]
  // CHECK: pdl_interp.apply_constraint "typeConstraint"(%[[RESULT_TYPE]]

  pdl.pattern : benefit(1) {
    %resultType = type
    pdl.apply_native_constraint "typeConstraint"(%resultType : !pdl.type)
    %root = operation -> (%resultType : !pdl.type)
    rewrite %root with "rewriter"
  }

  pdl.pattern : benefit(1) {
    %resultType = type
    %apply = operation -> (%resultType : !pdl.type)
    rewrite %apply with "rewriter"
  }
}


// -----

// CHECK-LABEL: module @multi_root
module @multi_root {
  // Check the lowering of a simple two-root pattern.
  // This checks that we correctly generate the pdl_interp.choose_op operation
  // and tie the break between %root1 and %root2 in favor of %root1.

  // CHECK: func @matcher(%[[ROOT1:.*]]: !pdl.operation)
  // CHECK-DAG: %[[VAL1:.*]] = pdl_interp.get_operand 0 of %[[ROOT1]]
  // CHECK-DAG: %[[OP1:.*]] = pdl_interp.get_defining_op of %[[VAL1]]
  // CHECK-DAG: %[[OPS:.*]] = pdl_interp.get_users of %[[VAL1]] : !pdl.value
  // CHECK-DAG: pdl_interp.foreach %[[ROOT2:.*]] : !pdl.operation in %[[OPS]]
  // CHECK-DAG:   %[[OPERANDS:.*]] = pdl_interp.get_operand 0 of %[[ROOT2]]
  // CHECK-DAG:   pdl_interp.are_equal %[[OPERANDS]], %[[VAL1]] : !pdl.value -> ^{{.*}}, ^[[CONTINUE:.*]]
  // CHECK-DAG:   pdl_interp.continue
  // CHECK-DAG:   %[[VAL2:.*]] = pdl_interp.get_operand 1 of %[[ROOT2]]
  // CHECK-DAG:   %[[OP2:.*]] = pdl_interp.get_defining_op of %[[VAL2]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[OP1]] : !pdl.operation -> ^{{.*}}, ^[[CONTINUE]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[OP2]] : !pdl.operation
  // CHECK-DAG:   pdl_interp.is_not_null %[[VAL1]] : !pdl.value
  // CHECK-DAG:   pdl_interp.is_not_null %[[VAL2]] : !pdl.value
  // CHECK-DAG:   pdl_interp.is_not_null %[[ROOT2]] : !pdl.operation

  pdl.pattern @rewrite_multi_root : benefit(1) {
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
}


// -----

// CHECK-LABEL: module @overlapping_roots
module @overlapping_roots {
  // Check the lowering of a degenerate two-root pattern, where one root
  // is in the subtree rooted at another.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG: %[[VAL:.*]] = pdl_interp.get_operand 0 of %[[ROOT]]
  // CHECK-DAG: %[[OP:.*]] = pdl_interp.get_defining_op of %[[VAL]]
  // CHECK-DAG: %[[INPUT1:.*]] = pdl_interp.get_operand 0 of %[[OP]]
  // CHECK-DAG: %[[INPUT2:.*]] = pdl_interp.get_operand 1 of %[[OP]]
  // CHECK-DAG: pdl_interp.is_not_null %[[VAL]] : !pdl.value
  // CHECK-DAG: pdl_interp.is_not_null %[[OP]] : !pdl.operation
  // CHECK-DAG: pdl_interp.is_not_null %[[INPUT1]] : !pdl.value
  // CHECK-DAG: pdl_interp.is_not_null %[[INPUT2]] : !pdl.value

  pdl.pattern @rewrite_overlapping_roots : benefit(1) {
    %input1 = operand
    %input2 = operand
    %type = type
    %op = operation(%input1, %input2 : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    %val = result 0 of %op
    %root = operation(%val : !pdl.value)
    rewrite with "rewriter"(%root : !pdl.operation)
  }
}

// -----

// CHECK-LABEL: module @force_overlapped_root
module @force_overlapped_root {
  // Check the lowering of a degenerate two-root pattern, where one root
  // is in the subtree rooted at another, and we are forced to use this
  // root as the root of the search tree.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG: %[[VAL:.*]] = pdl_interp.get_result 0 of %[[ROOT]]
  // CHECK-DAG: pdl_interp.check_operand_count of %[[ROOT]] is 2
  // CHECK-DAG: pdl_interp.check_result_count of %[[ROOT]] is 1
  // CHECK-DAG: %[[INPUT2:.*]] = pdl_interp.get_operand 1 of %[[ROOT]]
  // CHECK-DAG: pdl_interp.is_not_null %[[INPUT2]] : !pdl.value
  // CHECK-DAG: %[[INPUT1:.*]] = pdl_interp.get_operand 0 of %[[ROOT]]
  // CHECK-DAG: pdl_interp.is_not_null %[[INPUT1]] : !pdl.value
  // CHECK-DAG: %[[OPS:.*]] = pdl_interp.get_users of %[[VAL]] : !pdl.value
  // CHECK-DAG: pdl_interp.foreach %[[OP:.*]] : !pdl.operation in %[[OPS]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[OP]] : !pdl.operation
  // CHECK-DAG:   pdl_interp.check_operand_count of %[[OP]] is 1

  pdl.pattern @rewrite_forced_overlapped_root : benefit(1) {
    %input1 = operand
    %input2 = operand
    %type = type
    %root = operation(%input1, %input2 : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    %val = result 0 of %root
    %op = operation(%val : !pdl.value)
    rewrite %root with "rewriter"(%op : !pdl.operation)
  }
}

// -----

// CHECK-LABEL: module @variadic_results_all
module @variadic_results_all {
  // Check the correct lowering when using all results of an operation
  // and passing it them as operands to another operation.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG: pdl_interp.check_operand_count of %[[ROOT]] is 0
  // CHECK-DAG: %[[VALS:.*]] = pdl_interp.get_results of %[[ROOT]] : !pdl.range<value>
  // CHECK-DAG: %[[VAL0:.*]] = pdl_interp.extract 0 of %[[VALS]]
  // CHECK-DAG: %[[OPS:.*]] = pdl_interp.get_users of %[[VAL0]] : !pdl.value
  // CHECK-DAG: pdl_interp.foreach %[[OP:.*]] : !pdl.operation in %[[OPS]]
  // CHECK-DAG:   %[[OPERANDS:.*]] = pdl_interp.get_operands of %[[OP]]
  // CHECK-DAG:    pdl_interp.are_equal %[[OPERANDS]], %[[VALS]] : !pdl.range<value> -> ^{{.*}}, ^[[CONTINUE:.*]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[OP]]
  // CHECK-DAG:   pdl_interp.check_result_count of %[[OP]] is 0
  pdl.pattern @variadic_results_all : benefit(1) {
    %types = types
    %root = operation -> (%types : !pdl.range<type>)
    %vals = results of %root
    %op = operation(%vals : !pdl.range<value>)
    rewrite %root with "rewriter"(%op : !pdl.operation)
  }
}

// -----

// CHECK-LABEL: module @variadic_results_at
module @variadic_results_at {
  // Check the correct lowering when using selected results of an operation
  // and passing it them as an operand to another operation.

  // CHECK: func @matcher(%[[ROOT1:.*]]: !pdl.operation)
  // CHECK-DAG: %[[VALS:.*]] = pdl_interp.get_operands 0 of %[[ROOT1]] : !pdl.range<value>
  // CHECK-DAG: %[[OP:.*]] = pdl_interp.get_defining_op of %[[VALS]] : !pdl.range<value>
  // CHECK-DAG: pdl_interp.is_not_null %[[OP]] : !pdl.operation
  // CHECK-DAG: pdl_interp.check_operand_count of %[[ROOT1]] is at_least 1
  // CHECK-DAG: pdl_interp.check_result_count of %[[ROOT1]] is 0
  // CHECK-DAG: %[[VAL:.*]] = pdl_interp.get_operands 1 of %[[ROOT1]] : !pdl.value
  // CHECK-DAG: pdl_interp.is_not_null %[[VAL]]
  // CHECK-DAG: pdl_interp.is_not_null %[[VALS]]
  // CHECK-DAG: %[[VAL0:.*]] = pdl_interp.extract 0 of %[[VALS]]
  // CHECK-DAG: %[[ROOTS2:.*]] = pdl_interp.get_users of %[[VAL0]] : !pdl.value
  // CHECK-DAG: pdl_interp.foreach %[[ROOT2:.*]] : !pdl.operation in %[[ROOTS2]] {
  // CHECK-DAG:   %[[OPERANDS:.*]] = pdl_interp.get_operands 1 of %[[ROOT2]]
  // CHECK-DAG:   pdl_interp.are_equal %[[OPERANDS]], %[[VALS]] : !pdl.range<value> -> ^{{.*}}, ^[[CONTINUE:.*]]
  // CHECK-DAG:   pdl_interp.is_not_null %[[ROOT2]]
  // CHECK-DAG:   pdl_interp.check_operand_count of %[[ROOT2]] is at_least 1
  // CHECK-DAG:   pdl_interp.check_result_count of %[[ROOT2]] is 0
  // CHECK-DAG:   pdl_interp.check_operand_count of %[[OP]] is 0
  // CHECK-DAG:   pdl_interp.check_result_count of %[[OP]] is at_least 1
  pdl.pattern @variadic_results_at : benefit(1) {
    %type = type
    %types = types
    %val = operand
    %op = operation -> (%types, %type : !pdl.range<type>, !pdl.type)
    %vals = results 0 of %op -> !pdl.range<value>
    %root1 = operation(%vals, %val : !pdl.range<value>, !pdl.value)
    %root2 = operation(%val, %vals : !pdl.value, !pdl.range<value>)
    rewrite with "rewriter"(%root1, %root2 : !pdl.operation, !pdl.operation)
  }
}

// -----

// CHECK-LABEL: module @attribute_literal
module @attribute_literal {
  // CHECK: func @matcher(%{{.*}}: !pdl.operation)
  // CHECK: %[[ATTR:.*]] = pdl_interp.create_attribute 10 : i64
  // CHECK: pdl_interp.apply_constraint "constraint"(%[[ATTR]] : !pdl.attribute)

  // Check the correct lowering of an attribute that hasn't been bound.
  pdl.pattern : benefit(1) {
    %attr = attribute = 10
    pdl.apply_native_constraint "constraint"(%attr: !pdl.attribute)

    %root = operation
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @type_literal
module @type_literal {
  // CHECK: func @matcher(%{{.*}}: !pdl.operation)
  // CHECK: %[[TYPE:.*]] = pdl_interp.create_type i32
  // CHECK: %[[TYPES:.*]] = pdl_interp.create_types [i32, i64]
  // CHECK: pdl_interp.apply_constraint "constraint"(%[[TYPE]], %[[TYPES]] : !pdl.type, !pdl.range<type>)

  // Check the correct lowering of a type that hasn't been bound.
  pdl.pattern : benefit(1) {
    %type = type : i32
    %types = types : [i32, i64]
    pdl.apply_native_constraint "constraint"(%type, %types: !pdl.type, !pdl.range<type>)

    %root = operation
    rewrite %root with "rewriter"
  }
}

// -----

// CHECK-LABEL: module @common_connector
module @common_connector {
  // Check the correct lowering when multiple roots are using the same
  // connector.

  // CHECK: func @matcher(%[[ROOTC:.*]]: !pdl.operation)
  // CHECK-DAG: %[[VAL2:.*]] = pdl_interp.get_operand 0 of %[[ROOTC]]
  // CHECK-DAG: %[[INTER:.*]] = pdl_interp.get_defining_op of %[[VAL2]] : !pdl.value
  // CHECK-DAG: pdl_interp.is_not_null %[[INTER]] : !pdl.operation -> ^bb2, ^bb1
  // CHECK-DAG: %[[VAL1:.*]] = pdl_interp.get_operand 0 of %[[INTER]]
  // CHECK-DAG: %[[OP:.*]] = pdl_interp.get_defining_op of %[[VAL1]] : !pdl.value
  // CHECK-DAG: pdl_interp.is_not_null %[[OP]]
  // CHECK-DAG: %[[VAL0:.*]] = pdl_interp.get_result 0 of %[[OP]]
  // CHECK-DAG: %[[ROOTS:.*]] = pdl_interp.get_users of %[[VAL0]] : !pdl.value
  // CHECK-DAG: pdl_interp.foreach %[[ROOTA:.*]] : !pdl.operation in %[[ROOTS]] {
  // CHECK-DAG:   pdl_interp.is_not_null %[[ROOTA]] : !pdl.operation -> ^{{.*}}, ^[[CONTA:.*]]
  // CHECK-DAG:   pdl_interp.continue
  // CHECK-DAG:   pdl_interp.foreach %[[ROOTB:.*]] : !pdl.operation in %[[ROOTS]] {
  // CHECK-DAG:     pdl_interp.is_not_null %[[ROOTB]] : !pdl.operation -> ^{{.*}}, ^[[CONTB:.*]]
  // CHECK-DAG:     %[[ROOTA_OP:.*]] = pdl_interp.get_operand 0 of %[[ROOTA]]
  // CHECK-DAG:     pdl_interp.are_equal %[[ROOTA_OP]], %[[VAL0]] : !pdl.value
  // CHECK-DAG:     %[[ROOTB_OP:.*]] = pdl_interp.get_operand 0 of %[[ROOTB]]
  // CHECK-DAG:     pdl_interp.are_equal %[[ROOTB_OP]], %[[VAL0]] : !pdl.value
  // CHECK-DAG:    } -> ^[[CONTA:.*]]
  pdl.pattern @common_connector : benefit(1) {
      %type = type
      %op = operation -> (%type, %type : !pdl.type, !pdl.type)
      %val0 = result 0 of %op
      %val1 = result 1 of %op
      %rootA = operation (%val0 : !pdl.value)
      %rootB = operation (%val0 : !pdl.value)
      %inter = operation (%val1 : !pdl.value) -> (%type : !pdl.type)
      %val2 = result 0 of %inter
      %rootC = operation (%val2 : !pdl.value)
      rewrite with "rewriter"(%rootA, %rootB, %rootC : !pdl.operation, !pdl.operation, !pdl.operation)
  }
}

// -----

// CHECK-LABEL: module @common_connector_range
module @common_connector_range {
  // Check the correct lowering when multiple roots are using the same
  // connector range.

  // CHECK: func @matcher(%[[ROOTC:.*]]: !pdl.operation)
  // CHECK-DAG: %[[VALS2:.*]] = pdl_interp.get_operands of %[[ROOTC]] : !pdl.range<value>
  // CHECK-DAG: %[[INTER:.*]] = pdl_interp.get_defining_op of %[[VALS2]] : !pdl.range<value>
  // CHECK-DAG: pdl_interp.is_not_null %[[INTER]] : !pdl.operation -> ^bb2, ^bb1
  // CHECK-DAG: %[[VALS1:.*]] = pdl_interp.get_operands of %[[INTER]] : !pdl.range<value>
  // CHECK-DAG: %[[OP:.*]] = pdl_interp.get_defining_op of %[[VALS1]] : !pdl.range<value>
  // CHECK-DAG: pdl_interp.is_not_null %[[OP]]
  // CHECK-DAG: %[[VALS0:.*]] = pdl_interp.get_results 0 of %[[OP]]
  // CHECK-DAG: %[[VAL0:.*]] = pdl_interp.extract 0 of %[[VALS0]] : !pdl.value
  // CHECK-DAG: %[[ROOTS:.*]] = pdl_interp.get_users of %[[VAL0]] : !pdl.value
  // CHECK-DAG: pdl_interp.foreach %[[ROOTA:.*]] : !pdl.operation in %[[ROOTS]] {
  // CHECK-DAG:   pdl_interp.is_not_null %[[ROOTA]] : !pdl.operation -> ^{{.*}}, ^[[CONTA:.*]]
  // CHECK-DAG:   pdl_interp.continue
  // CHECK-DAG:   pdl_interp.foreach %[[ROOTB:.*]] : !pdl.operation in %[[ROOTS]] {
  // CHECK-DAG:     pdl_interp.is_not_null %[[ROOTB]] : !pdl.operation -> ^{{.*}}, ^[[CONTB:.*]]
  // CHECK-DAG:     %[[ROOTA_OPS:.*]] = pdl_interp.get_operands of %[[ROOTA]]
  // CHECK-DAG:     pdl_interp.are_equal %[[ROOTA_OPS]], %[[VALS0]] : !pdl.range<value>
  // CHECK-DAG:     %[[ROOTB_OPS:.*]] = pdl_interp.get_operands of %[[ROOTB]]
  // CHECK-DAG:     pdl_interp.are_equal %[[ROOTB_OPS]], %[[VALS0]] : !pdl.range<value>
  // CHECK-DAG:    } -> ^[[CONTA:.*]]
  pdl.pattern @common_connector_range : benefit(1) {
    %types = types
    %op = operation -> (%types, %types : !pdl.range<type>, !pdl.range<type>)
    %vals0 = results 0 of %op -> !pdl.range<value>
    %vals1 = results 1 of %op -> !pdl.range<value>
    %rootA = operation (%vals0 : !pdl.range<value>)
    %rootB = operation (%vals0 : !pdl.range<value>)
    %inter = operation (%vals1 : !pdl.range<value>) -> (%types : !pdl.range<type>)
    %vals2 = results of %inter
    %rootC = operation (%vals2 : !pdl.range<value>)
    rewrite with "rewriter"(%rootA, %rootB, %rootC : !pdl.operation, !pdl.operation, !pdl.operation)
  }
}

// -----

// CHECK-LABEL: module @repeated_result_operand
module @repeated_result_operand {
  // Check that a result used for several operands requires those operands to
  // be the same value.

  // CHECK: func @matcher(%[[ROOT:.*]]: !pdl.operation)
  // CHECK-DAG: %[[OPERAND0:.*]] = pdl_interp.get_operand 0 of %[[ROOT]]
  // CHECK-DAG: %[[OPERAND1:.*]] = pdl_interp.get_operand 1 of %[[ROOT]]
  // CHECK-DAG: pdl_interp.are_equal %[[OPERAND0]], %[[OPERAND1]] : !pdl.value
  pdl.pattern : benefit(1) {
    %types = types
    %def = operation "test.def" -> (%types : !pdl.range<type>)
    %result = result 0 of %def
    %root = operation "test.add"(%result, %result : !pdl.value, !pdl.value)
    rewrite %root with "rewriter"
  }
}
// -----

// Test that navigating to a region, block, or block argument only requires it
// to exist. Block argument counts are not inferred from the extracted
// arguments.
// CHECK-LABEL: module @region_navigation
// CHECK: pdl_interp.func @matcher
// CHECK: pdl_interp.check_operation_name of %{{.*}} is "test.op_with_region"
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[R]] : !pdl.region
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: %[[A1:.*]] = pdl_interp.get_block_argument 1 of %[[B]]
// CHECK: pdl_interp.is_not_null %[[A1]] : !pdl.value
// CHECK: %[[REST:.*]] = pdl_interp.get_block_arguments 2 of %[[B]] : !pdl.range<value>
// CHECK: pdl_interp.is_not_null %[[REST]] : !pdl.range<value>
// CHECK-NOT: pdl_interp.check_block_arg_count
// CHECK: pdl_interp.record_match
module @region_navigation {
  pdl.pattern : benefit(1) {
    %root = operation "test.op_with_region"
    %region = pdl.region 0 of %root
    %block = pdl.block 0 of %region
    %arg1 = pdl.block_arg 1 of %block
    %rest = pdl.block_args 2 of %block -> !pdl.range<value>
    rewrite %root with "rewriter"(%arg1, %rest : !pdl.value, !pdl.range<value>)
  }
}

// -----

// Test multi-region navigation.
// CHECK-LABEL: module @multi_region_navigation
// CHECK: pdl_interp.func @matcher
// CHECK: pdl_interp.check_operation_name of %{{.*}} is "test.op_with_two_regions"
// CHECK: %[[R0:.*]] = pdl_interp.get_region 0 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[R0]] : !pdl.region
// CHECK: %[[R1:.*]] = pdl_interp.get_region 1 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[R1]] : !pdl.region
module @multi_region_navigation {
  pdl.pattern : benefit(1) {
    %root = operation "test.op_with_two_regions"
    %region0 = pdl.region 0 of %root
    %region1 = pdl.region 1 of %root
    %block0 = pdl.block 0 of %region0
    %block1 = pdl.block 0 of %region1
    rewrite %root with "rewriter"
  }
}

// -----

// Test that the block argument count comes from `pdl.block`.
// CHECK-LABEL: module @block_arg_count_from_block
// CHECK: pdl_interp.func @matcher
// CHECK: %[[B0:.*]] = pdl_interp.get_block 0 of %{{.*}}
// CHECK: pdl_interp.check_block_arg_count of %[[B0]] is 2
// CHECK: %[[B1:.*]] = pdl_interp.get_block 0 of %{{.*}}
// CHECK: pdl_interp.check_block_arg_count of %[[B1]] is at_least 1
// CHECK: %[[B2:.*]] = pdl_interp.get_block 0 of %{{.*}}
// CHECK: pdl_interp.check_block_arg_count of %[[B2]] is 0
module @block_arg_count_from_block {
  pdl.pattern @Exact : benefit(1) {
    %root = operation "test.exact"
    %region = pdl.region 0 of %root
    %block = pdl.block 0 of %region args(2)
    rewrite %root with "rewriter"
  }
  pdl.pattern @AtLeast : benefit(1) {
    %root = operation "test.at_least"
    %region = pdl.region 0 of %root
    %block = pdl.block 0 of %region args(at_least 1)
    rewrite %root with "rewriter"
  }
  pdl.pattern @Zero : benefit(1) {
    %root = operation "test.zero"
    %region = pdl.region 0 of %root
    %block = pdl.block 0 of %region args(0)
    rewrite %root with "rewriter"
  }
}

// -----

// Test that two `pdl.block` values for the same block navigate to it once
// and merge their argument counts.
// CHECK-LABEL: module @duplicate_block_values
// CHECK: pdl_interp.func @matcher
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %{{.*}}
// CHECK-NEXT: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK-NOT: pdl_interp.get_block 0
// CHECK-NOT: pdl_interp.is_not_null %[[B]] :
// CHECK: pdl_interp.check_block_arg_count of %[[B]] is at_least 2
// CHECK-NOT: pdl_interp.check_block_arg_count
// CHECK: pdl_interp.get_block_argument 0 of %[[B]]
// CHECK-NOT: pdl_interp.get_block 0
// CHECK: pdl_interp.get_block_argument 1 of %[[B]]
// CHECK-NOT: pdl_interp.get_block 0
// CHECK: pdl_interp.record_match
module @duplicate_block_values {
  pdl.pattern : benefit(1) {
    %root = operation "test.op"
    %r = pdl.region 0 of %root
    %b1 = pdl.block 0 of %r args(at_least 1)
    %b2 = pdl.block 0 of %r args(at_least 2)
    %a0 = pdl.block_arg 0 of %b1
    %a1 = pdl.block_arg 1 of %b2
    rewrite %root with "rewriter"(%a0, %a1 : !pdl.value, !pdl.value)
  }
}

// -----

// Test that contradicting exact counts for the same block never match.
// CHECK-LABEL: module @conflicting_block_values
// CHECK: pdl_interp.func @matcher
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %{{.*}}
// CHECK: pdl_interp.check_block_arg_count of %[[B]] is at_least 2
// CHECK: pdl_interp.check_block_arg_count of %[[B]] is 1
module @conflicting_block_values {
  pdl.pattern : benefit(1) {
    %root = operation "test.op"
    %r = pdl.region 0 of %root
    %b1 = pdl.block 0 of %r args(1)
    %b2 = pdl.block 0 of %r args(2)
    rewrite %root with "rewriter"
  }
}

// -----

// Test that `empty` requires the region to have no blocks.
// CHECK-LABEL: module @region_empty
// CHECK: pdl_interp.func @matcher
// CHECK: %[[THEN:.*]] = pdl_interp.get_region 0 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[THEN]] : !pdl.region
// CHECK: %[[ELSE:.*]] = pdl_interp.get_region 1 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[ELSE]] : !pdl.region
// CHECK: pdl_interp.check_block_count of %[[ELSE]] is 0
// CHECK: pdl_interp.get_block 0 of %[[THEN]]
// CHECK-NOT: pdl_interp.check_block_count
module @region_empty {
  pdl.pattern : benefit(1) {
    %root = operation "test.if"
    %then = pdl.region 0 of %root
    %else = pdl.region 1 of %root empty
    %b = pdl.block 0 of %then
    rewrite %root with "rewriter"
  }
}

// -----

// Test navigating to a block other than the entry block.
// CHECK-LABEL: module @block_other_than_entry
// CHECK: pdl_interp.func @matcher
// CHECK: %[[B:.*]] = pdl_interp.get_block 1 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: pdl_interp.get_block_ops of %[[B]]
module @block_other_than_entry {
  pdl.pattern : benefit(1) {
    %root = operation "test.op"
    %r = pdl.region 0 of %root
    %b = pdl.block 1 of %r
    %inner = operation "test.inner" in %b
    rewrite %root with "rewriter"(%inner : !pdl.operation)
  }
}

// -----

// Test inner operation matching via parentBlock: outer op name and non-null
// region/block checks run before get_block_ops + foreach, and no redundant
// check_parent_block is emitted.
// CHECK-LABEL: module @inner_op_matching
// CHECK: pdl_interp.func @matcher
// CHECK: pdl_interp.check_operation_name of %{{.*}} is "test.outer"
// CHECK: pdl_interp.get_region 0 of %{{.*}}
// CHECK: pdl_interp.is_not_null
// CHECK: pdl_interp.get_block 0 of %{{.*}}
// CHECK: pdl_interp.is_not_null
// CHECK: pdl_interp.get_block_ops
// CHECK: pdl_interp.foreach
// CHECK:   pdl_interp.check_operation_name of %{{.*}} is "test.inner"
// CHECK-NOT: pdl_interp.check_parent_block
module @inner_op_matching {
  pdl.pattern : benefit(1) {
    %root = operation "test.outer"
    %region = pdl.region 0 of %root
    %block = pdl.block 0 of %region
    %inner = operation "test.inner" in %block
    rewrite %root with "rewriter"
  }
}

// -----

// Test predicate tree fusion: two patterns sharing structural prefix
// should emit get_block_ops and foreach only once, with a switch on
// the inner operation name.
// CHECK-LABEL: module @structural_fusion
// CHECK: pdl_interp.func @matcher
// CHECK: pdl_interp.check_operation_name of %{{.*}} is "test.outer"
// CHECK: pdl_interp.get_region 0 of %{{.*}}
// CHECK: pdl_interp.get_block 0 of %{{.*}}
// CHECK: pdl_interp.get_block_ops
// CHECK: pdl_interp.foreach
// CHECK:   pdl_interp.switch_operation_name of %{{.*}} to ["test.inner_a", "test.inner_b"]
module @structural_fusion {
  pdl.pattern @A : benefit(1) {
    %root = operation "test.outer"
    %region = pdl.region 0 of %root
    %block = pdl.block 0 of %region
    %inner = operation "test.inner_a" in %block
    rewrite %root with "rewriter_a"
  }
  pdl.pattern @B : benefit(1) {
    %root = operation "test.outer"
    %region = pdl.region 0 of %root
    %block = pdl.block 0 of %region
    %inner = operation "test.inner_b" in %block
    rewrite %root with "rewriter_b"
  }
}

// -----

// Test SwitchNode lowering for exact BlockArgCountQuestion across two patterns:
// a chain of exact checks, where a pattern failing after its count check
// matched continues at the failure block instead of checking the other count.
// CHECK-LABEL: module @block_arg_count_switch
// CHECK: pdl_interp.func @matcher
// CHECK: ^[[FAIL:bb[0-9]+]]:
// CHECK: pdl_interp.check_block_arg_count of %[[B:.*]] is 1 -> ^[[ONE:bb[0-9]+]], ^[[NEXT:bb[0-9]+]]
// CHECK: ^[[NEXT]]:
// CHECK: pdl_interp.check_block_arg_count of %[[B]] is 2 -> ^{{.*}}, ^[[FAIL]]
// CHECK: ^[[ONE]]:
// CHECK: pdl_interp.foreach %{{.*}} : !pdl.operation in %{{.*}} {
// CHECK:   pdl_interp.check_operation_name of %{{.*}} is "test.one"
// CHECK: } -> ^[[FAIL]]
module @block_arg_count_switch {
  pdl.pattern @OneArg : benefit(1) {
    %root = operation "test.loop"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r args(1)
    %inner = operation "test.one" in %b
    rewrite %root with "rewriter_1"
  }
  pdl.pattern @TwoArgs : benefit(1) {
    %root = operation "test.loop"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r args(2)
    %inner = operation "test.two" in %b
    rewrite %root with "rewriter_2"
  }
}

// -----

// Test SwitchNode lowering for at-least block argument counts across patterns:
// the lowest count is checked first, and a pattern failing after its check
// continues with the next higher count.
// CHECK-LABEL: module @block_arg_count_at_least_switch
// CHECK: pdl_interp.func @matcher
// CHECK: ^[[FAIL:bb[0-9]+]]:
// CHECK: pdl_interp.check_block_arg_count of %[[B:.*]] is at_least 1 -> ^[[A:bb[0-9]+]], ^[[FAIL]]
// CHECK: ^[[THREE:bb[0-9]+]]:
// CHECK: pdl_interp.check_block_arg_count of %[[B]] is at_least 3 -> ^{{.*}}, ^[[FAIL]]
// CHECK: %[[REST2:.*]] = pdl_interp.get_block_arguments 2 of %[[B]] : !pdl.range<value>
// CHECK: %[[TYS:.*]] = pdl_interp.get_value_type of %[[REST2]] : !pdl.range<type>
// CHECK: pdl_interp.check_types %[[TYS]] are [i32]
// CHECK: pdl_interp.record_match @rewriters::@B
// CHECK: ^[[A]]:
// CHECK: %[[REST1:.*]] = pdl_interp.get_block_arguments 1 of %[[B]] : !pdl.range<value>
// CHECK: pdl_interp.is_not_null %[[REST1]] : !pdl.range<value> -> ^{{.*}}, ^[[THREE]]
// CHECK: pdl_interp.record_match @rewriters::@A({{.*}}) : benefit(1), {{.*}} -> ^[[THREE]]
module @block_arg_count_at_least_switch {
  pdl.pattern @A : benefit(1) {
    %root = operation "test.loop"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r args(at_least 1)
    %rest = pdl.block_args 1 of %b -> !pdl.range<value>
    rewrite %root with "ra"(%rest : !pdl.range<value>)
  }
  pdl.pattern @B : benefit(1) {
    %root = operation "test.loop"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r args(at_least 3)
    %tys = types : [i32]
    %rest = pdl.block_args 2 of %b : %tys -> !pdl.range<value>
    rewrite %root with "rb"(%rest : !pdl.range<value>)
  }
}

// -----

// Test upward structural traversal when the inner operation is the root.
// CHECK-LABEL: module @inner_op_as_root
// CHECK: pdl_interp.func @matcher(%[[INNER:.*]]: !pdl.operation)
// CHECK: pdl_interp.check_operation_name of %[[INNER]] is "test.inner"
// CHECK: %[[OUTER:.*]] = pdl_interp.get_parent_op of %[[INNER]]
// CHECK: pdl_interp.is_not_null %[[OUTER]] : !pdl.operation
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %[[OUTER]]
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.check_parent_block of %[[INNER]] is %[[B]]
module @inner_op_as_root {
  pdl.pattern : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %inner = operation "test.inner" in %b
    rewrite %inner with "rewriter"
  }
}

// -----

// Test two inner roots in the same block, where neither the enclosing
// operation nor its user is the root: the enclosing operation is reached
// upward from the root, and the sibling by iterating over the block.
// CHECK-LABEL: module @sibling_inner_roots
// CHECK: pdl_interp.func @matcher(%[[I1:.*]]: !pdl.operation)
// CHECK: pdl_interp.check_operation_name of %[[I1]] is "test.inner1"
// CHECK: %[[OUTER:.*]] = pdl_interp.get_parent_op of %[[I1]]
// CHECK: pdl_interp.check_operation_name of %[[OUTER]] is "test.outer"
// CHECK: %[[RES:.*]] = pdl_interp.get_result 0 of %[[OUTER]]
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %[[OUTER]]
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.check_parent_block of %[[I1]] is %[[B]]
// CHECK: %[[OPS:.*]] = pdl_interp.get_block_ops of %[[B]]
// CHECK: pdl_interp.foreach %[[I2:.*]] : !pdl.operation in %[[OPS]] {
// CHECK:   %[[USERS:.*]] = pdl_interp.get_users of %[[RES]] : !pdl.value
// CHECK:   pdl_interp.foreach %[[USER:.*]] : !pdl.operation in %[[USERS]] {
// CHECK:     pdl_interp.check_operation_name of %[[I2]] is "test.inner2"
// CHECK:     pdl_interp.check_operation_name of %[[USER]] is "test.user"
// CHECK-NOT:   pdl_interp.check_parent_block
// CHECK:     pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[I1]], %[[I2]], %[[USER]] : !pdl.operation, !pdl.operation, !pdl.operation)
module @sibling_inner_roots {
  pdl.pattern : benefit(1) {
    %ty = type
    %outer = operation "test.outer" -> (%ty : !pdl.type)
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %i1 = operation "test.inner1" in %b
    %i2 = operation "test.inner2" in %b
    %res = result 0 of %outer
    %user = operation "test.user"(%res : !pdl.value)
    rewrite %i1 with "rewriter"(%i2, %user : !pdl.operation, !pdl.operation)
  }
}

// -----

// Test that a single range of all operands is matched on an operation reached
// by iterating over a block.
// CHECK-LABEL: module @range_operands_inner
// CHECK: pdl_interp.func @matcher
// CHECK: pdl_interp.foreach %[[INNER:.*]] : !pdl.operation in %{{.*}} {
// CHECK:   pdl_interp.check_operation_name of %[[INNER]] is "test.inner"
// CHECK:   %[[ARGS:.*]] = pdl_interp.get_operands of %[[INNER]] : !pdl.range<value>
// CHECK:   %[[TYS:.*]] = pdl_interp.get_value_type of %[[ARGS]] : !pdl.range<type>
// CHECK:   pdl_interp.check_types %[[TYS]] are [i32, i32]
// CHECK:   pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%{{.*}}, %[[ARGS]] : !pdl.operation, !pdl.range<value>)
module @range_operands_inner {
  pdl.pattern : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %tys = types : [i32, i32]
    %args = operands : %tys
    %inner = operation "test.inner"(%args : !pdl.range<value>) in %b
    rewrite %outer with "rewriter"(%args : !pdl.range<value>)
  }
}

// -----

// Test that a single range of all operands is matched on an operation reached
// upward from an operation inside it.
// CHECK-LABEL: module @range_operands_outer
// CHECK: pdl_interp.func @matcher(%[[INNER:.*]]: !pdl.operation)
// CHECK: %[[OUTER:.*]] = pdl_interp.get_parent_op of %[[INNER]]
// CHECK: %[[ARGS:.*]] = pdl_interp.get_operands of %[[OUTER]] : !pdl.range<value>
// CHECK: %[[TYS:.*]] = pdl_interp.get_value_type of %[[ARGS]] : !pdl.range<type>
// CHECK: pdl_interp.check_types %[[TYS]] are [i32, i32]
// CHECK: pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[INNER]], %[[ARGS]] : !pdl.operation, !pdl.range<value>)
module @range_operands_outer {
  pdl.pattern : benefit(1) {
    %tys = types : [i32, i32]
    %args = operands : %tys
    %outer = operation "test.outer"(%args : !pdl.range<value>)
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %inner = operation "test.inner" in %b
    rewrite %inner with "rewriter"(%args : !pdl.range<value>)
  }
}

// -----

// Test upward structural traversal across two levels of nesting.
// CHECK-LABEL: module @nested_two_levels_up
// CHECK: pdl_interp.func @matcher(%[[I:.*]]: !pdl.operation)
// CHECK: %[[M:.*]] = pdl_interp.get_parent_op of %[[I]]
// CHECK: pdl_interp.check_operation_name of %[[M]] is "test.mid"
// CHECK: %[[RM:.*]] = pdl_interp.get_region 0 of %[[M]]
// CHECK: %[[BM:.*]] = pdl_interp.get_block 0 of %[[RM]]
// CHECK: pdl_interp.check_parent_block of %[[I]] is %[[BM]]
// CHECK: %[[O:.*]] = pdl_interp.get_parent_op of %[[M]]
// CHECK: pdl_interp.check_operation_name of %[[O]] is "test.outer"
// CHECK: %[[RO:.*]] = pdl_interp.get_region 0 of %[[O]]
// CHECK: %[[BO:.*]] = pdl_interp.get_block 0 of %[[RO]]
// CHECK: pdl_interp.check_parent_block of %[[M]] is %[[BO]]
// CHECK: pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[I]], %[[O]] : !pdl.operation, !pdl.operation)
module @nested_two_levels_up {
  pdl.pattern : benefit(1) {
    %o = operation "test.outer"
    %ro = pdl.region 0 of %o
    %bo = pdl.block 0 of %ro
    %m = operation "test.mid" in %bo
    %rm = pdl.region 0 of %m
    %bm = pdl.block 0 of %rm
    %i = operation "test.inner" in %bm
    rewrite %i with "rewriter"(%o : !pdl.operation)
  }
}

// -----

// Test downward structural traversal across two levels of nesting.
// CHECK-LABEL: module @nested_two_levels_down
// CHECK: pdl_interp.func @matcher(%[[O:.*]]: !pdl.operation)
// CHECK: %[[RO:.*]] = pdl_interp.get_region 0 of %[[O]]
// CHECK: %[[BO:.*]] = pdl_interp.get_block 0 of %[[RO]]
// CHECK: %[[OPS_O:.*]] = pdl_interp.get_block_ops of %[[BO]]
// CHECK: pdl_interp.foreach %[[M:.*]] : !pdl.operation in %[[OPS_O]] {
// CHECK:   pdl_interp.check_operation_name of %[[M]] is "test.mid"
// CHECK:   %[[RM:.*]] = pdl_interp.get_region 0 of %[[M]]
// CHECK:   %[[BM:.*]] = pdl_interp.get_block 0 of %[[RM]]
// CHECK:   %[[OPS_M:.*]] = pdl_interp.get_block_ops of %[[BM]]
// CHECK:   pdl_interp.foreach %[[I:.*]] : !pdl.operation in %[[OPS_M]] {
// CHECK:     pdl_interp.check_operation_name of %[[I]] is "test.inner"
// CHECK:     pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[O]], %[[I]] : !pdl.operation, !pdl.operation)
module @nested_two_levels_down {
  pdl.pattern : benefit(1) {
    %o = operation "test.outer"
    %ro = pdl.region 0 of %o
    %bo = pdl.block 0 of %ro
    %m = operation "test.mid" in %bo
    %rm = pdl.region 0 of %m
    %bm = pdl.block 0 of %rm
    %i = operation "test.inner" in %bm
    rewrite %o with "rewriter"(%i : !pdl.operation)
  }
}

// -----

// Test merging a pattern rooted at the outer operation with one rooted at the
// inner operation.
// CHECK-LABEL: module @merge_outer_and_inner_rooted
// CHECK: pdl_interp.func @matcher(%[[ROOT:.*]]: !pdl.operation)
// CHECK: pdl_interp.switch_operation_name of %[[ROOT]] to ["test.outer", "test.inner"](^[[OUTER:bb[0-9]+]], ^[[INNER:bb[0-9]+]]) -> ^{{.*}}
// CHECK: ^[[OUTER]]:
// CHECK: %[[OPS:.*]] = pdl_interp.get_block_ops of %{{.*}}
// CHECK: pdl_interp.foreach %{{.*}} : !pdl.operation in %[[OPS]] {
// CHECK:   pdl_interp.record_match @rewriters::@Outer
// CHECK: ^[[INNER]]:
// CHECK: %[[PARENT:.*]] = pdl_interp.get_parent_op of %[[ROOT]]
// CHECK: pdl_interp.check_operation_name of %[[PARENT]] is "test.outer"
// CHECK: pdl_interp.check_parent_block of %[[ROOT]] is %{{.*}}
// CHECK: pdl_interp.record_match @rewriters::@Inner
module @merge_outer_and_inner_rooted {
  pdl.pattern @Outer : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %inner = operation "test.inner" in %b
    rewrite %outer with "rewriter_outer"
  }
  pdl.pattern @Inner : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %inner = operation "test.inner" in %b
    rewrite %inner with "rewriter_inner"
  }
}

// -----

// Test that the parent block check is anchored on the operation when it is
// deeper than the block: it is emitted after the checks of both.
// CHECK-LABEL: module @parent_block_anchored_on_op
// CHECK: pdl_interp.func @matcher
// CHECK: %[[Y:.*]] = pdl_interp.get_defining_op of %{{.*}} : !pdl.value
// CHECK: %[[M:.*]] = pdl_interp.get_defining_op of %{{.*}} : !pdl.value
// CHECK: %[[I:.*]] = pdl_interp.get_defining_op of %{{.*}} : !pdl.value
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %[[Y]]
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: pdl_interp.check_operation_name of %[[I]] is "test.i"
// CHECK: pdl_interp.check_parent_block of %[[I]] is %[[B]]
module @parent_block_anchored_on_op {
  pdl.pattern : benefit(1) {
    %ty = type
    %y = operation "test.y" -> (%ty : !pdl.type)
    %r = pdl.region 0 of %y
    %b = pdl.block 0 of %r
    %i = operation "test.i" -> (%ty : !pdl.type) in %b
    %ires = result 0 of %i
    %m = operation "test.m"(%ires : !pdl.value) -> (%ty : !pdl.type)
    %yres = result 0 of %y
    %mres = result 0 of %m
    %root = operation "test.root"(%yres, %mres : !pdl.value, !pdl.value)
    rewrite %root with "rewriter"
  }
}

// -----

// Test block argument used as inner op operand emits equality check and type check.
// CHECK-LABEL: module @block_arg_equality_and_type
// CHECK: pdl_interp.func @matcher
// CHECK: %[[ARG:.*]] = pdl_interp.get_block_argument 0 of %[[B:.*]]
// CHECK: pdl_interp.is_not_null %[[ARG]] : !pdl.value
// CHECK: %[[TY:.*]] = pdl_interp.get_value_type of %[[ARG]] : !pdl.type
// CHECK: pdl_interp.check_type %[[TY]] is i32
// CHECK: %[[OPND:.*]] = pdl_interp.get_operand 0 of %{{.*}}
// CHECK: pdl_interp.are_equal %[[OPND]], %[[ARG]] : !pdl.value
module @block_arg_equality_and_type {
  pdl.pattern : benefit(1) {
    %root = operation "test.for"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    %ty = type : i32
    %iv = pdl.block_arg 0 of %b : %ty
    %inner = operation "test.use"(%iv : !pdl.value) in %b
    rewrite %root with "rewriter"
  }
}

// -----

// Test a type constraint on the range of all block arguments, which always
// exists.
// CHECK-LABEL: module @block_args_type_range
// CHECK: pdl_interp.func @matcher
// CHECK: %[[ARGS:.*]] = pdl_interp.get_block_arguments of %{{.*}} : !pdl.range<value>
// CHECK-NOT: pdl_interp.is_not_null %[[ARGS]]
// CHECK: %[[TYS:.*]] = pdl_interp.get_value_type of %[[ARGS]] : !pdl.range<type>
// CHECK: pdl_interp.check_types %[[TYS]] are [i32, i64]
module @block_args_type_range {
  pdl.pattern : benefit(1) {
    %root = operation "test.op"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    %tys = types : [i32, i64]
    %args = pdl.block_args of %b : %tys
    rewrite %root with "rewriter"(%args : !pdl.range<value>)
  }
}

// -----

// Test scalar `pdl.block_args` lowers with `!pdl.value` type.
// CHECK-LABEL: module @block_args_scalar
// CHECK: pdl_interp.func @matcher
// CHECK: %[[ARG:.*]] = pdl_interp.get_block_arguments 0 of %{{.*}} : !pdl.value
// CHECK: pdl_interp.is_not_null %[[ARG]] : !pdl.value
// CHECK: pdl_interp.are_equal %{{.*}}, %[[ARG]] : !pdl.value
module @block_args_scalar {
  pdl.pattern : benefit(1) {
    %root = operation "test.for"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    %iv = pdl.block_args 0 of %b -> !pdl.value
    %inner = operation "test.use"(%iv : !pdl.value) in %b
    rewrite %root with "rewriter"
  }
}

// -----

// Test that a native constraint taking the root and a block at the same
// operation depth is ordered after `is_not_null` checks on the region and
// block.
// CHECK-LABEL: module @constraint_on_root_and_block
// CHECK: pdl_interp.func @matcher(%[[ROOT:.*]]: !pdl.operation)
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %[[ROOT]]
// CHECK: pdl_interp.is_not_null %[[R]] : !pdl.region
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: pdl_interp.apply_constraint "check_block"(%[[ROOT]], %[[B]] : !pdl.operation, !pdl.block)
module @constraint_on_root_and_block {
  pdl.pattern : benefit(1) {
    %root = operation "test.outer"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    apply_native_constraint "check_block"(%root, %b : !pdl.operation, !pdl.block)
    rewrite %root with "rewriter"
  }
}

// -----

// Test navigating into a `!pdl.region` returned by a native constraint.
// CHECK-LABEL: module @constraint_returning_region
// CHECK: pdl_interp.func @matcher(%[[ROOT:.*]]: !pdl.operation)
// CHECK: %[[R:.*]] = pdl_interp.apply_constraint "get_region"(%[[ROOT]] : !pdl.operation) : !pdl.region
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: pdl_interp.check_block_arg_count of %[[B]] is 1
// CHECK: %[[ARG:.*]] = pdl_interp.get_block_argument 0 of %[[B]]
// CHECK: pdl_interp.is_not_null %[[ARG]] : !pdl.value
// CHECK: %[[OPS:.*]] = pdl_interp.get_block_ops of %[[B]]
// CHECK: pdl_interp.foreach %[[INNER:.*]] : !pdl.operation in %[[OPS]] {
// CHECK:   pdl_interp.check_operation_name of %[[INNER]] is "test.inner"
// CHECK-NOT: pdl_interp.check_parent_block
// CHECK:   pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[ROOT]], %[[ARG]], %[[INNER]] : !pdl.operation, !pdl.value, !pdl.operation)
module @constraint_returning_region {
  pdl.pattern : benefit(1) {
    %root = operation "test.outer"
    %r = apply_native_constraint "get_region"(%root : !pdl.operation) : !pdl.region
    %b = pdl.block 0 of %r args(1)
    %arg = pdl.block_arg 0 of %b
    %inner = operation "test.inner" in %b
    rewrite %root with "rewriter"(%arg, %inner : !pdl.value, !pdl.operation)
  }
}

// -----

// Test navigating block arguments and checking parent block containment on a
// `!pdl.block` returned by a native constraint.
// CHECK-LABEL: module @constraint_returning_block
// CHECK: pdl_interp.func @matcher(%[[ROOT:.*]]: !pdl.operation)
// CHECK: %[[ATTR:.*]] = pdl_interp.create_attribute 0 : i32
// CHECK: %[[B:.*]] = pdl_interp.apply_constraint "get_block"(%[[ATTR]] : !pdl.attribute) : !pdl.block
// CHECK: pdl_interp.check_parent_block of %[[ROOT]] is %[[B]]
// CHECK: %[[A0:.*]] = pdl_interp.get_block_argument 0 of %[[B]]
// CHECK: pdl_interp.is_not_null %[[A0]] : !pdl.value
// CHECK: %[[REST:.*]] = pdl_interp.get_block_arguments 1 of %[[B]] : !pdl.range<value>
// CHECK: pdl_interp.is_not_null %[[REST]] : !pdl.range<value>
module @constraint_returning_block {
  pdl.pattern : benefit(1) {
    %attr = attribute = 0 : i32
    %b = apply_native_constraint "get_block"(%attr : !pdl.attribute) : !pdl.block
    %a0 = pdl.block_arg 0 of %b
    %rest = pdl.block_args 1 of %b -> !pdl.range<value>
    %root = operation "test.inner" in %b
    rewrite %root with "rewriter"(%a0, %rest : !pdl.value, !pdl.range<value>)
  }
}

// -----

// Test two roots sharing `in %b` where `%b` is returned by a native constraint.
// CHECK-LABEL: module @shared_constraint_block_roots
// CHECK: pdl_interp.func @matcher(%[[OP1:.*]]: !pdl.operation)
// CHECK: pdl_interp.check_operation_name of %[[OP1]] is "test.op1"
// CHECK: %[[ATTR:.*]] = pdl_interp.create_attribute 0 : i32
// CHECK: %[[B:.*]] = pdl_interp.apply_constraint "get_block"(%[[ATTR]] : !pdl.attribute) : !pdl.block
// CHECK: pdl_interp.check_parent_block of %[[OP1]] is %[[B]]
// CHECK: %[[OPS:.*]] = pdl_interp.get_block_ops of %[[B]]
// CHECK: pdl_interp.foreach %[[OP2:.*]] : !pdl.operation in %[[OPS]] {
// CHECK:   pdl_interp.check_operation_name of %[[OP2]] is "test.op2"
// CHECK-NOT: pdl_interp.check_parent_block
// CHECK:   pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[OP1]], %[[OP2]] : !pdl.operation, !pdl.operation)
module @shared_constraint_block_roots {
  pdl.pattern : benefit(1) {
    %attr = attribute = 0 : i32
    %b = apply_native_constraint "get_block"(%attr : !pdl.attribute) : !pdl.block
    %op1 = operation "test.op1" in %b
    %op2 = operation "test.op2" in %b
    rewrite %op1 with "rewriter"(%op2 : !pdl.operation)
  }
}

// -----

// Test multiple roots sharing `in %b` where `%b` is returned by a native
// constraint on another root with automatic root selection.
// CHECK-LABEL: module @shared_constraint_block_from_op_auto_root
// CHECK: pdl_interp.func @matcher(%[[OP1:.*]]: !pdl.operation)
// CHECK: pdl_interp.check_operation_name of %[[OP1]] is "test.op1"
// CHECK: %[[B:.*]] = pdl_interp.apply_constraint "get_block"(%[[OP1]] : !pdl.operation) : !pdl.block
// CHECK: %[[OPS:.*]] = pdl_interp.get_block_ops of %[[B]]
// CHECK: pdl_interp.foreach %[[OP2:.*]] : !pdl.operation in %[[OPS]] {
// CHECK:   pdl_interp.foreach %[[OP3:.*]] : !pdl.operation in %[[OPS]] {
// CHECK:     pdl_interp.check_operation_name of %[[OP2]] is "test.op2"
// CHECK:     pdl_interp.check_operation_name of %[[OP3]] is "test.op3"
// CHECK:     pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[OP1]], %[[OP2]], %[[OP3]] : !pdl.operation, !pdl.operation, !pdl.operation)
module @shared_constraint_block_from_op_auto_root {
  pdl.pattern : benefit(1) {
    %op1 = operation "test.op1"
    %b = apply_native_constraint "get_block"(%op1 : !pdl.operation) : !pdl.block
    %op2 = operation "test.op2" in %b
    %op3 = operation "test.op3" in %b
    rewrite with "rewriter"(%op1, %op2, %op3 : !pdl.operation, !pdl.operation, !pdl.operation)
  }
}

// -----

// Test operations connected only via `pdl.block_arg` (without `in %block`).
// Automatic root selection chooses the outer operation and reaches the user
// via `get_users` + `foreach`.
// CHECK-LABEL: module @connected_only_via_block_arg
// CHECK: pdl_interp.func @matcher(%[[OUTER:.*]]: !pdl.operation)
// CHECK: pdl_interp.check_operation_name of %[[OUTER]] is "test.outer"
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %[[OUTER]]
// CHECK: pdl_interp.is_not_null %[[R]] : !pdl.region
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: %[[ARG:.*]] = pdl_interp.get_block_argument 0 of %[[B]]
// CHECK: pdl_interp.is_not_null %[[ARG]] : !pdl.value
// CHECK: %[[USERS:.*]] = pdl_interp.get_users of %[[ARG]] : !pdl.value
// CHECK: pdl_interp.foreach %[[USE:.*]] : !pdl.operation in %[[USERS]] {
// CHECK:   pdl_interp.check_operation_name of %[[USE]] is "test.use"
// CHECK:   %[[OPND:.*]] = pdl_interp.get_operand 0 of %[[USE]]
// CHECK:   pdl_interp.are_equal %[[OPND]], %[[ARG]] : !pdl.value
// CHECK:   pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[OUTER]], %[[USE]] : !pdl.operation, !pdl.operation)
module @connected_only_via_block_arg {
  pdl.pattern : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %arg = pdl.block_arg 0 of %b
    %use = operation "test.use"(%arg : !pdl.value)
    rewrite with "rewriter"(%outer, %use : !pdl.operation, !pdl.operation)
  }
}

// -----

// Test operations connected only via `pdl.block_args` range (without
// `in %block`).
// CHECK-LABEL: module @connected_only_via_block_args
// CHECK: pdl_interp.func @matcher(%[[OUTER:.*]]: !pdl.operation)
// CHECK: %[[ARGS:.*]] = pdl_interp.get_block_arguments of %{{.*}} : !pdl.range<value>
// CHECK: %[[REP:.*]] = pdl_interp.extract 0 of %[[ARGS]] : !pdl.value
// CHECK: %[[USERS:.*]] = pdl_interp.get_users of %[[REP]] : !pdl.value
// CHECK: pdl_interp.foreach %[[USE:.*]] : !pdl.operation in %[[USERS]] {
// CHECK:   pdl_interp.check_operation_name of %[[USE]] is "test.use"
// CHECK:   %[[OPNDS:.*]] = pdl_interp.get_operands of %[[USE]] : !pdl.range<value>
// CHECK:   pdl_interp.are_equal %[[OPNDS]], %[[ARGS]] : !pdl.range<value>
// CHECK:   pdl_interp.record_match @rewriters::@pdl_generated_rewriter(%[[OUTER]], %[[USE]] : !pdl.operation, !pdl.operation)
module @connected_only_via_block_args {
  pdl.pattern : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %args = pdl.block_args of %b
    %use = operation "test.use"(%args : !pdl.range<value>)
    rewrite %outer with "rewriter"(%use : !pdl.operation)
  }
}

// -----

// Test same-depth `BlockArgOp` and `OperandOp` equality: region, block, and
// block argument non-null checks must run before `are_equal`.
// CHECK-LABEL: module @same_depth_block_arg_operand_equality
// CHECK: pdl_interp.func @matcher
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[R]] : !pdl.region
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: %[[ARG:.*]] = pdl_interp.get_block_argument 0 of %[[B]]
// CHECK: pdl_interp.is_not_null %[[ARG]] : !pdl.value
// CHECK: %[[OPND:.*]] = pdl_interp.get_operand 0 of %{{.*}}
// CHECK: pdl_interp.are_equal %[[ARG]], %[[OPND]] : !pdl.value
module @same_depth_block_arg_operand_equality {
  pdl.pattern : benefit(1) {
    %ty = type
    %op1 = operation "test.op1" -> (%ty : !pdl.type)
    %r = pdl.region 0 of %op1
    %b = pdl.block 0 of %r
    %arg = pdl.block_arg 0 of %b
    %op2 = operation "test.op2"(%arg : !pdl.value) -> (%ty : !pdl.type)
    %res1 = result 0 of %op1
    %res2 = result 0 of %op2
    %root = operation "test.root"(%res1, %res2 : !pdl.value, !pdl.value)
    rewrite %root with "rewriter"
  }
}

// -----

// Test that automatic root selection prefers O(1) upward `get_parent_op` from
// the inner operation over O(N) downward `get_block_ops` + `foreach`.
// CHECK-LABEL: module @cost_model_prefers_inner_root
// CHECK: pdl_interp.func @matcher(%[[INNER:.*]]: !pdl.operation)
// CHECK: pdl_interp.check_operation_name of %[[INNER]] is "test.inner"
// CHECK: %[[OUTER:.*]] = pdl_interp.get_parent_op of %[[INNER]]
// CHECK: pdl_interp.check_operation_name of %[[OUTER]] is "test.outer"
// CHECK: pdl_interp.check_parent_block of %[[INNER]] is %{{.*}}
// CHECK-NOT: pdl_interp.get_block_ops
// CHECK-NOT: pdl_interp.foreach
module @cost_model_prefers_inner_root {
  pdl.pattern : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %inner = operation "test.inner" in %b
    rewrite with "rewriter"(%outer, %inner : !pdl.operation, !pdl.operation)
  }
}

// -----

// Test merging a pattern matching an `empty` region with one matching a
// non-empty region on the same operation.
// CHECK-LABEL: module @merge_empty_and_nonempty_regions
// CHECK: pdl_interp.func @matcher(%[[ROOT:.*]]: !pdl.operation)
// CHECK: %[[R:.*]] = pdl_interp.get_region 0 of %[[ROOT]]
// CHECK: pdl_interp.is_not_null %[[R]] : !pdl.region
// CHECK: pdl_interp.check_block_count of %[[R]] is 0 -> ^[[EMPTY:bb[0-9]+]], ^[[NONEMPTY:bb[0-9]+]]
// CHECK: ^[[NONEMPTY]]:
// CHECK: %[[B:.*]] = pdl_interp.get_block 0 of %[[R]]
// CHECK: pdl_interp.is_not_null %[[B]] : !pdl.block
// CHECK: pdl_interp.record_match @rewriters::@NonEmpty
// CHECK: ^[[EMPTY]]:
// CHECK: pdl_interp.record_match @rewriters::@Empty
module @merge_empty_and_nonempty_regions {
  pdl.pattern @Empty : benefit(1) {
    %root = operation "test.if"
    %r = pdl.region 0 of %root empty
    rewrite %root with "rewriter_empty"
  }
  pdl.pattern @NonEmpty : benefit(1) {
    %root = operation "test.if"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    rewrite %root with "rewriter_nonempty"
  }
}

// -----

// Test merging exact and `at_least` block argument counts, and `args(at_least 0)`.
// CHECK-LABEL: module @merge_exact_and_at_least_block_arg_counts
// CHECK: pdl_interp.func @matcher
// CHECK: pdl_interp.check_block_arg_count of %[[B0:.*]] is 2
// CHECK-NOT: pdl_interp.check_block_arg_count of %[[B0]]
// CHECK: pdl_interp.check_block_arg_count of %[[B1:.*]] is 1
// CHECK: pdl_interp.check_block_arg_count of %[[B1]] is at_least 2
// CHECK: %[[B2:.*]] = pdl_interp.get_block 0 of %{{.*}}
// CHECK: pdl_interp.is_not_null %[[B2]] : !pdl.block
// CHECK-NOT: pdl_interp.check_block_arg_count of %[[B2]]
module @merge_exact_and_at_least_block_arg_counts {
  pdl.pattern @Subsumed : benefit(1) {
    %root = operation "test.subsumed"
    %r = pdl.region 0 of %root
    %b1 = pdl.block 0 of %r args(2)
    %b2 = pdl.block 0 of %r args(at_least 1)
    rewrite %root with "rewriter1"
  }
  pdl.pattern @Contradicting : benefit(1) {
    %root = operation "test.contradicting"
    %r = pdl.region 0 of %root
    %b1 = pdl.block 0 of %r args(1)
    %b2 = pdl.block 0 of %r args(at_least 2)
    rewrite %root with "rewriter2"
  }
  pdl.pattern @AtLeastZero : benefit(1) {
    %root = operation "test.zero"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r args(at_least 0)
    rewrite %root with "rewriter3"
  }
}
