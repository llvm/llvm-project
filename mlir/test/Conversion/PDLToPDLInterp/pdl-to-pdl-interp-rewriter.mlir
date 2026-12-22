// RUN: mlir-opt -split-input-file -convert-pdl-to-pdl-interp %s | FileCheck %s

// -----

// CHECK-LABEL: module @external
module @external {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation, %[[INPUT:.*]]: !pdl.value)
  // CHECK:     pdl_interp.apply_rewrite "rewriter"(%[[ROOT]], %[[INPUT]] : !pdl.operation, !pdl.value)
  pdl.pattern : benefit(1) {
    %input = operand
    %root = operation "foo.op"(%input : !pdl.value)
    rewrite %root with "rewriter"(%input : !pdl.value)
  }
}

// -----

// CHECK-LABEL: module @erase
module @erase {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.erase %[[ROOT]]
  // CHECK:     pdl_interp.finalize
  pdl.pattern : benefit(1) {
    %root = operation "foo.op"
    rewrite %root {
      erase %root
    }
  }
}

// -----

// CHECK-LABEL: module @operation_attributes
module @operation_attributes {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ATTR:.*]]: !pdl.attribute, %[[ROOT:.*]]: !pdl.operation)
  // CHECK:     %[[ATTR1:.*]] = pdl_interp.create_attribute true
  // CHECK:     pdl_interp.create_operation "foo.op" {"attr" = %[[ATTR]], "attr1" = %[[ATTR1]]}
  pdl.pattern : benefit(1) {
    %attr = attribute
    %root = operation "foo.op" {"attr" = %attr}
    rewrite %root {
      %attr1 = attribute = true
      %newOp = operation "foo.op" {"attr" = %attr, "attr1" = %attr1}
      erase %root
    }
  }
}

// -----

// CHECK-LABEL: module @operation_operands
module @operation_operands {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[OPERAND:.*]]: !pdl.value, %[[ROOT:.*]]: !pdl.operation)
  // CHECK:     %[[NEWOP:.*]] = pdl_interp.create_operation "foo.op"(%[[OPERAND]] : !pdl.value)
  // CHECK:     %[[OPERAND1:.*]] = pdl_interp.get_result 0 of %[[NEWOP]]
  // CHECK:     pdl_interp.create_operation "foo.op2"(%[[OPERAND1]] : !pdl.value)
  pdl.pattern : benefit(1) {
    %operand = operand
    %root = operation "foo.op"(%operand : !pdl.value)
    rewrite %root {
      %type = type : i32
      %newOp = operation "foo.op"(%operand : !pdl.value) -> (%type : !pdl.type)
      %result = result 0 of %newOp
      %newOp1 = operation "foo.op2"(%result : !pdl.value)
      erase %root
    }
  }
}

// -----

// CHECK-LABEL: module @operation_infer_types_from_replaceop
module @operation_infer_types_from_replaceop {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation
  // CHECK:     %[[RESULTS:.*]] = pdl_interp.get_results of %[[ROOT]]
  // CHECK:     %[[RESULT_TYPES:.*]] = pdl_interp.get_value_type of %[[RESULTS]]
  // CHECK:     pdl_interp.create_operation "foo.op" -> (%[[RESULT_TYPES]] : !pdl.range<type>)
  pdl.pattern : benefit(1) {
    %rootType = type
    %rootType1 = type
    %root = operation "foo.op" -> (%rootType, %rootType1 : !pdl.type, !pdl.type)
    rewrite %root {
      %newType1 = type
      %newOp = operation "foo.op"
      replace %root with %newOp
    }
  }
}

// -----

// CHECK-LABEL: module @operation_infer_types_from_otherop_individual_results
module @operation_infer_types_from_otherop_individual_results {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[TYPE:.*]]: !pdl.type, %[[TYPES:.*]]: !pdl.range<type>
  // CHECK:     pdl_interp.create_operation "foo.op" -> (%[[TYPE]], %[[TYPES]] : !pdl.type, !pdl.range<type>)
  pdl.pattern : benefit(1) {
    %rootType = type
    %rootTypes = types
    %root = operation "foo.op" -> (%rootType, %rootTypes : !pdl.type, !pdl.range<type>)
    rewrite %root {
      %newOp = operation "foo.op" -> (%rootType, %rootTypes : !pdl.type, !pdl.range<type>)
    }
  }
}

// -----

// CHECK-LABEL: module @operation_infer_types_from_otherop_results
module @operation_infer_types_from_otherop_results {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[TYPES:.*]]: !pdl.range<type>
  // CHECK:     pdl_interp.create_operation "foo.op" -> (%[[TYPES]] : !pdl.range<type>)
  pdl.pattern : benefit(1) {
    %rootTypes = types
    %root = operation "foo.op" -> (%rootTypes : !pdl.range<type>)
    rewrite %root {
      %newOp = operation "foo.op" -> (%rootTypes : !pdl.range<type>)
    }
  }
}

// -----

// CHECK-LABEL: module @operation_infer_types_from_interface
module @operation_infer_types_from_interface {
  // Unused operation that ensures the arithmetic dialect is loaded for use in the pattern.
  arith.constant true

  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter
  // CHECK:     %[[CST:.*]] = pdl_interp.create_operation "arith.constant" -> <inferred>
  // CHECK:     %[[CST_RES:.*]] = pdl_interp.get_results of %[[CST]] : !pdl.range<value>
  // CHECK:     %[[CST_TYPE:.*]] = pdl_interp.get_value_type of %[[CST_RES]] : !pdl.range<type>
  // CHECK:     pdl_interp.create_operation "foo.op"  -> (%[[CST_TYPE]] : !pdl.range<type>)
  pdl.pattern : benefit(1) {
    %root = operation "foo.op"
    rewrite %root {
      %types = types
      %newOp = operation "arith.constant" -> (%types : !pdl.range<type>)
      %newOp2 = operation "foo.op" -> (%types : !pdl.range<type>)
    }
  }
}

// -----

// CHECK-LABEL: module @replace_with_op
module @replace_with_op {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:     %[[NEWOP:.*]] = pdl_interp.create_operation
  // CHECK:     %[[RESULTS:.*]] = pdl_interp.get_results of %[[NEWOP]]
  // CHECK:     pdl_interp.replace %[[ROOT]] with (%[[RESULTS]] : !pdl.range<value>)
  pdl.pattern : benefit(1) {
    %type = type : i32
    %root = operation "foo.op" -> (%type : !pdl.type)
    rewrite %root {
      %newOp = operation "foo.op" -> (%type : !pdl.type)
      replace %root with %newOp
    }
  }
}

// -----

// CHECK-LABEL: module @replace_with_values
module @replace_with_values {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter({{.*}}, %[[ROOT:.*]]: !pdl.operation)
  // CHECK:     %[[NEWOP:.*]] = pdl_interp.create_operation
  // CHECK:     %[[RESULT:.*]] = pdl_interp.get_result 0 of %[[NEWOP]]
  // CHECK:     %[[RESULTS:.*]] = pdl_interp.get_results 1 of %[[NEWOP]] : !pdl.range<value>
  // CHECK:     %[[RESULTS_2:.*]] = pdl_interp.get_results 2 of %[[NEWOP]] : !pdl.value
  // CHECK:     pdl_interp.replace %[[ROOT]] with (%[[RESULT]], %[[RESULTS]], %[[RESULTS_2]] : !pdl.value, !pdl.range<value>, !pdl.value)
  pdl.pattern : benefit(1) {
    %types = types
    %root = operation "foo.op" -> (%types : !pdl.range<type>)
    rewrite %root {
      %newOp = operation "foo.op" -> (%types : !pdl.range<type>)
      %newResult = result 0 of %newOp
      %newResults = results 1 of %newOp -> !pdl.range<value>
      %newResults2 = results 2 of %newOp -> !pdl.value
      replace %root with (%newResult, %newResults, %newResults2 : !pdl.value, !pdl.range<value>, !pdl.value)
    }
  }
}

// -----

// CHECK-LABEL: module @replace_with_no_results
module @replace_with_no_results {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.create_operation "foo.op"
  // CHECK:     pdl_interp.erase %[[ROOT]]
  pdl.pattern : benefit(1) {
    %root = operation "foo.op"
    rewrite %root {
      %newOp = operation "foo.op"
      replace %root with %newOp
    }
  }
}

// -----

// CHECK-LABEL: module @apply_native_rewrite
module @apply_native_rewrite {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:     %[[TYPE:.*]] = pdl_interp.apply_rewrite "functor"(%[[ROOT]] : !pdl.operation) : !pdl.type
  // CHECK:     pdl_interp.create_operation "foo.op" -> (%[[TYPE]] : !pdl.type)
  pdl.pattern : benefit(1) {
    %type = type
    %root = operation "foo.op" -> (%type : !pdl.type)
    rewrite %root {
      %newType = apply_native_rewrite "functor"(%root : !pdl.operation) : !pdl.type
      %newOp = operation "foo.op" -> (%newType : !pdl.type)
    }
  }
}

// -----

// CHECK-LABEL: module @unbound_rewrite_op
module @unbound_rewrite_op {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter()
  // CHECK:     %[[UNUSED:.*]] = pdl_interp.create_operation "bar.op"
  // CHECK:     pdl_interp.finalize
  pdl.pattern : benefit(1) {
    %root = operation "foo.op"
    rewrite %root {
      %unused = operation "bar.op"
    }
  }
}

// -----

// CHECK-LABEL: module @range_op
module @range_op {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[OPERAND:.*]]: !pdl.value)
  // CHECK:     %[[RANGE1:.*]] = pdl_interp.create_range : !pdl.range<value>
  // CHECK:     %[[RANGE2:.*]] = pdl_interp.create_range %[[OPERAND]], %[[RANGE1]] : !pdl.value, !pdl.range<value>
  // CHECK:     pdl_interp.finalize
  pdl.pattern : benefit(1) {
    %operand = pdl.operand
    %root = operation "foo.op"(%operand : !pdl.value)
    rewrite %root {
      %emptyRange = pdl.range : !pdl.range<value>
      %range = pdl.range %operand, %emptyRange : !pdl.value, !pdl.range<value>
    }
  }
}

// -----

// CHECK-LABEL: module @named_pattern
module @named_pattern {
  // CHECK: pdl_interp.func @matcher(%[[ARG0:.*]]: !pdl.operation) {
  // CHECK:   pdl_interp.check_operation_name of %[[ARG0]] is "foo.op" -> ^bb2, ^bb1
  // CHECK: ^bb1:
  // CHECK:   pdl_interp.finalize
  // CHECK: ^bb2:
  // CHECK:   pdl_interp.check_operand_count of %[[ARG0]] is 0 -> ^bb3, ^bb1
  // CHECK: ^bb3:
  // CHECK:   pdl_interp.check_result_count of %[[ARG0]] is 0 -> ^bb4, ^bb1
  // CHECK: ^bb4:
  // CHECK:   pdl_interp.record_match @rewriters::@my_pattern(%[[ARG0]] : !pdl.operation) : benefit(1), loc([%[[ARG0]]]), root("foo.op") -> ^bb1
  // CHECK: }
  // CHECK: module @rewriters {
  // CHECK:   pdl_interp.func @my_pattern(%[[ARG0:.*]]: !pdl.operation) {
  // CHECK:     pdl_interp.apply_rewrite "rewriter"(%[[ARG0]] : !pdl.operation)
  // CHECK:     pdl_interp.finalize
  // CHECK:   }
  // CHECK: }
  pdl.pattern @my_pattern : benefit(1) {
    %root = operation "foo.op"
    rewrite %root with "rewriter"
  }
}

// -----

// Test that regions and blocks navigated in the matcher are passed to the
// rewriter for `take_region` / `move_block`.
// CHECK-LABEL: module @region_block_ops
module @region_block_ops {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[R0:.*]]: !pdl.region, %[[R1:.*]]: !pdl.region, %[[B1:.*]]: !pdl.block, %[[B0:.*]]: !pdl.block)
  // CHECK:     pdl_interp.take_region %[[R0]] before %[[R1]]
  // CHECK:     pdl_interp.move_block %[[B1]] before %[[B0]]
  pdl.pattern : benefit(1) {
    %ty = type : i32
    %src = operation "test.src" -> (%ty : !pdl.type)
    %res = result 0 of %src
    %dst = operation "test.dst"(%res : !pdl.value)
    %r0 = pdl.region 0 of %src
    %r1 = pdl.region 0 of %dst
    %b0 = pdl.block 0 of %r0
    %b1 = pdl.block 0 of %r1
    rewrite %src {
      take_region %r0 before %r1
      move_block %b1 before %b0
    }
  }
}

// -----

// Test that block arguments matched in the matcher are passed to the rewriter.
// CHECK-LABEL: module @block_arg_operand
module @block_arg_operand {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ARG:.*]]: !pdl.value, %[[ROOT:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.create_operation "test.use"(%[[ARG]] : !pdl.value)
  // CHECK:     pdl_interp.erase %[[ROOT]]
  pdl.pattern : benefit(1) {
    %root = operation "test.for"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r args(1)
    %iv = pdl.block_arg 0 of %b
    rewrite %root {
      %new = operation "test.use"(%iv : !pdl.value)
      erase %root
    }
  }
}

// -----

// Test creating an operation with empty regions.
// CHECK-LABEL: module @create_with_regions
module @create_with_regions {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.create_operation "test.new" regions(2){{$}}
  pdl.pattern : benefit(1) {
    %root = operation "test.op"
    rewrite %root {
      %new = operation "test.new" regions(2)
      erase %root
    }
  }
}

// -----

// Test taking a matched region into the region of an operation created before
// the root, navigating the new region in the rewriter.
// CHECK-LABEL: module @take_region_into_created_op
module @take_region_into_created_op {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation, %[[R:.*]]: !pdl.region)
  // CHECK:     %[[NEW:.*]] = pdl_interp.create_operation "test.wrapper" regions(1) before %[[ROOT]]
  // CHECK:     %[[NR:.*]] = pdl_interp.get_region 0 of %[[NEW]]
  // CHECK:     pdl_interp.take_region %[[R]] before %[[NR]]
  // CHECK:     pdl_interp.erase %[[ROOT]]
  pdl.pattern : benefit(1) {
    %root = operation "test.op"
    %r = pdl.region 0 of %root
    rewrite %root {
      %new = operation "test.wrapper" regions(1) before %root
      %nr = pdl.region 0 of %new
      take_region %r before %nr
      erase %root
    }
  }
}

// -----

// Test replacing a terminator inside the root's region in place.
// CHECK-LABEL: module @replace_terminator_in_place
module @replace_terminator_in_place {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[TERM:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.create_operation "test.br" -> (%{{.*}} : !pdl.range<type>) before %[[TERM]]
  // CHECK:     pdl_interp.erase %[[TERM]]
  pdl.pattern : benefit(1) {
    %root = operation "test.wrap"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    %term = operation "test.yield" in %b
    rewrite %root {
      %new = operation "test.br" before %term
      replace %term with %new
    }
  }
}

// -----

// Test inserting a newly created operation before another operation created in
// the same rewrite.
// CHECK-LABEL: module @create_before_created_op
module @create_before_created_op {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ROOT:.*]]: !pdl.operation)
  // CHECK:     %[[FIRST:.*]] = pdl_interp.create_operation "test.first"
  // CHECK:     %[[SECOND:.*]] = pdl_interp.create_operation "test.second" before %[[FIRST]]
  // CHECK:     pdl_interp.erase %[[ROOT]]
  pdl.pattern : benefit(1) {
    %root = operation "test.op"
    rewrite %root {
      %first = operation "test.first"
      %second = operation "test.second" before %first
      erase %root
    }
  }
}

// -----

// Test creating rewrite operations using types extracted from `pdl.block_arg`
// and `pdl.block_args`.
// CHECK-LABEL: module @rewrite_using_block_arg_types
module @rewrite_using_block_arg_types {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ARG:.*]]: !pdl.value, %[[TY:.*]]: !pdl.type, %[[ARGS:.*]]: !pdl.range<value>, %[[TYS:.*]]: !pdl.range<type>, %[[ROOT:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.create_operation "test.use_scalar"(%[[ARG]] : !pdl.value) -> (%[[TY]] : !pdl.type)
  // CHECK:     pdl_interp.create_operation "test.use_range"(%[[ARGS]] : !pdl.range<value>) -> (%[[TYS]] : !pdl.range<type>)
  // CHECK:     pdl_interp.erase %[[ROOT]]
  pdl.pattern : benefit(1) {
    %ty = type
    %tys = types
    %root = operation "test.for"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    %iv = pdl.block_arg 0 of %b : %ty
    %rest = pdl.block_args 1 of %b : %tys -> !pdl.range<value>
    rewrite %root {
      %s = operation "test.use_scalar"(%iv : !pdl.value) -> (%ty : !pdl.type)
      %v = operation "test.use_range"(%rest : !pdl.range<value>) -> (%tys : !pdl.range<type>)
      erase %root
    }
  }
}

// -----

// Test that when an explicit rewrite root is connected only via `pdl.block_arg`
// (forcing the outer operation to be the matcher root), created operations
// without an explicit `before` anchor still insert before the rewrite root.
// CHECK-LABEL: module @block_arg_only_inner_rewrite_root
module @block_arg_only_inner_rewrite_root {
  // CHECK: module @rewriters
  // CHECK:   func @pdl_generated_rewriter(%[[ARG:.*]]: !pdl.value, %[[USE:.*]]: !pdl.operation)
  // CHECK:     pdl_interp.create_operation "test.new"(%[[ARG]] : !pdl.value) -> (%{{.*}} : !pdl.range<type>) before %[[USE]]
  // CHECK:     pdl_interp.erase %[[USE]]
  pdl.pattern : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r
    %arg = pdl.block_arg 0 of %b
    %use = operation "test.use"(%arg : !pdl.value)
    rewrite %use {
      %new = operation "test.new"(%arg : !pdl.value)
      replace %use with %new
    }
  }
}
