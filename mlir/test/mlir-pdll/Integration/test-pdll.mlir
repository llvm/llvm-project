// RUN: mlir-opt %s -test-pdll-pass -allow-unregistered-dialect | FileCheck %s

// CHECK-LABEL: func @simpleTest(
func.func @simpleTest() {
  // CHECK: test.success
  "test.simple"() : () -> ()
  return
}

// CHECK-LABEL: func @testImportedInterface(
func.func @testImportedInterface() -> i1 {
  // CHECK: test.non_cast
  // CHECK: test.success
  "test.non_cast"() : () -> ()
  %value = "builtin.unrealized_conversion_cast"() : () -> (i1)
  return %value : i1
}

// CHECK-LABEL: func @testWithConstraint(
func.func @testWithConstraint(%a: i32) {
    // CHECK: test.success
    %b = "test.op_a"(%a) { attr = 0 : i32} : (i32) -> (i32)
    return
}

// CHECK-LABEL: func @shorthand_match(
func.func @shorthand_match() {
  // CHECK-NOT: test.outer
  "test.outer"() ({
    "test.other"() : () -> ()
    "test.inner"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @shorthand_match_entry_args_and_extra_blocks(
func.func @shorthand_match_entry_args_and_extra_blocks() {
  // CHECK-NOT: test.outer
  "test.outer"() ({
  ^bb0(%arg0: i32):
    "test.inner"() : () -> ()
    "test.br"()[^bb1] : () -> ()
  ^bb1:
    "test.other"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @shorthand_no_region(
func.func @shorthand_no_region() {
  // CHECK: "test.outer"() : () -> ()
  "test.outer"() : () -> ()
  return
}

// CHECK-LABEL: func @shorthand_empty_region(
func.func @shorthand_empty_region() {
  // CHECK: "test.outer"() ({
  "test.outer"() ({
  }) : () -> ()
  return
}

// CHECK-LABEL: func @shorthand_inner_not_in_entry_block(
func.func @shorthand_inner_not_in_entry_block() {
  // CHECK: "test.outer"() ({
  "test.outer"() ({
    "test.br"()[^bb1] : () -> ()
  ^bb1:
    "test.inner"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @shorthand_inner_nested_deeper(
func.func @shorthand_inner_nested_deeper() {
  // CHECK: "test.outer"() ({
  "test.outer"() ({
    "test.other"() ({
      "test.inner"() : () -> ()
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @explicit_zero_args(
func.func @explicit_zero_args() {
  // CHECK-NOT: test.outer_explicit
  "test.outer_explicit"() ({
    "test.inner_explicit"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @explicit_zero_args_has_arg(
func.func @explicit_zero_args_has_arg() {
  // CHECK: "test.outer_explicit"
  "test.outer_explicit"() ({
  ^bb0(%arg0: i32):
    "test.inner_explicit"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @if_else(
func.func @if_else() {
  // CHECK-NOT: test.if
  "test.if"() ({
    "test.then_op"() : () -> ()
  }, {
    "test.else_op"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @if_else_swapped(
func.func @if_else_swapped() {
  // CHECK: "test.if"
  "test.if"() ({
    "test.else_op"() : () -> ()
  }, {
    "test.then_op"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @then_has_a(
func.func @then_has_a() {
  // CHECK-NOT: test.if_then
  "test.if_then"() ({
    "test.a"() : () -> ()
  }, {
    "test.b"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @then_has_a_no_else(
func.func @then_has_a_no_else() {
  // CHECK-NOT: test.if_then
  "test.if_then"() ({
    "test.a"() : () -> ()
  }, {
  }) : () -> ()
  return
}

// CHECK-LABEL: func @then_has_a_only_else_has_a(
func.func @then_has_a_only_else_has_a() {
  // CHECK: "test.if_then"
  "test.if_then"() ({
    "test.b"() : () -> ()
  }, {
    "test.a"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @else_has_a(
func.func @else_has_a() {
  // CHECK-NOT: test.if_else
  "test.if_else"() ({
    "test.b"() : () -> ()
  }, {
    "test.a"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @else_has_a_only_then_has_a(
func.func @else_has_a_only_then_has_a() {
  // CHECK: "test.if_else"
  "test.if_else"() ({
    "test.a"() : () -> ()
  }, {
    "test.b"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @else_has_a_one_region(
func.func @else_has_a_one_region() {
  // CHECK: "test.if_else"
  "test.if_else"() ({
    "test.a"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @no_else(
func.func @no_else(%cond: i1) {
  // CHECK-NOT: test.if_no_else
  "test.if_no_else"(%cond) ({
    "test.a"() : () -> ()
    "test.end"() : () -> ()
  }, {
  }) : (i1) -> ()
  return
}

// CHECK-LABEL: func @no_else_has_else(
func.func @no_else_has_else(%cond: i1) {
  // CHECK: "test.if_no_else"(%{{.*}}) ({
  // CHECK-NEXT: "test.a"
  // CHECK-NEXT: "test.end"
  // CHECK-NEXT: }, {
  // CHECK-NEXT: "test.b"
  // CHECK-NEXT: "test.end"
  "test.if_no_else"(%cond) ({
    "test.a"() : () -> ()
    "test.end"() : () -> ()
  }, {
    "test.b"() : () -> ()
    "test.end"() : () -> ()
  }) : (i1) -> ()
  return
}

// CHECK-LABEL: func @no_else_one_region(
func.func @no_else_one_region() {
  // CHECK: "test.if_no_else"
  "test.if_no_else"() ({
    "test.a"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @then_has_a_no_else_match(
func.func @then_has_a_no_else_match() {
  // CHECK-NOT: test.if_then_no_else
  "test.if_then_no_else"() ({
    "test.a"() : () -> ()
  }, {
  }) : () -> ()
  return
}

// CHECK-LABEL: func @then_has_a_no_else_has_else(
func.func @then_has_a_no_else_has_else() {
  // CHECK: "test.if_then_no_else"
  "test.if_then_no_else"() ({
    "test.a"() : () -> ()
  }, {
    "test.b"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @then_has_a_no_else_then_lacks_a(
func.func @then_has_a_no_else_then_lacks_a() {
  // CHECK: "test.if_then_no_else"
  "test.if_then_no_else"() ({
    "test.b"() : () -> ()
  }, {
  }) : () -> ()
  return
}

// CHECK-LABEL: func @multi_block(
func.func @multi_block() {
  // CHECK-NOT: test.branch
  "test.branch"() ({
    "test.entry"() : () -> ()
    "test.br"()[^bb1] : () -> ()
  ^bb1:
    "test.exit"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @multi_block_three_blocks(
func.func @multi_block_three_blocks() {
  // CHECK-NOT: test.branch
  "test.branch"() ({
    "test.entry"() : () -> ()
    "test.br"()[^bb1] : () -> ()
  ^bb1:
    "test.exit"() : () -> ()
    "test.br"()[^bb2] : () -> ()
  ^bb2:
    "test.other"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @multi_block_single_block(
func.func @multi_block_single_block() {
  // CHECK: "test.branch"
  "test.branch"() ({
    "test.entry"() : () -> ()
    "test.exit"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @induction_var(
func.func @induction_var() {
  // CHECK-NOT: test.for
  "test.for"() ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = "test.addi"(%arg0, %arg1) : (i32, i32) -> i32
  }) : () -> ()
  return
}

// CHECK-LABEL: func @induction_var_three_args(
func.func @induction_var_three_args() {
  // CHECK: "test.for"
  "test.for"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
    %0 = "test.addi"(%arg0, %arg1) : (i32, i32) -> i32
  }) : () -> ()
  return
}

// CHECK-LABEL: func @induction_var_external_values(
func.func @induction_var_external_values(%ext0: i32, %ext1: i32) {
  // CHECK: "test.for"
  "test.for"() ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = "test.addi"(%ext0, %ext1) : (i32, i32) -> i32
  }) : () -> ()
  return
}

// CHECK-LABEL: func @typed_block_arg(
func.func @typed_block_arg() {
  // CHECK-NOT: test.typed_region
  "test.typed_region"() ({
  ^bb0(%arg0: i32):
    "test.typed_use"(%arg0) : (i32) -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @typed_block_arg_wrong_type(
func.func @typed_block_arg_wrong_type() {
  // CHECK: "test.typed_region"
  "test.typed_region"() ({
  ^bb0(%arg0: f32):
    "test.typed_use"(%arg0) : (f32) -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @var_args_one(
func.func @var_args_one() {
  // CHECK-NOT: test.for_var_args
  "test.for_var_args"() ({
  ^bb0(%arg0: i32):
    "test.custom_op"(%arg0) : (i32) -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @var_args_three(
func.func @var_args_three() {
  // CHECK-NOT: test.for_var_args
  "test.for_var_args"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
    "test.custom_op"(%arg0) : (i32) -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @var_args_zero(
func.func @var_args_zero(%ext0: i32) {
  // CHECK: "test.for_var_args"
  "test.for_var_args"() ({
    "test.custom_op"(%ext0) : (i32) -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @move_entry_block(
func.func @move_entry_block() {
  // CHECK: "test.move_source"() ({
  // CHECK-NEXT: }) : () -> ()
  // CHECK-NEXT: "test.move_dest"() ({
  // CHECK-NEXT: "test.move_body"
  "test.move_wrapper"() ({
    "test.move_source"() ({
      "test.move_body"() : () -> ()
    }) : () -> ()
    "test.move_dest"() ({
      "test.move_target_op"() : () -> ()
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @move_entry_block_dest_empty(
func.func @move_entry_block_dest_empty() {
  // CHECK: "test.move_source"() ({
  // CHECK-NEXT: "test.move_body"
  "test.move_wrapper"() ({
    "test.move_source"() ({
      "test.move_body"() : () -> ()
    }) : () -> ()
    "test.move_dest"() ({
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @only_block(
func.func @only_block() {
  // CHECK-NOT: test.only_block
  "test.only_block"() ({
    "test.only_block_inner"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @only_block_two_blocks(
func.func @only_block_two_blocks() {
  // CHECK: "test.only_block"
  "test.only_block"() ({
    "test.only_block_inner"() : () -> ()
    "test.br"()[^bb1] : () -> ()
  ^bb1:
    "test.other"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @take_region_siblings(
func.func @take_region_siblings() {
  // CHECK: "test.take_source"() ({
  // CHECK-NEXT: }) : () -> ()
  // CHECK-NEXT: "test.take_dest"() ({
  // CHECK-NEXT: "test.take_payload"
  "test.take_wrapper"() ({
    "test.take_source"() ({
      "test.take_payload"() : () -> ()
    }) : () -> ()
    "test.take_dest"() ({
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @take_region_siblings_dest_not_empty(
func.func @take_region_siblings_dest_not_empty() {
  // CHECK: "test.take_source"() ({
  // CHECK-NEXT: "test.take_payload"
  "test.take_wrapper"() ({
    "test.take_source"() ({
      "test.take_payload"() : () -> ()
    }) : () -> ()
    "test.take_dest"() ({
      "test.other"() : () -> ()
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @nested(
func.func @nested() {
  // CHECK-NOT: test.pipeline
  "test.pipeline"() ({
    "test.stage"() ({
      "test.compute"() : () -> ()
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @nested_wrong_level(
func.func @nested_wrong_level() {
  // CHECK: "test.pipeline"
  "test.pipeline"() ({
    "test.stage"() ({
    }) : () -> ()
    "test.compute"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @attr_then_region(
func.func @attr_then_region() {
  // CHECK-NOT: test.attr_then_region
  "test.attr_then_region"() ({
    "test.attr_then_region_body"() : () -> ()
  }) {value = 1 : i32} : () -> ()
  return
}

// CHECK-LABEL: func @attr_then_region_wrong_attr(
func.func @attr_then_region_wrong_attr() {
  // CHECK: "test.attr_then_region"
  "test.attr_then_region"() ({
    "test.attr_then_region_body"() : () -> ()
  }) {value = 2 : i32} : () -> ()
  return
}

// CHECK-LABEL: func @results_then_region(
func.func @results_then_region() {
  // CHECK-NOT: test.results_then_region
  %0 = "test.results_then_region"() ({
    "test.results_then_region_body"() : () -> ()
  }) : () -> i32
  return
}

// CHECK-LABEL: func @results_then_region_no_result(
func.func @results_then_region_no_result() {
  // CHECK: "test.results_then_region"
  "test.results_then_region"() ({
    "test.results_then_region_body"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @wrap_body(
func.func @wrap_body() {
  // CHECK-NOT: test.wrap_old
  // CHECK: "test.wrap_new"() ({
  // CHECK-NEXT: "test.wrapped"
  // CHECK-NEXT: }) : () -> ()
  "test.wrap_old"() ({
    "test.wrapped"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @wrap_body_no_region(
func.func @wrap_body_no_region() {
  // CHECK: "test.wrap_old"() : () -> ()
  // CHECK-NOT: test.wrap_new
  "test.wrap_old"() : () -> ()
  return
}

// CHECK-LABEL: func @split_regions(
func.func @split_regions() {
  // CHECK-NOT: test.split_if
  // CHECK: "test.split_pair"() ({
  // CHECK-NEXT: "test.first"
  // CHECK-NEXT: }, {
  // CHECK-NEXT: "test.second"
  "test.split_if"() ({
    "test.first"() : () -> ()
  }, {
    "test.second"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @split_regions_one_region(
func.func @split_regions_one_region() {
  // CHECK: "test.split_if"
  // CHECK-NOT: test.split_pair
  "test.split_if"() ({
    "test.first"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @take_region_into_user(
func.func @take_region_into_user() {
  // CHECK: %[[SRC:.*]] = "test.tr_source"() ({
  // CHECK-NEXT: }) : () -> i32
  // CHECK-NEXT: "test.tr_dest"(%[[SRC]]) ({
  // CHECK-NEXT: "test.tr_payload"
  %0 = "test.tr_source"() ({
    "test.tr_payload"() : () -> ()
  }) : () -> i32
  "test.tr_dest"(%0) ({
  }) : (i32) -> ()
  return
}

// CHECK-LABEL: func @take_region_into_user_not_empty(
func.func @take_region_into_user_not_empty() {
  // CHECK: "test.tr_source"() ({
  // CHECK-NEXT: "test.tr_payload"
  %0 = "test.tr_source"() ({
    "test.tr_payload"() : () -> ()
  }) : () -> i32
  "test.tr_dest"(%0) ({
    "test.other"() : () -> ()
  }) : (i32) -> ()
  return
}

// CHECK-LABEL: func @move_block_into_user(
func.func @move_block_into_user() {
  // CHECK: %[[SRC:.*]] = "test.mb_source"() ({
  // CHECK-NEXT: }) : () -> i32
  // CHECK-NEXT: "test.mb_dest"(%[[SRC]]) ({
  // CHECK-NEXT: "test.mb_payload"
  %0 = "test.mb_source"() ({
    "test.mb_payload"() : () -> ()
  }) : () -> i32
  "test.mb_dest"(%0) ({
    "test.mb_dest_op"() : () -> ()
  }) : (i32) -> ()
  return
}

// CHECK-LABEL: func @move_block_into_user_no_dest_block(
func.func @move_block_into_user_no_dest_block() {
  // CHECK: "test.mb_source"() ({
  // CHECK-NEXT: "test.mb_payload"
  %0 = "test.mb_source"() ({
    "test.mb_payload"() : () -> ()
  }) : () -> i32
  "test.mb_dest"(%0) ({
  }) : (i32) -> ()
  return
}

// CHECK-LABEL: func @move_block_into_user_no_source_region(
func.func @move_block_into_user_no_source_region() {
  // CHECK: "test.mb_source"() : () -> i32
  %0 = "test.mb_source"() : () -> i32
  "test.mb_dest"(%0) ({
    "test.mb_dest_op"() : () -> ()
  }) : (i32) -> ()
  return
}

// CHECK-LABEL: func @move_labeled_block(
func.func @move_labeled_block() {
  // CHECK: %[[SRC:.*]] = "test.mb_outer"() ({
  // CHECK-NEXT: }) : () -> i32
  // CHECK-NEXT: "test.mb_label_dest"(%[[SRC]]) ({
  // CHECK-NEXT: "test.mb_inner"
  %0 = "test.mb_outer"() ({
    "test.mb_inner"() : () -> ()
  }) : () -> i32
  "test.mb_label_dest"(%0) ({
    "test.mb_dest_op"() : () -> ()
  }) : (i32) -> ()
  return
}

// CHECK-LABEL: func @inline_with_terminator(
func.func @inline_with_terminator() {
  // CHECK: "test.inline_source"() ({
  // CHECK-NEXT: }) : () -> ()
  // CHECK-NEXT: "test.inline_dest"() ({
  // CHECK-NEXT: ^bb0(%[[IV:.*]]: i32):
  // CHECK-NEXT: "test.work"
  // CHECK-NEXT: "test.new_terminator"(%[[IV]]) : (i32) -> ()
  // CHECK-NOT: test.old_terminator
  "test.inline_wrapper"() ({
    "test.inline_source"() ({
    ^bb0(%arg0: i32):
      "test.work"() : () -> ()
      "test.old_terminator"() : () -> ()
    }) : () -> ()
    "test.inline_dest"() ({
    ^bb0:
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @inline_with_terminator_no_terminator(
func.func @inline_with_terminator_no_terminator() {
  // CHECK: "test.inline_source"() ({
  // CHECK-NEXT: ^bb0
  // CHECK-NEXT: "test.work"
  "test.inline_wrapper"() ({
    "test.inline_source"() ({
    ^bb0(%arg0: i32):
      "test.work"() : () -> ()
    }) : () -> ()
    "test.inline_dest"() ({
    ^bb0:
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @inline_with_terminator_dest_block_has_arg(
func.func @inline_with_terminator_dest_block_has_arg() {
  // CHECK: "test.inline_source"() ({
  // CHECK-NEXT: ^bb0
  // CHECK-NEXT: "test.work"
  "test.inline_wrapper"() ({
    "test.inline_source"() ({
    ^bb0(%arg0: i32):
      "test.work"() : () -> ()
      "test.old_terminator"() : () -> ()
    }) : () -> ()
    "test.inline_dest"() ({
    ^bb0(%arg1: i32):
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @single_block(
func.func @single_block() {
  // CHECK-NOT: test.single_block
  "test.single_block"() ({
    "test.single_block_body"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @single_block_two_blocks(
func.func @single_block_two_blocks() {
  // CHECK: "test.single_block"
  "test.single_block"() ({
    "test.single_block_body"() : () -> ()
    "test.br"()[^bb1] : () -> ()
  ^bb1:
    "test.other"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @single_block_two_regions(
func.func @single_block_two_regions() {
  // CHECK: "test.single_block"
  "test.single_block"() ({
    "test.single_block_body"() : () -> ()
  }, {
    "test.other"() : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @two_regions_zero_regions(
func.func @two_regions_zero_regions() {
  // CHECK: "test.two_regions"() : () -> ()
  "test.two_regions"() : () -> ()
  return
}

// CHECK-LABEL: func @two_regions_one_region(
func.func @two_regions_one_region() {
  // CHECK: "test.two_regions"() ({
  "test.two_regions"() ({
  }) : () -> ()
  return
}

// CHECK-LABEL: func @two_regions_two_regions(
func.func @two_regions_two_regions() {
  // CHECK-NOT: test.two_regions
  "test.two_regions"() ({
  }, {
  }) : () -> ()
  return
}

// CHECK-LABEL: func @move_block_from_region(
func.func @move_block_from_region() {
  // CHECK: %[[SRC:.*]] = "test.mb_reg_src"() ({
  // CHECK-NEXT: "test.first"
  // CHECK-NEXT: }, {
  // CHECK-NEXT: }) : () -> i32
  // CHECK-NEXT: "test.mb_reg_dest"(%[[SRC]]) ({
  // CHECK-NEXT: "test.second"
  // CHECK-NEXT: }) : (i32) -> ()
  %0 = "test.mb_reg_src"() ({
    "test.first"() : () -> ()
  }, {
    "test.second"() : () -> ()
  }) : () -> i32
  "test.mb_reg_dest"(%0) ({
    "test.existing"() : () -> ()
  }) : (i32) -> ()
  return
}

// CHECK-LABEL: func @sibling_block_arg_order(
func.func @sibling_block_arg_order() {
  // CHECK-NOT: test.sib_outer
  "test.sib_outer"() ({
    "test.sib_user"() : () -> i32
    "test.sib_inner"() ({
    ^bb0(%arg0: i32):
    }) : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func @sibling_block_arg_order_mismatch(
func.func @sibling_block_arg_order_mismatch() {
  // CHECK: "test.sib_outer"
  "test.sib_outer"() ({
    "test.sib_user"() : () -> f32
    "test.sib_inner"() ({
    ^bb0(%arg0: i32):
    }) : () -> ()
  }) : () -> ()
  return
}
