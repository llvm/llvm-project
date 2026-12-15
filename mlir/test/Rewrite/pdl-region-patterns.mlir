// RUN: mlir-opt %s -test-pdl-bytecode-pass -split-input-file | FileCheck %s

// Tests region and block rewrites written in PDL, lowered to the interpreter
// by the PDL-to-PDLInterp conversion when the patterns are frozen.

// Take the region of the root into a new op created with one empty region.
module @patterns {
  pdl.pattern : benefit(1) {
    %root = operation "test.src"
    %r = pdl.region 0 of %root
    rewrite %root {
      %new = operation "test.wrapper" regions(1) before %root
      %nr = pdl.region 0 of %new
      take_region %r before %nr
      erase %root
    }
  }
}

// CHECK-LABEL: test.take_region_into_new_op
// CHECK: "test.wrapper"() ({
// CHECK-NEXT:   "test.x"() : () -> ()
// CHECK-NEXT: }) : () -> ()
// CHECK-NOT: test.src
module @ir attributes { test.take_region_into_new_op } {
  "test.src"() ({
    "test.x"() : () -> ()
  }) : () -> ()
}

// -----

// Move the body of `test.wrap` to the start of the enclosing region, and
// replace its terminator in place inside the moved block. The old entry block
// is left empty and unreachable, and the greedy driver erases it.
module @patterns {
  pdl.pattern : benefit(1) {
    %container = operation "test.container"
    %cr = pdl.region 0 of %container
    %cb = pdl.block 0 of %cr
    %wrap = operation "test.wrap" in %cb
    %r = pdl.region 0 of %wrap
    %b = pdl.block 0 of %r args(0)
    %yield = operation "test.yield" in %b
    rewrite %wrap {
      move_block %b before %cb
      %term = operation "test.new_term" before %yield
      replace %yield with %term
      erase %wrap
    }
  }
}

// CHECK-LABEL: test.replace_terminator_in_moved_block
// CHECK: "test.container"() ({
// CHECK-NEXT:   "test.body"() : () -> ()
// CHECK-NEXT:   "test.new_term"() : () -> ()
// CHECK-NEXT: }) : () -> ()
module @ir attributes { test.replace_terminator_in_moved_block } {
  "test.container"() ({
    "test.wrap"() ({
      "test.body"() : () -> ()
      "test.yield"() : () -> ()
    }) : () -> ()
  }) : () -> ()
}

// -----

// Outer-rooted pattern matching a user nested in a deeper region connected only
// via `pdl.block_arg` (without `in %block`).
module @patterns {
  pdl.pattern : benefit(1) {
    %outer = operation "test.outer"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r args(1)
    %arg = pdl.block_arg 0 of %b
    %use = operation "test.use"(%arg : !pdl.value)
    rewrite %outer {
      %new = operation "test.replaced_use"(%arg : !pdl.value) before %use
      replace %use with %new
    }
  }
}

// CHECK-LABEL: test.block_arg_nested_user
// CHECK: "test.outer"() ({
// CHECK-NEXT: ^bb0(%[[ARG:.*]]: i32):
// CHECK-NEXT:   "test.nested"() ({
// CHECK-NEXT:     "test.replaced_use"(%[[ARG]]) : (i32) -> ()
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }) : () -> ()
// CHECK-NOT: test.use
module @ir attributes { test.block_arg_nested_user } {
  "test.outer"() ({
  ^bb0(%arg0: i32):
    "test.nested"() ({
      "test.use"(%arg0) : (i32) -> ()
    }) : () -> ()
  }) : () -> ()
}

// -----

// Outer-rooted pattern extracting variadic `pdl.block_args` and forwarding them
// into a new operation.
module @patterns {
  pdl.pattern : benefit(1) {
    %outer = operation "test.src_args"
    %r = pdl.region 0 of %outer
    %b = pdl.block 0 of %r args(at_least 1)
    %first = pdl.block_arg 0 of %b
    %rest = pdl.block_args 1 of %b -> !pdl.range<value>
    %use = operation "test.consume"(%first, %rest : !pdl.value, !pdl.range<value>) in %b
    rewrite %outer {
      %new = operation "test.consumed"(%rest : !pdl.range<value>) before %use
      replace %use with %new
    }
  }
}

// CHECK-LABEL: test.block_args_e2e
// CHECK: "test.src_args"() ({
// CHECK-NEXT: ^bb0(%{{.*}}: i32, %[[A1:.*]]: f32, %[[A2:.*]]: i64):
// CHECK-NEXT:   "test.consumed"(%[[A1]], %[[A2]]) : (f32, i64) -> ()
// CHECK-NEXT: }) : () -> ()
// CHECK-NOT: test.consume
module @ir attributes { test.block_args_e2e } {
  "test.src_args"() ({
  ^bb0(%arg0: i32, %arg1: f32, %arg2: i64):
    "test.consume"(%arg0, %arg1, %arg2) : (i32, f32, i64) -> ()
  }) : () -> ()
}

// -----

// End-to-end pattern using a native constraint returning `!pdl.region` and
// `!pdl.block`, navigating into the returned block and matching an inner op.
module @patterns {
  pdl.pattern : benefit(1) {
    %outer = operation "test.native_outer"
    %r, %b = apply_native_constraint "op_constr_return_region_block"(%outer : !pdl.operation) : !pdl.region, !pdl.block
    %arg = pdl.block_arg 0 of %b
    %inner = operation "test.native_inner"(%arg : !pdl.value) in %b
    rewrite %outer {
      %new = operation "test.native_done"(%arg : !pdl.value) before %inner
      replace %inner with %new
    }
  }
}

// CHECK-LABEL: test.native_constraint_region_block_e2e
// CHECK: "test.native_outer"() ({
// CHECK-NEXT: ^bb0(%[[A0:.*]]: i32):
// CHECK-NEXT:   "test.native_done"(%[[A0]]) : (i32) -> ()
// CHECK-NEXT: }) : () -> ()
// CHECK-NOT: test.native_inner
module @ir attributes { test.native_constraint_region_block_e2e } {
  "test.native_outer"() ({
  ^bb0(%arg0: i32):
    "test.native_inner"(%arg0) : (i32) -> ()
  }) : () -> ()
}

// -----

// Negative test: wrong block argument count must not match.
module @patterns {
  pdl.pattern : benefit(1) {
    %root = operation "test.arg_count_op"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r args(2)
    rewrite %root {
      erase %root
    }
  }
}

// CHECK-LABEL: test.neg_wrong_block_arg_count
// CHECK: "test.arg_count_op"() ({
// CHECK-NEXT: ^bb0(%{{.*}}: i32):
module @ir attributes { test.neg_wrong_block_arg_count } {
  "test.arg_count_op"() ({
  ^bb0(%arg0: i32):
    "test.body"() : () -> ()
  }) : () -> ()
}

// -----

// Negative test: non-empty region must fail `empty`, while an empty region
// matches.
module @patterns {
  pdl.pattern : benefit(1) {
    %root = operation "test.empty_check"
    %r = pdl.region 0 of %root empty
    rewrite %root {
      erase %root
    }
  }
}

// CHECK-LABEL: test.neg_non_empty_region
// CHECK: "test.empty_check"() ({
// CHECK-NEXT:   "test.keep"() : () -> ()
// CHECK-NEXT: }) : () -> ()
// CHECK-NOT: "test.empty_check"() ({
module @ir attributes { test.neg_non_empty_region } {
  "test.empty_check"() ({
    "test.keep"() : () -> ()
  }) : () -> ()
  "test.empty_check"() ({
  }) : () -> ()
}

// -----

// Negative test: upward `get_parent_op` traversal reaching the top-level
// module (where `get_parent_op` returns null) must fail cleanly without
// matching.
module @patterns {
  pdl.pattern : benefit(1) {
    %top = operation
    %tr = pdl.region 0 of %top
    %tb = pdl.block 0 of %tr
    %outer = operation in %tb
    %or = pdl.region 0 of %outer
    %ob = pdl.block 0 of %or
    %mid = operation in %ob
    %mr = pdl.region 0 of %mid
    %mb = pdl.block 0 of %mr
    %inner = operation "test.inner" in %mb
    rewrite %inner {
      erase %inner
    }
  }
}

// CHECK-LABEL: test.neg_null_parent_op
// CHECK: "test.inner"() : () -> ()
module @ir attributes { test.neg_null_parent_op } {
  "test.inner"() : () -> ()
}

// -----

// Negative test: operation in block 0 must not match a pattern requiring it to
// be in block 1.
module @patterns {
  pdl.pattern : benefit(1) {
    %outer = operation "test.two_blocks"
    %r = pdl.region 0 of %outer
    %b1 = pdl.block 1 of %r
    %inner = operation "test.target" in %b1
    rewrite %inner {
      %new = operation "test.matched"
      replace %inner with %new
    }
  }
}

// CHECK-LABEL: test.neg_wrong_parent_block
// CHECK: "test.two_blocks"() ({
// CHECK-NEXT:   "test.target"() : () -> ()
// CHECK-NEXT:   "test.br"()[^bb1] : () -> ()
// CHECK-NEXT: ^bb1:
// CHECK-NEXT:   "test.matched"() : () -> ()
// CHECK-NEXT:   "test.ret"() : () -> ()
// CHECK-NEXT: }) : () -> ()
module @ir attributes { test.neg_wrong_parent_block } {
  "test.two_blocks"() ({
    "test.target"() : () -> ()
    "test.br"() [^bb1] : () -> ()
  ^bb1:
    "test.target"() : () -> ()
    "test.ret"() : () -> ()
  }) : () -> ()
}

// -----

// Negative test: an unused `pdl.block_args` still requires the argument index
// to be in range. Frozen pattern sets erase trivially dead ops before lowering,
// so this checks that block argument ops are not considered dead.
module @patterns {
  pdl.pattern : benefit(1) {
    %root = operation "test.args_op"
    %r = pdl.region 0 of %root
    %b = pdl.block 0 of %r
    %rest = pdl.block_args 1 of %b -> !pdl.range<value>
    rewrite %root {
      %new = operation "test.matched"
      replace %root with %new
    }
  }
}

// CHECK-LABEL: test.neg_unused_block_args_out_of_range
// CHECK: "test.matched"() : () -> ()
// CHECK: "test.args_op"() ({
// CHECK-NEXT: "test.body"() : () -> ()
module @ir attributes { test.neg_unused_block_args_out_of_range } {
  "test.args_op"() ({
  ^bb0(%arg0: i32):
    "test.body"() : () -> ()
  }) : () -> ()
  "test.args_op"() ({
    "test.body"() : () -> ()
  }) : () -> ()
}

// -----

// An inner-rooted pattern that reaches up three enclosing ops and then follows
// an operand of the outermost one. Every check on that operand must wait for
// the `is_not_null` guards of the enclosing ops; for the top-level root below,
// the third enclosing op does not exist.
module @patterns {
  pdl.pattern : benefit(1) {
    %defTypes = pdl.types
    %def = operation "test.def" -> (%defTypes : !pdl.range<type>)
    %v = pdl.result 0 of %def
    %outer = operation(%v : !pdl.value)
    %r0 = pdl.region 0 of %outer
    %b0 = pdl.block 0 of %r0
    %mid = operation in %b0
    %r1 = pdl.region 0 of %mid
    %b1 = pdl.block 0 of %r1
    %inner = operation in %b1
    %r2 = pdl.region 0 of %inner
    %b2 = pdl.block 0 of %r2
    %root = operation "test.root" in %b2
    rewrite %root {
      %new = operation "test.matched"
      replace %root with %new
    }
  }
}

// CHECK-LABEL: test.null_enclosing_op_guard
// CHECK: "test.outer"(%{{.*}}) ({
// CHECK-NEXT: "test.mid"() ({
// CHECK-NEXT: "test.inner"() ({
// CHECK-NEXT: "test.matched"() : () -> ()
// CHECK: "test.root"() : () -> ()
module @ir attributes { test.null_enclosing_op_guard } {
  %0 = "test.def"() : () -> i32
  "test.outer"(%0) ({
    "test.mid"() ({
      "test.inner"() ({
        "test.root"() : () -> ()
      }) : () -> ()
    }) : () -> ()
  }) : (i32) -> ()
  "test.root"() : () -> ()
}

// -----

// `%guard` is bound only by `%use` being placed in its block, and `%use` is
// connected through the loop's block argument; neither appears in the rewrite.
module @patterns {
  pdl.pattern : benefit(1) {
    %loop = operation "test.loop"
    %lr = pdl.region 0 of %loop
    %lb = pdl.block 0 of %lr
    %iv = pdl.block_arg 0 of %lb
    %guard = operation "test.guard"
    %gr = pdl.region 0 of %guard
    %gb = pdl.block 0 of %gr
    %use = operation "test.use"(%iv : !pdl.value) in %gb
    rewrite %loop {
      %new = operation "test.matched"
      replace %loop with %new
    }
  }
}

// CHECK-LABEL: test.guarded_block_arg_use
// CHECK: "test.matched"() : () -> ()
// CHECK: "test.loop"() ({
// CHECK-NEXT: ^bb0(%{{.*}}: index):
// CHECK-NEXT: "test.use"
module @ir attributes { test.guarded_block_arg_use } {
  "test.loop"() ({
  ^bb0(%i: index):
    "test.guard"() ({
      "test.use"(%i) : (index) -> ()
    }) : () -> ()
  }) : () -> ()
  "test.loop"() ({
  ^bb0(%i: index):
    "test.use"(%i) : (index) -> ()
  }) : () -> ()
}
