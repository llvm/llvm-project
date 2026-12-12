// RUN: mlir-opt %s -loop-invariant-code-motion -split-input-file \
// RUN:   | FileCheck %s

// Unproven divisor => must NOT hoist.
// CHECK-LABEL: func.func @urem_no_hoist
// CHECK: scf.for
// CHECK:   llvm.urem
// CHECK:   scf.yield
func.func @urem_no_hoist(%a: i32, %b: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.urem %a, %b : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Constant 7 => hoist is legal.
// CHECK-LABEL: func.func @urem_hoist_constant
// CHECK: %[[Q:.*]] = llvm.urem
// CHECK: scf.for
// CHECK: scf.yield %[[Q]]
func.func @urem_hoist_constant(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant 7 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.urem %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Constant 0 => must NOT hoist.
// CHECK-LABEL: func.func @urem_no_hoist_zero
// CHECK: scf.for
// CHECK:   llvm.urem
// CHECK:   scf.yield
func.func @urem_no_hoist_zero(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant 0 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.urem %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Unproven divisor => must NOT hoist.
// CHECK-LABEL: func.func @srem_no_hoist
// CHECK: scf.for
// CHECK:   llvm.srem
// CHECK:   scf.yield
func.func @srem_no_hoist(%a: i32, %b: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.srem %a, %b : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Constant 7 => hoist is legal.
// CHECK-LABEL: func.func @srem_hoist_constant
// CHECK: %[[Q:.*]] = llvm.srem
// CHECK: scf.for
// CHECK: scf.yield %[[Q]]
func.func @srem_hoist_constant(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant 7 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.srem %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Constant 0 => must NOT hoist.
// CHECK-LABEL: func.func @srem_no_hoist_zero
// CHECK: scf.for
// CHECK:   llvm.srem
// CHECK:   scf.yield
func.func @srem_no_hoist_zero(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant 0 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.srem %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Unknown dividend with constant -1 => must NOT hoist (dividend could be
// INT_MIN).
// CHECK-LABEL: func.func @srem_no_hoist_neg_one
// CHECK: scf.for
// CHECK:   llvm.srem
// CHECK:   scf.yield
func.func @srem_no_hoist_neg_one(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant -1 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.srem %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Constant dividend 8, divisor -1 => hoist is legal (8 % -1 cannot overflow).
// CHECK-LABEL: func.func @srem_hoist_const_dividend_neg_one
// CHECK: %[[Q:.*]] = llvm.srem
// CHECK: scf.for
// CHECK: scf.yield %[[Q]]
func.func @srem_hoist_const_dividend_neg_one(%n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant 8 : i32
  %d = arith.constant -1 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.srem %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// INT_MIN % -1 overflows => must NOT hoist.
// CHECK-LABEL: func.func @srem_no_hoist_int_min_neg_one
// CHECK: scf.for
// CHECK:   llvm.srem
// CHECK:   scf.yield
func.func @srem_no_hoist_int_min_neg_one(%n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant -2147483648 : i32
  %d = arith.constant -1 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.srem %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Constant dividend 8, divisor -1 => hoisting is legal.
// CHECK-LABEL: func.func @sdiv_hoist_const_dividend_neg_one
// CHECK: %[[Q:.*]] = llvm.sdiv
// CHECK: scf.for
// CHECK: scf.yield %[[Q]]
func.func @sdiv_hoist_const_dividend_neg_one(%n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant 8 : i32
  %d = arith.constant -1 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.sdiv %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// INT_MIN / -1 => must NOT hoist.
// CHECK-LABEL: func.func @sdiv_no_hoist_int_min_neg_one
// CHECK: scf.for
// CHECK: llvm.sdiv
func.func @sdiv_no_hoist_int_min_neg_one(%n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant -2147483648 : i32
  %d = arith.constant -1 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.sdiv %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Unknown dividend, divisor -1 => must NOT hoist.
// CHECK-LABEL: func.func @sdiv_no_hoist_unknown_dividend
// CHECK: scf.for
// CHECK: llvm.sdiv
func.func @sdiv_no_hoist_unknown_dividend(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant -1 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.sdiv %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}

// -----

// Divisor zero => must NOT hoist.
// CHECK-LABEL: func.func @sdiv_no_hoist_zero
// CHECK: scf.for
// CHECK: llvm.sdiv
func.func @sdiv_no_hoist_zero(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant 0 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.sdiv %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}
// -----

// Unknown dividend, divisor 2 => hoisting is legal.
// CHECK-LABEL: func.func @sdiv_hoist_unknown_dividend_divisor_two
// CHECK: %[[Q:.*]] = llvm.sdiv
// CHECK: scf.for
// CHECK: scf.yield %[[Q]]
func.func @sdiv_hoist_unknown_dividend_divisor_two(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d = arith.constant 2 : i32
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %q = llvm.sdiv %a, %d : i32
    scf.yield %q : i32
  }
  return %r : i32
}
