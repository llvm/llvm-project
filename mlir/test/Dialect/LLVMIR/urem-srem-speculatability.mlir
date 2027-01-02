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

// Unknown dividend and runtime divisor => must NOT hoist.
// CHECK-LABEL: func.func @sdiv_no_hoist_unknown_dividend
// CHECK: scf.for
// CHECK:   llvm.sdiv
// CHECK:   scf.yield
func.func @sdiv_no_hoist_unknown_dividend(%a: i32, %d: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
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

// -----

// Constant dividend and divisor with signed range [-4, -1].
// The divisor cannot be zero, so sdiv can be hoisted.

// CHECK-LABEL: func.func @sdiv_hoist_negative_range
// CHECK: %[[Q:.*]] = llvm.sdiv
// CHECK: scf.for
// CHECK: scf.yield %[[Q]]

func.func @sdiv_hoist_negative_range(%n: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant 8 : i8
  %d = test.with_bounds <
    umin = 252 : ui8, umax = 255 : ui8,
    smin = -4 : si8, smax = -1 : si8
  > : i8
  %init = arith.constant 0 : i8

  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i8) {
    %q = llvm.sdiv %a, %d : i8
    scf.yield %q : i8
  }

  return %r : i8
}

// -----

// Constant dividend and divisor with signed range [-4, -1].
// The divisor cannot be zero, so srem can be hoisted.

// CHECK-LABEL: func.func @srem_hoist_negative_range
// CHECK: %[[R:.*]] = llvm.srem
// CHECK: scf.for
// CHECK: scf.yield %[[R]]

func.func @srem_hoist_negative_range(%n: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant 8 : i8
  %d = test.with_bounds <
    umin = 252 : ui8, umax = 255 : ui8,
    smin = -4 : si8, smax = -1 : si8
  > : i8
  %init = arith.constant 0 : i8

  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i8) {
    %rem = llvm.srem %a, %d : i8
    scf.yield %rem : i8
  }

  return %r : i8
}

// -----

// INT_MIN dividend and divisor range includes -1.
// sdiv may overflow, so it must NOT be hoisted.

// CHECK-LABEL: func.func @sdiv_no_hoist_int_min_negative_range
// CHECK: scf.for
// CHECK: llvm.sdiv

func.func @sdiv_no_hoist_int_min_negative_range(%n: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant -128 : i8
  %d = test.with_bounds <
    umin = 252 : ui8, umax = 255 : ui8,
    smin = -4 : si8, smax = -1 : si8
  > : i8
  %init = arith.constant 0 : i8

  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i8) {
    %q = llvm.sdiv %a, %d : i8
    scf.yield %q : i8
  }

  return %r : i8
}

// -----

// INT_MIN dividend and divisor range includes -1.
// srem may overflow, so it must NOT be hoisted.

// CHECK-LABEL: func.func @srem_no_hoist_int_min_negative_range
// CHECK: scf.for
// CHECK: llvm.srem

func.func @srem_no_hoist_int_min_negative_range(%n: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant -128 : i8
  %d = test.with_bounds <
    umin = 252 : ui8, umax = 255 : ui8,
    smin = -4 : si8, smax = -1 : si8
  > : i8
  %init = arith.constant 0 : i8

  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i8) {
    %rem = llvm.srem %a, %d : i8
    scf.yield %rem : i8
  }

  return %r : i8
}
