// Regression test for the lowering of affine ceildiv at the boundaries of the
// index range. A non-positive dividend must not be negated internally: negating
// the minimum signed value overflows and flips the sign of the result.
// Affine division requires a positive divisor, so only positive divisors are
// exercised.

// RUN: mlir-opt %s --lower-affine --convert-to-llvm | \
// RUN:   mlir-runner -e entry --entry-point-result=void \
// RUN:     --shared-libs=%mlir_c_runner_utils | \
// RUN:   FileCheck %s --match-full-lines

#ceildiv_5 = affine_map<(d0) -> (d0 ceildiv 5)>
#ceildiv = affine_map<(d0)[s0] -> (d0 ceildiv s0)>

// Same constant-divisor form as the original reproducer.
func.func @check_ceildiv_const_5(%lhs: index) -> () {
  %res = affine.apply #ceildiv_5(%lhs)
  %res_i64 = arith.index_cast %res : index to i64
  vector.print %res_i64 : i64
  return
}

func.func @check_ceildiv(%lhs: index, %rhs: index) -> () {
  %res = affine.apply #ceildiv(%lhs)[%rhs]
  %res_i64 = arith.index_cast %res : index to i64
  vector.print %res_i64 : i64
  return
}

func.func @entry() {
  %int_min = arith.constant -9223372036854775808 : index
  %int_min_plus_1 = arith.constant -9223372036854775807 : index
  %int_max = arith.constant 9223372036854775807 : index
  %minus_one = arith.constant -1 : index
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %five = arith.constant 5 : index

  // INT64_MIN ceildiv 5 = -1844674407370955161. A lowering that negates
  // INT64_MIN to compute the dividend wraps and flips the sign of the result.
  // CHECK: -1844674407370955161
  func.call @check_ceildiv_const_5(%int_min) : (index) -> ()

  // Divisor 1: the quotient equals the dividend.
  // CHECK-NEXT: -9223372036854775808
  func.call @check_ceildiv(%int_min, %one) : (index, index) -> ()
  // CHECK-NEXT: 9223372036854775807
  func.call @check_ceildiv(%int_max, %one) : (index, index) -> ()

  // Divisor 2: division at both ends of the range.
  // CHECK-NEXT: -4611686018427387904
  func.call @check_ceildiv(%int_min, %two) : (index, index) -> ()
  // CHECK-NEXT: 4611686018427387904
  func.call @check_ceildiv(%int_max, %two) : (index, index) -> ()

  // Divisor 5: rounding towards positive infinity, including the values just
  // around zero.
  // CHECK-NEXT: -1844674407370955161
  func.call @check_ceildiv(%int_min_plus_1, %five) : (index, index) -> ()
  // CHECK-NEXT: 1844674407370955162
  func.call @check_ceildiv(%int_max, %five) : (index, index) -> ()
  // CHECK-NEXT: 0
  func.call @check_ceildiv(%minus_one, %five) : (index, index) -> ()
  // CHECK-NEXT: 0
  func.call @check_ceildiv(%zero, %five) : (index, index) -> ()
  // CHECK-NEXT: 1
  func.call @check_ceildiv(%one, %five) : (index, index) -> ()

  // Largest positive divisor.
  // CHECK-NEXT: -1
  func.call @check_ceildiv(%int_min, %int_max) : (index, index) -> ()
  // CHECK-NEXT: 1
  func.call @check_ceildiv(%int_max, %int_max) : (index, index) -> ()
  return
}
