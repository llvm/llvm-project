// RUN: mlir-opt --split-input-file --test-int-divisibility-analysis %s | FileCheck %s

// CHECK-LABEL: @constant
func.func @constant() -> index {
  %0 = arith.constant 8 : index
  // CHECK: divisibility = "udiv = 8, sdiv = 8"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @muli_constant
func.func @muli_constant(%arg0 : index) -> index {
  %c4 = arith.constant 4 : index
  %0 = arith.muli %arg0, %c4 : index
  // CHECK: divisibility = "udiv = 4, sdiv = 4"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @addi_gcd_of_muli_operands
func.func @addi_gcd_of_muli_operands(%arg0 : index, %arg1 : index) -> index {
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %a = arith.muli %arg0, %c8 : index
  %b = arith.muli %arg1, %c12 : index
  %0 = arith.addi %a, %b : index
  // gcd(8, 12) = 4.
  // CHECK: divisibility = "udiv = 4, sdiv = 4"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @addi_same_divisibility
func.func @addi_same_divisibility(%arg0 : index, %arg1 : index) -> index {
  %c16 = arith.constant 16 : index
  %a = arith.muli %arg0, %c16 : index
  %b = arith.muli %arg1, %c16 : index
  %0 = arith.addi %a, %b : index
  // CHECK: divisibility = "udiv = 16, sdiv = 16"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @affine_apply_mul
func.func @affine_apply_mul(%arg0 : index) -> index {
  %c2 = arith.constant 2 : index
  %seed = arith.muli %arg0, %c2 : index
  %0 = affine.apply affine_map<(d0) -> (d0 * 16)>(%seed)
  // 2 * 16 = 32.
  // CHECK: divisibility = "udiv = 32, sdiv = 32"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @affine_apply_mul_then_floordiv
func.func @affine_apply_mul_then_floordiv(%arg0 : index) -> index {
  %0 = affine.apply affine_map<(d0) -> (d0 * 16)>(%arg0)
  %1 = affine.apply affine_map<(d0) -> (d0 floordiv 4)>(%0)
  // 16 floordiv 4 = 4.
  // CHECK: divisibility = "udiv = 4, sdiv = 4"
  %2 = "test.int_divisibility"(%1) : (index) -> index
  return %2 : index
}

// -----

// CHECK-LABEL: @affine_apply_mod_zero
func.func @affine_apply_mod_zero(%arg0 : index) -> index {
  %0 = affine.apply affine_map<(d0) -> (d0 * 16)>(%arg0)
  %1 = affine.apply affine_map<(d0) -> (d0 mod 16)>(%0)
  // 16 % 16 == 0, so x mod 16 is always 0 -> divisibility 0 (lattice top).
  // CHECK: divisibility = "udiv = 0, sdiv = 0"
  %2 = "test.int_divisibility"(%1) : (index) -> index
  return %2 : index
}

// -----

// CHECK-LABEL: @affine_apply_constant
func.func @affine_apply_constant() -> index {
  %0 = affine.apply affine_map<() -> (64)>()
  // CHECK: divisibility = "udiv = 64, sdiv = 64"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @scf_for_constant_step
func.func @scf_for_constant_step() {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c8 = arith.constant 8 : index
  scf.for %iv = %c0 to %c64 step %c8 {
    // CHECK: divisibility = "udiv = 8, sdiv = 8"
    %0 = "test.int_divisibility"(%iv) : (index) -> index
  }
  return
}

// -----

// CHECK-LABEL: @scf_for_nontrivial_gcd
func.func @scf_for_nontrivial_gcd() {
  %c12 = arith.constant 12 : index
  %c100 = arith.constant 100 : index
  %c18 = arith.constant 18 : index
  scf.for %iv = %c12 to %c100 step %c18 {
    // gcd(12, 18) = 6.
    // CHECK: divisibility = "udiv = 6, sdiv = 6"
    %0 = "test.int_divisibility"(%iv) : (index) -> index
  }
  return
}

// -----

// CHECK-LABEL: @scf_for_coprime
func.func @scf_for_coprime() {
  %c15 = arith.constant 15 : index
  %c100 = arith.constant 100 : index
  %c8 = arith.constant 8 : index
  scf.for %iv = %c15 to %c100 step %c8 {
    // gcd(15, 8) = 1.
    // CHECK: divisibility = "udiv = 1, sdiv = 1"
    %0 = "test.int_divisibility"(%iv) : (index) -> index
  }
  return
}

// -----

// CHECK-LABEL: @affine_apply_mul_plus_const
func.func @affine_apply_mul_plus_const(%arg0 : index) -> index {
  %c4 = arith.constant 4 : index
  %seed = arith.muli %arg0, %c4 : index
  %0 = affine.apply affine_map<(d0) -> (d0 * 8 + 16)>(%seed)
  // seed has udiv = 4, multiplied by 8 -> 32, then +16. gcd(32,16) = 16.
  // CHECK: divisibility = "udiv = 16, sdiv = 16"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @divui_constant
func.func @divui_constant(%arg0 : index) -> index {
  %c8 = arith.constant 8 : index
  %c2 = arith.constant 2 : index
  %seed = arith.muli %arg0, %c8 : index
  %0 = arith.divui %seed, %c2 : index
  // CHECK: divisibility = "udiv = 4, sdiv = 4"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// CHECK-LABEL: @divui_zero_divisor
func.func @divui_zero_divisor() -> index {
  %c10 = arith.constant 10 : index
  %c0 = arith.constant 0 : index
  %0 = arith.divui %c10, %c0 : index
  // Division by zero is undefined, so nothing is inferred.
  // CHECK: divisibility = "uninitialized"
  %1 = "test.int_divisibility"(%0) : (index) -> index
  return %1 : index
}

// -----

// The lower bound first has divisibility 8, then gcd(8, 12) = 4.
// The IV must be revisited when the lower bound changes.
// CHECK-LABEL: @scf_for_changing_lower_bound
func.func @scf_for_changing_lower_bound(%cond: i1) {
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %lb = scf.if %cond -> index {
    scf.yield %c8 : index
  } else {
    %late = scf.execute_region -> index {
      scf.yield %c12 : index
    }
    scf.yield %late : index
  }
  // CHECK: divisibility = "udiv = 4, sdiv = 4"
  %bound = "test.int_divisibility"(%lb) : (index) -> index
  scf.for %iv = %lb to %c64 step %c16 {
    // CHECK: divisibility = "udiv = 4, sdiv = 4"
    %checked = "test.int_divisibility"(%iv) : (index) -> index
  }
  return
}

// -----

// The step first has divisibility 8, then gcd(8, 12) = 4.
// The IV must be revisited when the step changes.
// CHECK-LABEL: @scf_for_changing_step
func.func @scf_for_changing_step(%cond: i1) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %c64 = arith.constant 64 : index
  %step = scf.if %cond -> index {
    scf.yield %c8 : index
  } else {
    %late = scf.execute_region -> index {
      scf.yield %c12 : index
    }
    scf.yield %late : index
  }
  // CHECK: divisibility = "udiv = 4, sdiv = 4"
  %bound = "test.int_divisibility"(%step) : (index) -> index
  scf.for %iv = %c0 to %c64 step %step {
    // CHECK: divisibility = "udiv = 4, sdiv = 4"
    %checked = "test.int_divisibility"(%iv) : (index) -> index
  }
  return
}

// -----

// CHECK-LABEL: @addi_wrapping
func.func @addi_wrapping(%x : i8, %y : i8) -> i8 {
  %c12 = arith.constant 12 : i8
  %c18 = arith.constant 18 : i8
  %a = arith.muli %x, %c12 : i8
  %b = arith.muli %y, %c18 : i8
  %0 = arith.addi %a, %b : i8
  // gcd(12, 18) = 6, but wrapping keeps only the power-of-two part.
  // CHECK: divisibility = "udiv = 2, sdiv = 2"
  %1 = "test.int_divisibility"(%0) : (i8) -> i8
  return %1 : i8
}

// -----

// CHECK-LABEL: @subi_wrapping
func.func @subi_wrapping(%x : i8, %y : i8) -> i8 {
  %c12 = arith.constant 12 : i8
  %c18 = arith.constant 18 : i8
  %a = arith.muli %x, %c12 : i8
  %b = arith.muli %y, %c18 : i8
  %0 = arith.subi %a, %b : i8
  // gcd(12, 18) = 6, but wrapping keeps only the power-of-two part.
  // CHECK: divisibility = "udiv = 2, sdiv = 2"
  %1 = "test.int_divisibility"(%0) : (i8) -> i8
  return %1 : i8
}

// -----

// CHECK-LABEL: @addi_nuw
func.func @addi_nuw() -> i8 {
  %c12 = arith.constant 12 : i8
  %c18 = arith.constant 18 : i8
  %0 = arith.addi %c12, %c18 overflow<nuw> : i8
  // gcd(12, 18) = 6; nuw keeps the full unsigned divisor, signed reduces to 2.
  // CHECK: divisibility = "udiv = 6, sdiv = 2"
  %1 = "test.int_divisibility"(%0) : (i8) -> i8
  return %1 : i8
}

// -----

// CHECK-LABEL: @addi_nsw
func.func @addi_nsw() -> i8 {
  %c12 = arith.constant 12 : i8
  %c18 = arith.constant 18 : i8
  %0 = arith.addi %c12, %c18 overflow<nsw> : i8
  // gcd(12, 18) = 6; nsw keeps the full signed divisor, unsigned reduces to 2.
  // CHECK: divisibility = "udiv = 2, sdiv = 6"
  %1 = "test.int_divisibility"(%0) : (i8) -> i8
  return %1 : i8
}

// -----

// CHECK-LABEL: @muli_wrapping
func.func @muli_wrapping(%arg0 : i64) -> i64 {
  %c6 = arith.constant 6 : i64
  %0 = arith.muli %arg0, %c6 : i64
  // 6 has power-of-two factor 2 only, so wrapping preserves just that.
  // CHECK: divisibility = "udiv = 2, sdiv = 2"
  %1 = "test.int_divisibility"(%0) : (i64) -> i64
  return %1 : i64
}

// -----

// CHECK-LABEL: @muli_nuw
func.func @muli_nuw(%arg0 : i64) -> i64 {
  %c6 = arith.constant 6 : i64
  %0 = arith.muli %arg0, %c6 overflow<nuw> : i64
  // nuw preserves the full unsigned divisor 6; signed still wraps to 2.
  // CHECK: divisibility = "udiv = 6, sdiv = 2"
  %1 = "test.int_divisibility"(%0) : (i64) -> i64
  return %1 : i64
}

// -----

// CHECK-LABEL: @muli_nsw
func.func @muli_nsw(%arg0 : i64) -> i64 {
  %c6 = arith.constant 6 : i64
  %0 = arith.muli %arg0, %c6 overflow<nsw> : i64
  // nsw preserves the full signed divisor 6; unsigned still wraps to 2.
  // CHECK: divisibility = "udiv = 2, sdiv = 6"
  %1 = "test.int_divisibility"(%0) : (i64) -> i64
  return %1 : i64
}

// -----

// CHECK-LABEL: @muli_nuw_nsw
func.func @muli_nuw_nsw(%arg0 : i64) -> i64 {
  %c6 = arith.constant 6 : i64
  %0 = arith.muli %arg0, %c6 overflow<nsw, nuw> : i64
  // With both no-wrap flags the full divisor 6 survives in both interpretations.
  // CHECK: divisibility = "udiv = 6, sdiv = 6"
  %1 = "test.int_divisibility"(%0) : (i64) -> i64
  return %1 : i64
}

// -----

// CHECK-LABEL: @muli_power_of_two
func.func @muli_power_of_two(%arg0 : i64) -> i64 {
  %c4 = arith.constant 4 : i64
  %0 = arith.muli %arg0, %c4 : i64
  // 4 is already a power of two, so wrapping preserves it unchanged.
  // CHECK: divisibility = "udiv = 4, sdiv = 4"
  %1 = "test.int_divisibility"(%0) : (i64) -> i64
  return %1 : i64
}

// -----

// CHECK-LABEL: @muli_divisor_overflow
func.func @muli_divisor_overflow(%x : i64, %y : i64) -> i64 {
  %c = arith.constant 12884901888 : i64
  %a = arith.muli %x, %c overflow<nsw, nuw> : i64
  %b = arith.muli %y, %c overflow<nsw, nuw> : i64
  %0 = arith.muli %a, %b overflow<nsw, nuw> : i64
  // 3 * 2^32 squared needs 68 bits, so the divisor falls back to 2^63.
  // CHECK: divisibility = "udiv = 9223372036854775808, sdiv = 9223372036854775808"
  %1 = "test.int_divisibility"(%0) : (i64) -> i64
  return %1 : i64
}
