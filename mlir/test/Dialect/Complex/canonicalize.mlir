// RUN: mlir-opt %s -canonicalize="test-convergence" | FileCheck %s

// CHECK-LABEL: func @create_of_real_and_imag
// CHECK-SAME: (%[[CPLX:.*]]: complex<f32>)
func.func @create_of_real_and_imag(%cplx: complex<f32>) -> complex<f32> {
  // CHECK-NEXT: return %[[CPLX]] : complex<f32>
  %real = complex.re %cplx : complex<f32>
  %imag = complex.im %cplx : complex<f32>
  %complex = complex.create %real, %imag : complex<f32>
  return %complex : complex<f32>
}

// CHECK-LABEL: func @create_of_real_and_imag_different_operand
// CHECK-SAME: (%[[CPLX:.*]]: complex<f32>, %[[CPLX2:.*]]: complex<f32>)
func.func @create_of_real_and_imag_different_operand(
    %cplx: complex<f32>, %cplx2 : complex<f32>) -> complex<f32> {
  // CHECK-NEXT: %[[REAL:.*]] = complex.re %[[CPLX]] : complex<f32>
  // CHECK-NEXT: %[[IMAG:.*]] = complex.im %[[CPLX2]] : complex<f32>
  // CHECK-NEXT: %[[COMPLEX:.*]] = complex.create %[[REAL]], %[[IMAG]] : complex<f32>
  %real = complex.re %cplx : complex<f32>
  %imag = complex.im %cplx2 : complex<f32>
  %complex = complex.create %real, %imag : complex<f32>
  return %complex: complex<f32>
}

// CHECK-LABEL: func @real_of_const(
func.func @real_of_const() -> f32 {
  // CHECK: %[[CST:.*]] = arith.constant 1.000000e+00 : f32
  // CHECK-NEXT: return %[[CST]] : f32
  %complex = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %1 = complex.re %complex : complex<f32>
  return %1 : f32
}

// CHECK-LABEL: func @real_of_create_op(
func.func @real_of_create_op() -> f32 {
  // CHECK: %[[CST:.*]] = arith.constant 1.000000e+00 : f32
  // CHECK-NEXT: return %[[CST]] : f32
  %real = arith.constant 1.0 : f32
  %imag = arith.constant 0.0 : f32
  %complex = complex.create %real, %imag : complex<f32>
  %1 = complex.re %complex : complex<f32>
  return %1 : f32
}

// CHECK-LABEL: func @imag_of_const(
func.func @imag_of_const() -> f32 {
  // CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK-NEXT: return %[[CST]] : f32
  %complex = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %1 = complex.im %complex : complex<f32>
  return %1 : f32
}

// CHECK-LABEL: func @imag_of_create_op(
func.func @imag_of_create_op() -> f32 {
  // CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK-NEXT: return %[[CST]] : f32
  %real = arith.constant 1.0 : f32
  %imag = arith.constant 0.0 : f32
  %complex = complex.create %real, %imag : complex<f32>
  %1 = complex.im %complex : complex<f32>
  return %1 : f32
}

// CHECK-LABEL: func @complex_add_sub_lhs
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_add_sub_lhs(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK-NEXT: return %[[A]] : complex<f32>
  %sub = complex.sub %a, %b fastmath<reassoc> : complex<f32>
  %add = complex.add %sub, %b fastmath<reassoc,nsz> : complex<f32>
  return %add : complex<f32>
}

// CHECK-LABEL: func @complex_add_sub_lhs_without_fast_math
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_add_sub_lhs_without_fast_math(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK: %[[SUB:.*]] = complex.sub %[[A]], %[[B]] fastmath<reassoc> : complex<f32>
  // CHECK: %[[ADD:.*]] = complex.add %[[SUB]], %[[B]] fastmath<reassoc> : complex<f32>
  // CHECK-NEXT: return %[[ADD]] : complex<f32>
  %sub = complex.sub %a, %b fastmath<reassoc> : complex<f32>
  %add = complex.add %sub, %b fastmath<reassoc> : complex<f32>
  return %add : complex<f32>
}

// CHECK-LABEL: func @complex_add_sub_lhs_without_inner_reassoc
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_add_sub_lhs_without_inner_reassoc(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK: %[[SUB:.*]] = complex.sub %[[A]], %[[B]] : complex<f32>
  // CHECK: %[[ADD:.*]] = complex.add %[[SUB]], %[[B]] fastmath<reassoc,nsz> : complex<f32>
  // CHECK-NEXT: return %[[ADD]] : complex<f32>
  %sub = complex.sub %a, %b : complex<f32>
  %add = complex.add %sub, %b fastmath<reassoc,nsz> : complex<f32>
  return %add : complex<f32>
}

// CHECK-LABEL: func @complex_add_sub_rhs
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_add_sub_rhs(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK-NEXT: return %[[A]] : complex<f32>
  %sub = complex.sub %a, %b fastmath<reassoc> : complex<f32>
  %add = complex.add %b, %sub fastmath<reassoc,nsz> : complex<f32>
  return %add : complex<f32>
}

// CHECK-LABEL: func @complex_add_sub_rhs_without_fast_math
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_add_sub_rhs_without_fast_math(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK: %[[SUB:.*]] = complex.sub %[[A]], %[[B]] fastmath<reassoc> : complex<f32>
  // CHECK: %[[ADD:.*]] = complex.add %[[B]], %[[SUB]] fastmath<nsz> : complex<f32>
  // CHECK-NEXT: return %[[ADD]] : complex<f32>
  %sub = complex.sub %a, %b fastmath<reassoc> : complex<f32>
  %add = complex.add %b, %sub fastmath<nsz> : complex<f32>
  return %add : complex<f32>
}

// CHECK-LABEL: func @complex_add_sub_rhs_without_inner_reassoc
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_add_sub_rhs_without_inner_reassoc(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK: %[[SUB:.*]] = complex.sub %[[A]], %[[B]] : complex<f32>
  // CHECK: %[[ADD:.*]] = complex.add %[[B]], %[[SUB]] fastmath<reassoc,nsz> : complex<f32>
  // CHECK-NEXT: return %[[ADD]] : complex<f32>
  %sub = complex.sub %a, %b : complex<f32>
  %add = complex.add %b, %sub fastmath<reassoc,nsz> : complex<f32>
  return %add : complex<f32>
}

// CHECK-LABEL: func @complex_neg_neg
func.func @complex_neg_neg() -> complex<f32> {
  %complex1 = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  // CHECK: %[[CPLX:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK-NEXT: return %[[CPLX]] : complex<f32>
  %neg1 = complex.neg %complex1 : complex<f32>
  %neg2 = complex.neg %neg1 : complex<f32>
  return %neg2 : complex<f32>
}

// This identity is correct iff |Im(z)| <= pi
// CHECK-LABEL: func @complex_log_exp
func.func @complex_log_exp() -> complex<f32> {
  %complex1 = complex.constant [0.0 : f32, 4.0 : f32] : complex<f32>
  // CHECK: %[[CPLX:.*]] = complex.constant [0.000000e+00 : f32, 4.000000e+00 : f32] : complex<f32>
  %exp = complex.exp %complex1 : complex<f32>
  %log = complex.log %exp : complex<f32>
  // CHECK-NOT: return %[[CPLX]] : complex<f32>
  return %log : complex<f32>
}

// CHECK-LABEL: func @complex_exp_log
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @complex_exp_log(%a: complex<f32>) -> complex<f32> {
  // CHECK-NEXT: return %[[A]] : complex<f32>
  %log = complex.log %a fastmath<reassoc,nnan,ninf> : complex<f32>
  %exp = complex.exp %log fastmath<reassoc> : complex<f32>
  return %exp : complex<f32>
}

// CHECK-LABEL: func @complex_exp_log_without_exp_reassoc
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @complex_exp_log_without_exp_reassoc(%a: complex<f32>) -> complex<f32> {
  // CHECK: %[[LOG:.*]] = complex.log %[[A]] fastmath<reassoc,nnan,ninf> : complex<f32>
  // CHECK: %[[EXP:.*]] = complex.exp %[[LOG]] : complex<f32>
  // CHECK-NEXT: return %[[EXP]] : complex<f32>
  %log = complex.log %a fastmath<reassoc,nnan,ninf> : complex<f32>
  %exp = complex.exp %log : complex<f32>
  return %exp : complex<f32>
}

// Each log is missing one of the flags the fold needs.
// CHECK-LABEL: func @complex_exp_log_without_log_flags
// CHECK-COUNT-3: complex.exp %{{.*}} fastmath<reassoc> : complex<f32>
func.func @complex_exp_log_without_log_flags(%a: complex<f32>) -> (complex<f32>, complex<f32>, complex<f32>) {
  %log0 = complex.log %a fastmath<nnan,ninf> : complex<f32>
  %exp0 = complex.exp %log0 fastmath<reassoc> : complex<f32>
  %log1 = complex.log %a fastmath<reassoc,ninf> : complex<f32>
  %exp1 = complex.exp %log1 fastmath<reassoc> : complex<f32>
  %log2 = complex.log %a fastmath<reassoc,nnan> : complex<f32>
  %exp2 = complex.exp %log2 fastmath<reassoc> : complex<f32>
  return %exp0, %exp1, %exp2 : complex<f32>, complex<f32>, complex<f32>
}

// CHECK-LABEL: func @complex_conj_conj
func.func @complex_conj_conj() -> complex<f32> {
  %complex1 = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  // CHECK: %[[CPLX:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK-NEXT: return %[[CPLX]] : complex<f32>
  %conj1 = complex.conj %complex1 : complex<f32>
  %conj2 = complex.conj %conj1 : complex<f32>
  return %conj2 : complex<f32>
}

// CHECK-LABEL: func @complex_add_neg_zero
func.func @complex_add_neg_zero() -> complex<f32> {
  %complex1 = complex.constant [1.0 : f32, -0.0 : f32] : complex<f32>
  %complex2 = complex.constant [-0.0 : f32, -0.0 : f32] : complex<f32>
  // CHECK: %[[CPLX:.*]] = complex.constant [1.000000e+00 : f32, -0.000000e+00 : f32] : complex<f32>
  // CHECK-NEXT: return %[[CPLX]] : complex<f32>
  %add = complex.add %complex1, %complex2 : complex<f32>
  return %add : complex<f32>
}

// CHECK-LABEL: func @complex_sub_add_lhs
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_sub_add_lhs(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK-NEXT: return %[[A]] : complex<f32>
  %add = complex.add %a, %b fastmath<reassoc> : complex<f32>
  %sub = complex.sub %add, %b fastmath<reassoc,nsz> : complex<f32>
  return %sub : complex<f32>
}

// CHECK-LABEL: func @complex_sub_add_lhs_without_fast_math
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_sub_add_lhs_without_fast_math(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK: %[[ADD:.*]] = complex.add %[[A]], %[[B]] fastmath<reassoc> : complex<f32>
  // CHECK: %[[SUB:.*]] = complex.sub %[[ADD]], %[[B]] : complex<f32>
  // CHECK-NEXT: return %[[SUB]] : complex<f32>
  %add = complex.add %a, %b fastmath<reassoc> : complex<f32>
  %sub = complex.sub %add, %b : complex<f32>
  return %sub : complex<f32>
}

// CHECK-LABEL: func @complex_sub_add_lhs_without_inner_reassoc
// CHECK-SAME: (%[[A:.*]]: complex<f32>, %[[B:.*]]: complex<f32>)
func.func @complex_sub_add_lhs_without_inner_reassoc(%a: complex<f32>, %b: complex<f32>) -> complex<f32> {
  // CHECK: %[[ADD:.*]] = complex.add %[[A]], %[[B]] : complex<f32>
  // CHECK: %[[SUB:.*]] = complex.sub %[[ADD]], %[[B]] fastmath<reassoc,nsz> : complex<f32>
  // CHECK-NEXT: return %[[SUB]] : complex<f32>
  %add = complex.add %a, %b : complex<f32>
  %sub = complex.sub %add, %b fastmath<reassoc,nsz> : complex<f32>
  return %sub : complex<f32>
}

// CHECK-LABEL: func @complex_sub_zero
func.func @complex_sub_zero() -> complex<f32> {
  %complex1 = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %complex2 = complex.constant [0.0 : f32, 0.0 : f32] : complex<f32>
  // CHECK: %[[CPLX:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK-NEXT: return %[[CPLX]] : complex<f32>
  %sub = complex.sub %complex1, %complex2 : complex<f32>
  return %sub : complex<f32>
}

// CHECK-LABEL: func @complex_sub_neg_zero
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @complex_sub_neg_zero(%a: complex<f32>) -> complex<f32> {
  // CHECK: %[[ZERO:.*]] = complex.constant [-0.000000e+00 : f32, -0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[SUB:.*]] = complex.sub %[[A]], %[[ZERO]] : complex<f32>
  // CHECK-NEXT: return %[[SUB]] : complex<f32>
  %zero = complex.constant [-0.0 : f32, -0.0 : f32] : complex<f32>
  %sub = complex.sub %a, %zero : complex<f32>
  return %sub : complex<f32>
}

// CHECK-LABEL: func @complex_sub_mixed_zero
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @complex_sub_mixed_zero(%a: complex<f32>) -> complex<f32> {
  // CHECK: %[[ZERO:.*]] = complex.constant [0.000000e+00 : f32, -0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[SUB:.*]] = complex.sub %[[A]], %[[ZERO]] : complex<f32>
  // CHECK-NEXT: return %[[SUB]] : complex<f32>
  %zero = complex.constant [0.0 : f32, -0.0 : f32] : complex<f32>
  %sub = complex.sub %a, %zero : complex<f32>
  return %sub : complex<f32>
}

// CHECK-LABEL: func @complex_sub_neg_zero_nsz
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @complex_sub_neg_zero_nsz(%a: complex<f32>) -> complex<f32> {
  // CHECK-NEXT: return %[[A]] : complex<f32>
  %zero = complex.constant [-0.0 : f32, -0.0 : f32] : complex<f32>
  %sub = complex.sub %a, %zero fastmath<nsz> : complex<f32>
  return %sub : complex<f32>
}

// CHECK-LABEL: func @re_neg
//  CHECK-SAME: (%[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32)
func.func @re_neg(%arg0: f32, %arg1: f32) -> f32 {
  %create = complex.create %arg0, %arg1: complex<f32>
  // CHECK: %[[NEG:.*]] = arith.negf %[[ARG0]]
  %neg = complex.neg %create : complex<f32>
  %re = complex.re %neg : complex<f32>
  // CHECK-NEXT: return %[[NEG]]
  return %re : f32
}

// CHECK-LABEL: func @im_neg
//  CHECK-SAME: (%[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32)
func.func @im_neg(%arg0: f32, %arg1: f32) -> f32 {
  %create = complex.create %arg0, %arg1: complex<f32>
  // CHECK: %[[NEG:.*]] = arith.negf %[[ARG1]]
  %neg = complex.neg %create : complex<f32>
  %im = complex.im %neg : complex<f32>
  // CHECK-NEXT: return %[[NEG]]
  return %im : f32
}

// CHECK-LABEL: func @mul_one_f16
//  CHECK-SAME: (%[[ARG0:.*]]: f16, %[[ARG1:.*]]: f16) -> complex<f16>
func.func @mul_one_f16(%arg0: f16, %arg1: f16) -> complex<f16> {
  %create = complex.create %arg0, %arg1: complex<f16>
  %one = complex.constant [1.0 : f16, 0.0 : f16] : complex<f16>
  %mul = complex.mul %create, %one fastmath<nnan,nsz> : complex<f16>
  // CHECK: %[[CREATE:.*]] = complex.create %[[ARG0]], %[[ARG1]] : complex<f16>
  // CHECK-NEXT: return %[[CREATE]]
  return %mul : complex<f16>
}

// CHECK-LABEL: func @mul_one_f32
//  CHECK-SAME: (%[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32) -> complex<f32>
func.func @mul_one_f32(%arg0: f32, %arg1: f32) -> complex<f32> {
  %create = complex.create %arg0, %arg1: complex<f32>
  %one = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %mul = complex.mul %create, %one fastmath<nnan,nsz> : complex<f32>
  // CHECK: %[[CREATE:.*]] = complex.create %[[ARG0]], %[[ARG1]] : complex<f32>
  // CHECK-NEXT: return %[[CREATE]]
  return %mul : complex<f32>
}

// CHECK-LABEL: func @mul_one_f64
//  CHECK-SAME: (%[[ARG0:.*]]: f64, %[[ARG1:.*]]: f64) -> complex<f64>
func.func @mul_one_f64(%arg0: f64, %arg1: f64) -> complex<f64> {
  %create = complex.create %arg0, %arg1: complex<f64>
  %one = complex.constant [1.0 : f64, 0.0 : f64] : complex<f64>
  %mul = complex.mul %create, %one fastmath<nnan,nsz> : complex<f64>
  // CHECK: %[[CREATE:.*]] = complex.create %[[ARG0]], %[[ARG1]] : complex<f64>
  // CHECK-NEXT: return %[[CREATE]]
  return %mul : complex<f64>
}

// CHECK-LABEL: func @mul_one_f80
//  CHECK-SAME: (%[[ARG0:.*]]: f80, %[[ARG1:.*]]: f80) -> complex<f80>
func.func @mul_one_f80(%arg0: f80, %arg1: f80) -> complex<f80> {
  %create = complex.create %arg0, %arg1: complex<f80>
  %one = complex.constant [1.0 : f80, 0.0 : f80] : complex<f80>
  %mul = complex.mul %create, %one fastmath<nnan,nsz> : complex<f80>
  // CHECK: %[[CREATE:.*]] = complex.create %[[ARG0]], %[[ARG1]] : complex<f80>
  // CHECK-NEXT: return %[[CREATE]]
  return %mul : complex<f80>
}

// CHECK-LABEL: func @mul_one_f128
//  CHECK-SAME: (%[[ARG0:.*]]: f128, %[[ARG1:.*]]: f128) -> complex<f128>
func.func @mul_one_f128(%arg0: f128, %arg1: f128) -> complex<f128> {
  %create = complex.create %arg0, %arg1: complex<f128>
  %one = complex.constant [1.0 : f128, 0.0 : f128] : complex<f128>
  %mul = complex.mul %create, %one fastmath<nnan,nsz> : complex<f128>
  // CHECK: %[[CREATE:.*]] = complex.create %[[ARG0]], %[[ARG1]] : complex<f128>
  // CHECK-NEXT: return %[[CREATE]]
  return %mul : complex<f128>
}

// CHECK-LABEL: func @mul_one_without_fast_math
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @mul_one_without_fast_math(%a: complex<f32>) -> complex<f32> {
  // CHECK: %[[ONE:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[MUL:.*]] = complex.mul %[[A]], %[[ONE]] : complex<f32>
  // CHECK-NEXT: return %[[MUL]] : complex<f32>
  %one = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %mul = complex.mul %a, %one : complex<f32>
  return %mul : complex<f32>
}

// CHECK-LABEL: func @mul_one_without_nnan
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @mul_one_without_nnan(%a: complex<f32>) -> complex<f32> {
  // CHECK: %[[ONE:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[MUL:.*]] = complex.mul %[[A]], %[[ONE]] fastmath<nsz> : complex<f32>
  // CHECK-NEXT: return %[[MUL]] : complex<f32>
  %one = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %mul = complex.mul %a, %one fastmath<nsz> : complex<f32>
  return %mul : complex<f32>
}

// CHECK-LABEL: func @mul_one_without_nsz
// CHECK-SAME: (%[[A:.*]]: complex<f32>)
func.func @mul_one_without_nsz(%a: complex<f32>) -> complex<f32> {
  // CHECK: %[[ONE:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[MUL:.*]] = complex.mul %[[A]], %[[ONE]] fastmath<nnan> : complex<f32>
  // CHECK-NEXT: return %[[MUL]] : complex<f32>
  %one = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %mul = complex.mul %a, %one fastmath<nnan> : complex<f32>
  return %mul : complex<f32>
}

// CHECK-LABEL: func @mul_one_constant_lhs
func.func @mul_one_constant_lhs() -> complex<f32> {
  // CHECK: %[[A:.*]] = complex.constant [-2.000000e+00 : f32, 3.000000e+00 : f32] : complex<f32>
  // CHECK-NEXT: return %[[A]] : complex<f32>
  %a = complex.constant [-2.0 : f32, 3.0 : f32] : complex<f32>
  %one = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %mul = complex.mul %a, %one : complex<f32>
  return %mul : complex<f32>
}

// CHECK-LABEL: func @mul_one_constant_lhs_with_neg_zero
func.func @mul_one_constant_lhs_with_neg_zero() -> complex<f32> {
  // CHECK-DAG: %[[ONE:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK-DAG: %[[A:.*]] = complex.constant [-0.000000e+00 : f32, -1.000000e+00 : f32] : complex<f32>
  // CHECK: %[[MUL:.*]] = complex.mul %[[A]], %[[ONE]] : complex<f32>
  // CHECK: return %[[MUL]] : complex<f32>
  %a = complex.constant [-0.0 : f32, -1.0 : f32] : complex<f32>
  %one = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %mul = complex.mul %a, %one : complex<f32>
  return %mul : complex<f32>
}

// CHECK-LABEL: func @mul_one_constant_lhs_with_inf
func.func @mul_one_constant_lhs_with_inf() -> complex<f32> {
  // CHECK-DAG: %[[ONE:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK-DAG: %[[A:.*]] = complex.constant [0x7F800000 : f32, 1.000000e+00 : f32] : complex<f32>
  // CHECK: %[[MUL:.*]] = complex.mul %[[A]], %[[ONE]] : complex<f32>
  // CHECK: return %[[MUL]] : complex<f32>
  %a = complex.constant [0x7F800000 : f32, 1.0 : f32] : complex<f32>
  %one = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %mul = complex.mul %a, %one : complex<f32>
  return %mul : complex<f32>
}

// CHECK-LABEL: func @fold_between_complex
//  CHECK-SAME: %[[ARG0:.*]]: complex<f32>
func.func @fold_between_complex(%arg0 : complex<f32>) -> complex<f32> {
  %0 = complex.bitcast %arg0 : complex<f32> to i64
  %1 = complex.bitcast %0 : i64 to complex<f32>
  // CHECK: return %[[ARG0]] : complex<f32>
  func.return %1 : complex<f32>
}

// CHECK-LABEL: func @fold_between_i64
//  CHECK-SAME: %[[ARG0:.*]]: i64
func.func @fold_between_i64(%arg0 : i64) -> i64 {
  %0 = complex.bitcast %arg0 : i64 to complex<f32>
  %1 = complex.bitcast %0 : complex<f32> to i64
  // CHECK: return %[[ARG0]] : i64
  func.return %1 : i64
}

// CHECK-LABEL: func @canon_arith_bitcast
//  CHECK-SAME: %[[ARG0:.*]]: f64
func.func @canon_arith_bitcast(%arg0 : f64) -> i64 {
  %0 = complex.bitcast %arg0 : f64 to complex<f32>
  %1 = complex.bitcast %0 : complex<f32> to i64
  // CHECK: %[[R0:.*]] = arith.bitcast %[[ARG0]]
  // CHECK: return %[[R0]] : i64
  func.return %1 : i64
}

// CHECK-LABEL: func @double_bitcast
//  CHECK-SAME: %[[ARG0:.*]]: f64
func.func @double_bitcast(%arg0 : f64) -> complex<f32> {
  // CHECK: %[[R0:.*]] = complex.bitcast %[[ARG0]]
  %0 = arith.bitcast %arg0 : f64 to i64
  %1 = complex.bitcast %0 : i64 to complex<f32>
  // CHECK: return %[[R0]] : complex<f32>
  func.return %1 : complex<f32>
}

// CHECK-LABEL: func @double_reverse_bitcast
//  CHECK-SAME: %[[ARG0:.*]]: complex<f32>
func.func @double_reverse_bitcast(%arg0 : complex<f32>) -> f64 {
  // CHECK: %[[R0:.*]] = complex.bitcast %[[ARG0]]
  %0 = complex.bitcast %arg0 : complex<f32> to i64
  %1 = arith.bitcast %0 : i64 to f64
  // CHECK: return %[[R0]] : f64
  func.return %1 : f64
}

// CHECK-LABEL: func @div_one_f16
func.func @div_one_f16() -> complex<f16> {
  %one = complex.constant [1.0 : f16, 2.0 : f16] : complex<f16>
  %two = complex.constant [1.0 : f16, 0.0 : f16] : complex<f16>
  %div = complex.div %one, %two : complex<f16>
  // CHECK: %[[DIV:.*]] = complex.constant [1.000000e+00 : f16, 2.000000e+00 : f16] : complex<f16>
  return %div : complex<f16>
}

// CHECK-LABEL: func @div_one_f32
func.func @div_one_f32() -> complex<f32> {
  %one = complex.constant [1.0 : f32, 2.0 : f32] : complex<f32>
  %two = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %div = complex.div %one, %two : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.constant [1.000000e+00 : f32, 2.000000e+00 : f32] : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: func @div_one_f64
func.func @div_one_f64() -> complex<f64> {
  %one = complex.constant [1.0 : f64, 2.0 : f64] : complex<f64>
  %two = complex.constant [1.0 : f64, 0.0 : f64] : complex<f64>
  %div = complex.div %one, %two : complex<f64>
  // CHECK: %[[DIV:.*]] = complex.constant [1.000000e+00, 2.000000e+00] : complex<f64>
  return %div : complex<f64>
}

// CHECK-LABEL: func @div_one_f80
func.func @div_one_f80() -> complex<f80> {
  %one = complex.constant [1.0 : f80, 2.0 : f80] : complex<f80>
  %two = complex.constant [1.0 : f80, 0.0 : f80] : complex<f80>
  %div = complex.div %one, %two : complex<f80>
  // CHECK: %[[DIV:.*]] = complex.constant [1.000000e+00 : f80, 2.000000e+00 : f80] : complex<f80>
  return %div : complex<f80>
}

// CHECK-LABEL: func @div_one_f128
func.func @div_one_f128() -> complex<f128> {
  %one = complex.constant [1.0 : f128, 2.0 : f128] : complex<f128>
  %two = complex.constant [1.0 : f128, 0.0 : f128] : complex<f128>
  %div = complex.div %one, %two : complex<f128>
  // CHECK: %[[DIV:.*]] = complex.constant [1.000000e+00 : f128, 2.000000e+00 : f128] : complex<f128>
  return %div : complex<f128>
}

// CHECK-LABEL: div_op_with_rhs_has_nan_real
func.func @div_op_with_rhs_has_nan_real() -> complex<f32> {
  %a = complex.constant [0x7fffffff : f32, 1.0 : f32]: complex<f32>
  %b = complex.constant [1.0: f32, 0.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.constant [0x7FFFFFFF : f32, 0x7FFFFFFF : f32] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_with_rhs_has_nan_imag
func.func @div_op_with_rhs_has_nan_imag() -> complex<f32> {
  %a = complex.constant [1.0 : f32, 0x7fffffff : f32]: complex<f32>
  %b = complex.constant [1.0: f32, 0.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.constant [0x7FFFFFFF : f32, 0x7FFFFFFF : f32] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_with_rhs_has_nan_real_imag
func.func @div_op_with_rhs_has_nan_real_imag() -> complex<f32> {
  %a = complex.constant [0x7fffffff : f32, 0x7fffffff : f32]: complex<f32>
  %b = complex.constant [1.0: f32, 0.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.constant [0x7FFFFFFF : f32, 0x7FFFFFFF : f32] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_with_lhs_has_nan_real_imag_non_constant_rhs
func.func @div_op_with_lhs_has_nan_real_imag_non_constant_rhs(%b: complex<f32>) -> complex<f32> {
  // CHECK: %[[DIV:.*]] = complex.constant [0x7FFFFFFF : f32, 0x7FFFFFFF : f32] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  %a = complex.constant [0x7fffffff : f32, 0x7fffffff : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_with_lhs_has_nan_non_constant_rhs
// CHECK-SAME: (%[[B:.*]]: complex<f32>)
func.func @div_op_with_lhs_has_nan_non_constant_rhs(%b: complex<f32>) -> complex<f32> {
  // CHECK: %[[A:.*]] = complex.constant [0x7FFFFFFF : f32, 1.000000e+00 : f32] : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.div %[[A]], %[[B]] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  %a = complex.constant [0x7fffffff : f32, 1.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_with_lhs_has_nan_zero_rhs
func.func @div_op_with_lhs_has_nan_zero_rhs() -> complex<f32> {
  // CHECK-DAG: %[[A:.*]] = complex.constant [0x7FFFFFFF : f32, 1.000000e+00 : f32] : complex<f32>
  // CHECK-DAG: %[[B:.*]] = complex.constant [0.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.div %[[A]], %[[B]] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  %a = complex.constant [0x7fffffff : f32, 1.0 : f32]: complex<f32>
  %b = complex.constant [0.0 : f32, 0.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_with_lhs_has_nan_and_inf
func.func @div_op_with_lhs_has_nan_and_inf() -> complex<f32> {
  // CHECK-DAG: %[[A:.*]] = complex.constant [0x7FFFFFFF : f32, 0x7F800000 : f32] : complex<f32>
  // CHECK-DAG: %[[B:.*]] = complex.constant [2.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.div %[[A]], %[[B]] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  %a = complex.constant [0x7fffffff : f32, 0x7F800000 : f32]: complex<f32>
  %b = complex.constant [2.0 : f32, 0.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_constant_lhs_with_neg_zero
func.func @div_op_constant_lhs_with_neg_zero() -> complex<f32> {
  // CHECK-DAG: %[[B:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK-DAG: %[[A:.*]] = complex.constant [-0.000000e+00 : f32, 2.000000e+00 : f32] : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.div %[[A]], %[[B]] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  %a = complex.constant [-0.0 : f32, 2.0 : f32]: complex<f32>
  %b = complex.constant [1.0: f32, 0.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_constant_lhs_with_inf
func.func @div_op_constant_lhs_with_inf() -> complex<f32> {
  // CHECK-DAG: %[[B:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK-DAG: %[[A:.*]] = complex.constant [0x7F800000 : f32, 1.000000e+00 : f32] : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.div %[[A]], %[[B]] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  %a = complex.constant [0x7F800000 : f32, 1.0 : f32]: complex<f32>
  %b = complex.constant [1.0: f32, 0.0 : f32]: complex<f32>
  %div = complex.div %a, %b : complex<f32>
  return %div : complex<f32>
}

// CHECK-LABEL: div_op_non_constant_lhs_with_fast_math
func.func @div_op_non_constant_lhs_with_fast_math(%arg0: f32, %arg1: f32) -> complex<f32> {
  %a = complex.create %arg0, %arg1 : complex<f32>
  %b = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %div = complex.div %a, %b fastmath<nnan,nsz> : complex<f32>
  // CHECK: %[[COMPLEX:.*]] = complex.create %arg0, %arg1 : complex<f32>
  // CHECK: return %[[COMPLEX]] : complex<f32>
  return %div: complex<f32>
}

// CHECK-LABEL: div_op_non_constant_lhs_without_nsz
func.func @div_op_non_constant_lhs_without_nsz(%arg0: f32, %arg1: f32) -> complex<f32> {
  %a = complex.create %arg0, %arg1 : complex<f32>
  %b = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %div = complex.div %a, %b fastmath<nnan> : complex<f32>
  // CHECK: %[[B:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[A:.*]] = complex.create %arg0, %arg1 : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.div %[[A]], %[[B]] fastmath<nnan> : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  return %div: complex<f32>
}

// CHECK-LABEL: div_op_non_constant_lhs_without_fast_math
func.func @div_op_non_constant_lhs_without_fast_math(%arg0: f32, %arg1: f32) -> complex<f32> {
  %a = complex.create %arg0, %arg1 : complex<f32>
  %b = complex.constant [1.0 : f32, 0.0 : f32] : complex<f32>
  %div = complex.div %a, %b : complex<f32>
  // CHECK: %[[B:.*]] = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
  // CHECK: %[[A:.*]] = complex.create %arg0, %arg1 : complex<f32>
  // CHECK: %[[DIV:.*]] = complex.div %[[A]], %[[B]] : complex<f32>
  // CHECK: return %[[DIV]] : complex<f32>
  return %div: complex<f32>
}
