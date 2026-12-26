// RUN: %clang_cc1 -std=c99 %s -pedantic -verify -triple=aarch64 -target-feature +sve
// REQUIRES: aarch64-registered-target

#include <arm_sve.h>

void test_builtin_elementwise_min_maximumnum_sve(
    svfloat16_t f16, svfloat32_t f32, svfloat64_t f64,
    svint8_t i8, svint16_t i16, svint32_t i32, svint64_t i64,
    svbfloat16_t bf16, svmfloat8_t mf8, svbool_t pred, svcount_t count) {
  f16 = __builtin_elementwise_minimumnum(f16, f16);
  f32 = __builtin_elementwise_minimumnum(f32, f32);
  f64 = __builtin_elementwise_minimumnum(f64, f64);

  i8 = __builtin_elementwise_minimumnum(i8, i8); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  i16 = __builtin_elementwise_minimumnum(i16, i16); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  i32 = __builtin_elementwise_minimumnum(i32, i32); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  i64 = __builtin_elementwise_minimumnum(i64, i64); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  bf16 = __builtin_elementwise_minimumnum(bf16, bf16); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  mf8 = __builtin_elementwise_minimumnum(mf8, mf8); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  pred = __builtin_elementwise_minimumnum(pred, pred); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  count = __builtin_elementwise_minimumnum(count, count); // expected-error {{1st argument must be a scalar or vector of floating-point types}}

  f16 = __builtin_elementwise_maximumnum(f16, f16);
  f32 = __builtin_elementwise_maximumnum(f32, f32);
  f64 = __builtin_elementwise_maximumnum(f64, f64);

  i8 = __builtin_elementwise_maximumnum(i8, i8); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  i16 = __builtin_elementwise_maximumnum(i16, i16); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  i32 = __builtin_elementwise_maximumnum(i32, i32); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  i64 = __builtin_elementwise_maximumnum(i64, i64); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  bf16 = __builtin_elementwise_maximumnum(bf16, bf16); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  mf8 = __builtin_elementwise_maximumnum(mf8, mf8); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  pred = __builtin_elementwise_maximumnum(pred, pred); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
  count = __builtin_elementwise_maximumnum(count, count); // expected-error {{1st argument must be a scalar or vector of floating-point types}}

  // Below we check that other elementwise functions do not accept SVE types
  f32 = __builtin_elementwise_minimum(f32, f32); // expected-error {{1st argument must be a scalar or vector of floating-point types}}
}
