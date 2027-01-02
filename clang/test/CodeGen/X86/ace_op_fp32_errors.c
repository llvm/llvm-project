// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp32 -fsyntax-only -verify
// RUN: %clang_cc1 -x c++ %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp32 -fsyntax-only -verify

#include <immintrin.h>

void test_tile_op1ps_errors(__acetile *t, __m512 a, __m512 b) {
  _tile_op1ps(9, a, b); // expected-error {{argument value 9 is outside the valid range [0, 7]}}
  _tile_op1_round_ps(0, a, b, _MM_FROUND_TO_ZERO); // expected-error {{invalid rounding argument}}
  _tile_op1_round_ps(0, a, b, _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC); // expected-error {{invalid rounding argument}}
  __tile_ace_top1ps_round(t, a, b, _MM_FROUND_TO_ZERO); // expected-error {{invalid rounding argument}}
}
