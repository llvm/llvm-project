// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp16 -fsyntax-only -verify
// RUN: %clang_cc1 -x c++ %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp16 -fsyntax-only -verify

#include <immintrin.h>

void test_tile_op2ph_ps_errors(__m512h a, __m512h b) {
  _tile_op2ph_ps(9, a, b); // expected-error {{argument value 9 is outside the valid range [0, 7]}}
}
