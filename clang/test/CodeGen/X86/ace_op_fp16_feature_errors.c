// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +acev1 \
// RUN: -emit-llvm -o /dev/null -verify=missing
// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +aceopfp32 \
// RUN: -emit-llvm -o /dev/null -verify=missing
// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp16 \
// RUN: -emit-llvm -o /dev/null -verify=ok

// ok-no-diagnostics

#include <immintrin.h>

void test_needs_ace_op_fp16(__acetile *t, __m512h h, __m512i i) {
  _tile_op2ph_ps(0, h, h); // missing-error {{'__builtin_ia32_top2phps' needs target feature aceopfp16}}
  __tile_ace_top2phps(t, h, h); // missing-error {{always_inline function '__tile_ace_top2phps' requires target feature 'aceopfp16'}}

  // aceopfp16 implies acev1.
  _tile_op4buud_epi32(0, i, i);
}
