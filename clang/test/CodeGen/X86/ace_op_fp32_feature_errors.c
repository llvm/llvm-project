// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +acev1 \
// RUN: -emit-llvm -o /dev/null -verify=missing
// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +aceopfp16 \
// RUN: -emit-llvm -o /dev/null -verify=missing
// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp32 \
// RUN: -emit-llvm -o /dev/null -verify=ok

// ok-no-diagnostics

#include <immintrin.h>

void test_needs_ace_op_fp32(__acetile *t, __m512 f, __m512i i) {
  _tile_op1ps(0, f, f); // missing-error {{'__builtin_ia32_top1ps_round' needs target feature aceopfp32}}
  __tile_ace_top1ps(t, f, f); // missing-error {{always_inline function '__tile_ace_top1ps' requires target feature 'aceopfp32'}}

  // aceopfp32 implies acev1.
  _tile_op4buud_epi32(0, i, i);
}
