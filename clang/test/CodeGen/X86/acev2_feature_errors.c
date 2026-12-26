// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +acev1 \
// RUN: -emit-llvm -o /dev/null -verify=noacev2
// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +acev2 \
// RUN: -emit-llvm -o /dev/null -verify=acev2

// Tests that the ACE v2 intrinsics require the acev2 target feature; acev1
// alone is not enough. acev2 implies acev1.

// acev2-no-diagnostics

#include <immintrin.h>

void test_needs_acev2(__acetile *t, __m512i i) {
  _tile_op4mxbsu_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top4mxbsups' needs target feature acev2}}
  _tile_op4mxbus_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top4mxbusps' needs target feature acev2}}
  _tile_op4mxbuu_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top4mxbuups' needs target feature acev2}}
  _tile_op8fmxbf4_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxbf4ps' needs target feature acev2}}
  _tile_op8fmxnss_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnssps' needs target feature acev2}}
  _tile_op8fmxnsu_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnsups' needs target feature acev2}}
  _tile_op8fmxnus_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnusps' needs target feature acev2}}
  _tile_op8fmxnuu_ps(0, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnuups' needs target feature acev2}}
  __tile_ace_top4mxbsups(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top4mxbsups_internal' needs target feature acev2}}
  __tile_ace_top4mxbusps(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top4mxbusps_internal' needs target feature acev2}}
  __tile_ace_top4mxbuups(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top4mxbuups_internal' needs target feature acev2}}
  __tile_ace_top8fmxbf4ps(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxbf4ps_internal' needs target feature acev2}}
  __tile_ace_top8fmxnssps(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnssps_internal' needs target feature acev2}}
  __tile_ace_top8fmxnsups(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnsups_internal' needs target feature acev2}}
  __tile_ace_top8fmxnusps(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnusps_internal' needs target feature acev2}}
  __tile_ace_top8fmxnuups(t, i, i, 0); // noacev2-error {{'__builtin_ia32_top8fmxnuups_internal' needs target feature acev2}}
}

// acev2 implies the ACE v1 instructions.
void test_acev2_implies_acev1(__m512i i) {
  _tile_op4mxbss_ps(0, i, i, 0);
  _tile_op4buud_epi32(0, i, i);
}
