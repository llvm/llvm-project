// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +acev2 \
// RUN: -fsyntax-only -verify
// RUN: %clang_cc1 -x c++ %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +acev2 \
// RUN: -fsyntax-only -verify

// Tests compile-time semantic errors for ACE v2 intrinsics.

#include <immintrin.h>

unsigned char TILE_ID = 2;
unsigned char SCALE_GROUP = 0;

void test_tile_range_errors(__m512i i) {
  // Tile index must be in range [0, 7]
  _tile_op4mxbsu_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
  _tile_op4mxbus_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
  _tile_op4mxbuu_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
  _tile_op8fmxbf4_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
  _tile_op8fmxnss_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
  _tile_op8fmxnsu_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
  _tile_op8fmxnus_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
  _tile_op8fmxnuu_ps(8, i, i, 0); // expected-error {{argument value 8 is outside the valid range [0, 7]}}
}

void test_constant_errors(__m512i i) {
  _tile_op4mxbsu_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top4mxbsups' must be a constant integer}}
  _tile_op4mxbus_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top4mxbusps' must be a constant integer}}
  _tile_op4mxbuu_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top4mxbuups' must be a constant integer}}
  _tile_op8fmxbf4_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top8fmxbf4ps' must be a constant integer}}
  _tile_op8fmxnss_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top8fmxnssps' must be a constant integer}}
  _tile_op8fmxnsu_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top8fmxnsups' must be a constant integer}}
  _tile_op8fmxnus_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top8fmxnusps' must be a constant integer}}
  _tile_op8fmxnuu_ps(TILE_ID, i, i, 0); // expected-error {{argument to '__builtin_ia32_top8fmxnuups' must be a constant integer}}
  _tile_op4mxbsu_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top4mxbsups' must be a constant integer}}
  _tile_op4mxbus_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top4mxbusps' must be a constant integer}}
  _tile_op4mxbuu_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top4mxbuups' must be a constant integer}}
  _tile_op8fmxbf4_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top8fmxbf4ps' must be a constant integer}}
  _tile_op8fmxnss_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top8fmxnssps' must be a constant integer}}
  _tile_op8fmxnsu_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top8fmxnsups' must be a constant integer}}
  _tile_op8fmxnus_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top8fmxnusps' must be a constant integer}}
  _tile_op8fmxnuu_ps(0, i, i, SCALE_GROUP); // expected-error {{argument to '__builtin_ia32_top8fmxnuups' must be a constant integer}}
}

// The rank-4 forms reserve bits 2, 5, 6 and 7, like ACE v1 TOP4MXBSSPS.
void test_rank4_scale_group(__m512i i) {
  _tile_op4mxbsu_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbsu_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbsu_ps(0, i, i, 0x40); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbsu_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbsu_ps(0, i, i, _MM_ACE_SCALE_E5M3); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbsu_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3));
  _tile_op4mxbus_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbus_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbus_ps(0, i, i, 0x40); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbus_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbus_ps(0, i, i, _MM_ACE_SCALE_E5M3); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbus_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3));
  _tile_op4mxbuu_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbuu_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbuu_ps(0, i, i, 0x40); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbuu_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbuu_ps(0, i, i, _MM_ACE_SCALE_E5M3); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  _tile_op4mxbuu_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3));
}

// The rank-8 forms also take the scale format in bit 6.
void test_rank8_scale_group(__m512i i) {
  _tile_op8fmxbf4_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxbf4_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxbf4_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxbf4_ps(0, i, i, 0xFF); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxbf4_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnss_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnss_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnss_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnss_ps(0, i, i, 0xFF); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnss_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnsu_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnsu_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnsu_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnsu_ps(0, i, i, 0xFF); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnsu_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnus_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnus_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnus_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnus_ps(0, i, i, 0xFF); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnus_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnuu_ps(0, i, i, 0x04); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnuu_ps(0, i, i, 0x20); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnuu_ps(0, i, i, 0x80); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnuu_ps(0, i, i, 0xFF); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  _tile_op8fmxnuu_ps(0, i, i, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(3) | _MM_ACE_SCALE_E5M3);
}

void test_scale_group_struct_api(__acetile *t, __m512i i, unsigned char s) {
  // The struct API uses the internal builtins, where the group is argument 3.
  __tile_ace_top4mxbsups(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  __tile_ace_top4mxbsups(t, i, i, 0x40); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  __tile_ace_top4mxbsups(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top4mxbsups_internal' must be a constant integer}}
  __tile_ace_top4mxbusps(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  __tile_ace_top4mxbusps(t, i, i, 0x40); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  __tile_ace_top4mxbusps(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top4mxbusps_internal' must be a constant integer}}
  __tile_ace_top4mxbuups(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  __tile_ace_top4mxbuups(t, i, i, 0x40); // expected-error {{scale group argument must have bits 2, 5, 6, and 7 clear}}
  __tile_ace_top4mxbuups(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top4mxbuups_internal' must be a constant integer}}
  __tile_ace_top8fmxbf4ps(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  __tile_ace_top8fmxbf4ps(t, i, i, 0x40);
  __tile_ace_top8fmxbf4ps(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top8fmxbf4ps_internal' must be a constant integer}}
  __tile_ace_top8fmxnssps(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  __tile_ace_top8fmxnssps(t, i, i, 0x40);
  __tile_ace_top8fmxnssps(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top8fmxnssps_internal' must be a constant integer}}
  __tile_ace_top8fmxnsups(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  __tile_ace_top8fmxnsups(t, i, i, 0x40);
  __tile_ace_top8fmxnsups(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top8fmxnsups_internal' must be a constant integer}}
  __tile_ace_top8fmxnusps(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  __tile_ace_top8fmxnusps(t, i, i, 0x40);
  __tile_ace_top8fmxnusps(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top8fmxnusps_internal' must be a constant integer}}
  __tile_ace_top8fmxnuups(t, i, i, 0x84); // expected-error {{scale group argument must have bits 2, 5, and 7 clear}}
  __tile_ace_top8fmxnuups(t, i, i, 0x40);
  __tile_ace_top8fmxnuups(t, i, i, s); // expected-error {{argument to '__builtin_ia32_top8fmxnuups_internal' must be a constant integer}}
}
