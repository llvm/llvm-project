// RUN: %clang_cc1 -triple s390x-ibm-zos -fzos-extensions -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple s390x-ibm-zos -fzos-extensions -fshort-enums -DSHORT_ENUMS -fsyntax-only -verify=short-enums %s

#ifndef SHORT_ENUMS
// Without -fshort-enums, enums are int-sized (4 bytes). Note that %clang_cc1
// does not apply the z/OS driver default of -fshort-enums.
enum E_default { E_def_val = 1 };
_Static_assert(sizeof(enum E_default) == 4, "");

// Single level of #pragma enum(small)
#pragma enum(small)
enum E_small1 { E_s1_val = 1 };
_Static_assert(sizeof(enum E_small1) == 1, "");

// Pop to restore previous state (int / 4 bytes)
#pragma enum(pop)
enum E_restored1 { E_r1_val = 1 };
_Static_assert(sizeof(enum E_restored1) == 4, "");

// Test reset as a synonym for pop
#pragma enum(small)
enum E_small_reset { E_sr_val = 1 };
_Static_assert(sizeof(enum E_small_reset) == 1, "");

#pragma enum(reset)
enum E_restored_reset { E_rr_val = 1 };
_Static_assert(sizeof(enum E_restored_reset) == 4, "");

// Nested stacking test: push twice
#pragma enum(small)
enum E_nested1 { E_n1_val = 1 };
_Static_assert(sizeof(enum E_nested1) == 1, "");

#pragma enum(small)
enum E_nested2 { E_n2_val = 1 };
_Static_assert(sizeof(enum E_nested2) == 1, "");

// First pop: still has one enum(small) active
#pragma enum(pop)
enum E_nested3 { E_n3_val = 1 };
_Static_assert(sizeof(enum E_nested3) == 1, "");

// Second pop: all enum(small) popped, back to default (4 bytes)
#pragma enum(pop)
enum E_nested4 { E_n4_val = 1 };
_Static_assert(sizeof(enum E_nested4) == 4, "");

// Popping an empty stack emits a warning
#pragma enum(pop) // expected-warning {{#pragma enum(pop, ...) failed: stack empty}}

// Struct and local scope usage
struct S {
#pragma enum(small)
  enum InsideStruct { IS_A } m1;
  _Static_assert(sizeof(enum InsideStruct) == 1, "");
#pragma enum(pop)
  enum InsideStruct2 { IS_B } m2;
  _Static_assert(sizeof(enum InsideStruct2) == 4, "");
};

void func(void) {
#pragma enum(small)
  enum InsideFunc { IF_A };
  _Static_assert(sizeof(enum InsideFunc) == 1, "");
#pragma enum(pop)
  enum InsideFunc2 { IF_B };
  _Static_assert(sizeof(enum InsideFunc2) == 4, "");
}

// Small enums use the smallest type that holds all of the enumerator values
#pragma enum(small)
enum E_u8 { E_u8_val = 255 };
_Static_assert(sizeof(enum E_u8) == 1, "");
enum E_u16 { E_u16_val = 256 };
_Static_assert(sizeof(enum E_u16) == 2, "");
enum E_u16_max { E_u16max_val = 65535 };
_Static_assert(sizeof(enum E_u16_max) == 2, "");
enum E_u32 { E_u32_val = 65536 };
_Static_assert(sizeof(enum E_u32) == 4, "");
enum E_s8 { E_s8_val = -128 };
_Static_assert(sizeof(enum E_s8) == 1, "");
enum E_s16 { E_s16_val = -129 };
_Static_assert(sizeof(enum E_s16) == 2, "");
enum E_s32 { E_s32_val = -32769 };
_Static_assert(sizeof(enum E_s32) == 4, "");
enum E_mixed_sign { E_ms_neg = -1, E_ms_pos = 128 };
_Static_assert(sizeof(enum E_mixed_sign) == 2, "");
#pragma enum(pop)

// Without small, the same ranges are int-sized
enum E_neg_default { E_nd_val = -1 };
_Static_assert(sizeof(enum E_neg_default) == 4, "");
enum E_u8_default { E_u8d_val = 255 };
_Static_assert(sizeof(enum E_u8_default) == 4, "");

// A pragma can follow the closing brace of a struct definition
struct S2 { int x; } _Pragma("enum(small)");
enum E_after_struct { E_as_val = 1 };
_Static_assert(sizeof(enum E_after_struct) == 1, "");
#pragma enum(pop)

// The keywords are case insensitive
#pragma enum(SMALL)
enum E_upper { E_up_val = 1 };
_Static_assert(sizeof(enum E_upper) == 1, "");
#pragma enum(Pop)
enum E_upper_restored { E_upr_val = 1 };
_Static_assert(sizeof(enum E_upper_restored) == 4, "");

#pragma enum(Small)
enum E_mixed { E_mx_val = 1 };
_Static_assert(sizeof(enum E_mixed) == 1, "");
#pragma enum(RESET)
enum E_mixed_restored { E_mxr_val = 1 };
_Static_assert(sizeof(enum E_mixed_restored) == 4, "");

#else
// With -fshort-enums: default is already small enums
enum E_short_def { E_sd_val = 1 };
_Static_assert(sizeof(enum E_short_def) == 1, "");
enum E_short_u16 { E_su16_val = 256 };
_Static_assert(sizeof(enum E_short_u16) == 2, "");

#pragma enum(small)
enum E_short_s1 { E_ss1_val = 1 };
_Static_assert(sizeof(enum E_short_s1) == 1, "");

#pragma enum(pop)
enum E_short_r1 { E_sr1_val = 1 };
_Static_assert(sizeof(enum E_short_r1) == 1, "");

// Popping an empty stack emits a warning even with -fshort-enums
#pragma enum(pop) // short-enums-warning {{#pragma enum(pop, ...) failed: stack empty}}

#endif
