// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit64 -triple x86_64-linux-gnu %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit64 -triple x86_64-pc-windows-msvc %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit32 -triple i686-linux-gnu %s

// Records must stay below this size.
#if __SIZEOF_SIZE_T__ == 8
#define MAX_SIZE (1ull << 60)
#else
#define MAX_SIZE (1ull << 32)
#endif

// GH116978: 2^61 bytes after rounding up to the alignment of 'long double';
// the size in bits used to wrap around to 0.
union S { // bit64-error {{structure 'S' is too large, which exceeds maximum allowed size of 1152921504606846976 bytes}}
  short a;
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
  long double __added_field__;
};
_Static_assert(sizeof(union S) != 0, "");

// Reaches the limit only through the alignment round-up.
union U { // expected-error {{structure 'U' is too large}}
  char b[MAX_SIZE - 1];
  _Alignas(16) char c;
};
_Static_assert(sizeof(union U) != 0, "");

struct T { // expected-error {{structure 'T' is too large}}
  char a[MAX_SIZE / 2];
  char b[MAX_SIZE / 2];
};
_Static_assert(sizeof(struct T) != 0, "");

struct E {
  char c[MAX_SIZE / 8];
};
struct E ok[7];
struct E arr[16]; // expected-error {{array is too large}}

// Just below the limit.
struct Below {
  char a[MAX_SIZE - 32];
  long double d;
};
_Static_assert(sizeof(struct Below) == MAX_SIZE - 32 + sizeof(long double), "");

union BelowU {
  char a[MAX_SIZE - 17];
  long double d;
};
_Static_assert(sizeof(union BelowU) == MAX_SIZE - 16, "");

struct Big {
  char a[MAX_SIZE / 4];
  char b[MAX_SIZE / 4];
  int c;
};
_Static_assert(sizeof(struct Big) == MAX_SIZE / 2 + 4, "");
