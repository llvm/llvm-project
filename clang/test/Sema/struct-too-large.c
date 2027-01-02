// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit64 -triple x86_64-linux-gnu %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit64 -triple x86_64-pc-windows-msvc %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit32 -triple i686-linux-gnu %s

// A record whose size reaches 2^60 bytes (2^32 on 32-bit targets) is diagnosed
// when its definition completes, whether or not its layout is ever needed.

#if __SIZEOF_SIZE_T__ == 8
#define MAX_SIZE (1ull << 60)
#else
#define MAX_SIZE (1ull << 32)
#endif

// GH63566: the size in bits wrapped around and IRGen asserted.
struct T { // bit64-error {{structure 'T' is too large, which exceeds maximum allowed size of 1152921504606846976 bytes}}
  short a;
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
};
void c(void) { struct T d = {5}; }

struct T2 { // bit64-error {{structure 'T2' is too large}}
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
  short a;
};

// GH116978: the alignment round-up wrapped the size to 0.
union S { // bit64-error {{structure 'S' is too large}}
  short a;
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
  long double d;
};
void bar(union S *);
void foo(void) {
  union S s = {5};
  bar(&s);
}

// GH36427
struct { // bit64-error {{structure '' is too large}}
  char a[1200000000000000000]; // bit32-error {{array is too large}}
  char b[1200000000000000000]; // bit32-error {{array is too large}}
} anon;

// Diagnosed even when no object of the type is created.
struct P { // bit64-error {{structure 'P' is too large}}
  char x[MAX_SIZE]; // bit32-error {{array is too large}}
};
typedef struct P PT;
PT *pp;

// Reaches the limit only through padding.
union U { // expected-error {{structure 'U' is too large}}
  char b[MAX_SIZE - 1];
  _Alignas(16) char c;
};

struct A { // expected-error {{structure 'A' is too large}}
  char a[MAX_SIZE - 64];
  _Alignas(128) char b;
};

struct __attribute__((aligned(128))) AL { // expected-error {{structure 'AL' is too large}}
  char a[MAX_SIZE - 64];
};

struct BF { // expected-error {{structure 'BF' is too large}}
  char a[MAX_SIZE - 1];
  int b : 7;
};

struct Sum { // expected-error {{structure 'Sum' is too large}}
  char a[MAX_SIZE / 2];
  char b[MAX_SIZE / 2];
};

struct Half { char x[MAX_SIZE / 2]; };
struct Nested { // expected-error {{structure 'Nested' is too large}}
  struct Half a;
  struct Half b;
};

// The element size counts towards the array limit.
struct E { char c[MAX_SIZE / 8]; };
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

struct Flex {
  char a[MAX_SIZE - 1];
  char f[];
};
_Static_assert(sizeof(struct Flex) == MAX_SIZE - 1, "");
