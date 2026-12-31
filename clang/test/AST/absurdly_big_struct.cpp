// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit64 %s -triple x86_64-linux-gnu
// RUN: %clang_cc1 -fsyntax-only -verify=expected,bit32 %s -triple armv7-unknown-linux-gnueabi

struct a { // bit64-error {{structure 'a' is too large, which exceeds maximum allowed size of 1152921504606846976 bytes}}
  char x[1ull<<60]; // bit32-error {{array is too large}}
  char x2[1ull<<60]; // bit32-error {{array is too large}}
};

a z[1];
long long x() { return sizeof(a); }
long long x2() { return sizeof(a::x); }
long long x3() { return sizeof(a::x2); }
long long x4() { return sizeof(z); }

// On 32-bit architectures, the struct size must be below (1 << 32).
struct b { // bit32-error {{structure 'b' is too large, which exceeds maximum allowed size of 4294967296 bytes}}
  char c[0xFFFFFFFE];
  char c1[4];
  char c2[2];
};

long long y() { return __builtin_offsetof(b, c2[0]); }

// Records must stay below this size.
#if __SIZEOF_SIZE_T__ == 8
constexpr unsigned long long MaxSize = 1ull << 60;
#else
constexpr unsigned long long MaxSize = 1ull << 32;
#endif

// GH116978: 2^61 bytes after rounding up to the alignment of 'long double';
// the size in bits used to wrap around to 0.
union c { // bit64-error {{structure 'c' is too large, which exceeds maximum allowed size of 1152921504606846976 bytes}}
  short a;
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
  long double d;
};
long long zc() { return sizeof(c); }

// Reaches the limit only through the alignment round-up.
union d { // expected-error {{structure 'd' is too large}}
  char x[MaxSize - 1];
  long double y;
};
long long zd() { return sizeof(d); }

struct e1 { char x[MaxSize / 2]; };
struct e2 { char x[MaxSize / 2]; };
struct e : e1, e2 {}; // expected-error {{structure 'e' is too large}}
long long ze() { return sizeof(e); }

struct f : virtual e1 { // expected-error {{structure 'f' is too large}}
  char y[MaxSize / 2];
};
long long zf() { return sizeof(f); }

template <unsigned long long N> struct h { // expected-error {{structure 'h' is too large}}
  char x[N];
  char y[N];
};
long long zh() { return sizeof(h<MaxSize / 2>); }

// Just below the limit.
struct i {
  char x[MaxSize - 32];
  long double y;
};
static_assert(sizeof(i) == MaxSize - 32 + sizeof(long double), "");

union j {
  char x[MaxSize - 17];
  long double y;
};
static_assert(sizeof(j) == MaxSize - 16, "");

struct k {
  char x[MaxSize / 4];
  char y[MaxSize / 4];
  int z;
};
static_assert(sizeof(k) == MaxSize / 2 + 4, "");

