// RUN: %clang_cc1 -verify -std=c2y -ffreestanding -Wall -pedantic %s
// RUN: %clang_cc1 -verify -std=c23 -ffreestanding -Wall -pedantic %s
// RUN: %clang_cc1 -verify -std=c2y -ffreestanding -Wall -pedantic -triple i386-unknown-linux-gnu %s

/* WG14 N3902: Yes
 * Removing the Implementation-Defined Signedness of Bit-Fields, v3
 *
 * A bit-field declared with int is signed, however int is spelled. Clang has
 * always behaved this way.
 *
 * Each case initializes a constexpr bit-field with -1, which is an error if
 * the bit-field is unsigned, and checks that it reads back as -1.
 */

#include <stddef.h>
#include <stdint.h>

// An unsigned bit-field fails the check used below.
struct unsigned_test { unsigned int b : 1; };
constexpr struct unsigned_test bad = { -1 }; // expected-error {{constexpr initializer evaluates to -1 which is not exactly representable in type 'unsigned int'}}

// Detection idiom from the paper (section 7).
struct signed_test { int b : 1; };
constexpr struct signed_test test = { -1 };
static_assert(test.b == -1);

// Plain int is signed int.
struct plain {
  int i : 20;
  signed int si : 20;
};
constexpr struct plain p = { -1, -1 };
static_assert(p.i == -1);
static_assert(p.si == -1);

// short, long and long long bit-fields are signed.
struct other_types {
  short s : 8;
  long l : 8;
  long long ll : 8;
};
constexpr struct other_types o = { -1, -1, -1 };
static_assert(o.s == -1);
static_assert(o.l == -1);
static_assert(o.ll == -1);

// Question 1: typedefs that must be signed.
struct s1 {
  ptrdiff_t b1a : 20;
  int32_t b1b : 20;
};
constexpr struct s1 v1 = { -1, -1 };
static_assert(v1.b1a == -1);
static_assert(v1.b1b == -1);

// Question 2: typedef redefined from int to signed int.
typedef int T;
typedef signed int T;
struct s2 {
  T b2 : 20;
};
constexpr struct s2 v2 = { -1 };
static_assert(v2.b2 == -1);

// Question 3: typeof yielding int.
int i;
signed int si;
extern int x;
extern signed int x;
signed short s;

struct s3a {
  typeof(int) b3a : 20;
  typeof(signed int) b3b : 20;
  typeof(i) b3c : 20;
  typeof(si) b3d : 20;
  typeof((int)si) b3e : 20;
  typeof((signed int)i) b3f : 20;
};
constexpr struct s3a v3a = { -1, -1, -1, -1, -1, -1 };
static_assert(v3a.b3a == -1);
static_assert(v3a.b3b == -1);
static_assert(v3a.b3c == -1);
static_assert(v3a.b3d == -1);
static_assert(v3a.b3e == -1);
static_assert(v3a.b3f == -1);

struct s3b {
  typeof(x) b3g : 20;     // composite type of int and signed int
  typeof(i + si) b3h : 20; // usual arithmetic conversions
};
constexpr struct s3b v3b = { -1, -1 };
static_assert(v3b.b3g == -1);
static_assert(v3b.b3h == -1);

struct s3c {
  typeof(+s) b3i : 20;     // integer promotions
  typeof(s == s) b3j : 20; // comparison result
  typeof(0) b3k : 20;      // integer literal
  typeof(-1) b3l : 20;     // negated integer literal
};
constexpr struct s3c v3c = { -1, -1, -1, -1 };
static_assert(v3c.b3i == -1);
static_assert(v3c.b3j == -1);
static_assert(v3c.b3k == -1);
static_assert(v3c.b3l == -1);

// Question 4: _BitInt(N) bit-fields are signed.
struct s4 {
  _BitInt(32) b4 : 20;
};
constexpr struct s4 v4 = { -1 };
static_assert(v4.b4 == -1);

// Question 5 (_BitInt(1) b : 1) is not tested; the paper contradicts itself on
// it.

// EXAMPLE 3 in 6.7.9p6, as revised by the paper; checks that it parses.
typedef signed int t;
struct tag {
  unsigned t : 4;
  const t : 5;
};
constexpr struct tag tg = { 15 };
static_assert(tg.t == 15);
