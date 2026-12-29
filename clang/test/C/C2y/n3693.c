// RUN: %clang_cc1 -verify=expected,c2y -std=c2y -Wall -pedantic -Wvla -Wno-unused %s
// RUN: %clang_cc1 -verify=expected,c23 -std=c23 -Wall -pedantic -Wvla -Wno-unused %s
// RUN: %clang_cc1 -verify=expected,c2y -std=c2y -Wall -pedantic -Wvla -Wno-unused -fexperimental-new-constant-interpreter %s

/* WG14 N3693: Clang 24
 * Integer Constant Expression-Initialized const Integer-Typed Declarations are
 * Implicitly constexpr
 *
 * In C2y, a const, non-volatile, non-atomic integer object with no linkage or
 * internal linkage that is initialized with an integer constant expression is
 * a named constant. Earlier modes keep folding these as a GNU extension.
 */

// The EXAMPLE added to 6.6.1 by the paper.
int file_d0 = 1;
thread_local int file_d1 = 1;
extern int file_d2;
static int file_d3 = 1;
thread_local static int file_d4 = 1;
const int file_d5 = 1;
constexpr int file_d6 = 1;
static const int file_d7 = 1;
thread_local const static int file_d8 = 1;
thread_local const int file_d9 = 1;

int file_d2 = 1;

int main(int argc, char *argv[]) {
  int block_d0 = 1;
  extern int block_d1;
  static int block_d2 = 1;
  thread_local static int block_d3 = 1;
  const int block_d4 = 1;
  const int block_d5 = file_d6;
  const int block_d6 = block_d4;
  static const int block_d7 = 1;
  static const int block_d8 = file_d5;
  static const int block_d9 = file_d6;
  constexpr int block_d10 = 1;
  static constexpr int block_d11 = 1;
  int block_d12 = argc;
  const int block_d13 = argc;
  const int block_d14 = block_d0;
  const volatile int block_d15 = 1;
  thread_local const static int block_d16 = 1;

  static_assert(file_d6 == 1);
  static_assert(file_d7 == 1);   // c23-warning {{folding it to a constant is a GNU extension}}
  static_assert(file_d8 == 1);   // c23-warning {{folding it to a constant is a GNU extension}}
  static_assert(block_d4 == 1);  // c23-warning {{folding it to a constant is a GNU extension}}
  static_assert(block_d5 == 1);  // c23-warning {{folding it to a constant is a GNU extension}}
  static_assert(block_d6 == 1);  // c23-warning {{folding it to a constant is a GNU extension}}
  static_assert(block_d7 == 1);  // c23-warning {{folding it to a constant is a GNU extension}}
  static_assert(block_d9 == 1);  // c23-warning {{folding it to a constant is a GNU extension}}
  static_assert(block_d10 == 1);
  static_assert(block_d11 == 1);
  static_assert(block_d16 == 1); // c23-warning {{folding it to a constant is a GNU extension}}

  // These are not named constants in any mode.
  static_assert(file_d5 == 1);   // expected-warning {{folding it to a constant is a GNU extension}}
  static_assert(block_d8 == 1);  // expected-warning {{folding it to a constant is a GNU extension}}
  return 0;
}

int block_d1 = 1;

// Named constants can be used wherever an integer constant expression is
// required.
static const int N = 3;
int file_array[N];               /* c23-warning {{variable length array used}}
                                    c23-warning {{variable length array folded to constant array as an extension}}
                                  */
enum { Enumerator = N };         // c23-warning {{folding it to a constant is a GNU extension}}
struct S { unsigned bits : N; }; // c23-warning {{folding it to a constant is a GNU extension}}

void uses(int i) {
  const int n = 3;
  int array[n] = { 1, 2, 3 };    /* c23-warning {{variable length array used}}
                                    c23-warning {{variable length array folded to constant array as an extension}}
                                  */
  static_assert(sizeof(array) == 3 * sizeof(int));
  switch (i) {
  case n:                        // c23-warning {{folding it to a constant is a GNU extension}}
    break;
  }
}

// The initializer may be in braces, or be the empty initializer.
static const int braced = { 4 };
static const int empty = {};
static_assert(braced == 4);      // c23-warning {{folding it to a constant is a GNU extension}}
static_assert(empty == 0);       // c23-warning {{folding it to a constant is a GNU extension}}

// Any integer type qualifies, including bool, enumerations, and bit-precise
// integer types.
enum E { EA = 5 };
static const bool b = true;
static const enum E e = EA;
static const _BitInt(12) bi = 6;
static_assert(b);                // c23-warning {{folding it to a constant is a GNU extension}}
static_assert(e == EA);          // c23-warning {{folding it to a constant is a GNU extension}}
static_assert(bi == 6);          // c23-warning {{folding it to a constant is a GNU extension}}

// The initializer must be an integer constant expression.
static const int not_ice = file_d5;
static_assert(not_ice == 1);     // expected-warning {{folding it to a constant is a GNU extension}}

// Volatile, atomic, and non-integer types are excluded.
static const volatile int vol = 1;
static const _Atomic int atom = 1;
static const double dbl = 1.0;
static_assert(vol == 1);         // expected-error {{static assertion expression is not an integral constant expression}}
static_assert(atom == 1);        // expected-warning {{folding it to a constant is a GNU extension}}
static_assert((int)dbl == 1);    // expected-warning {{folding it to a constant is a GNU extension}}
