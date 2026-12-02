// RUN: %clang_analyze_cc1 -triple x86_64-unknown-linux-gnu -w -verify %s \
// RUN:   -analyzer-checker=core \
// RUN:   -analyzer-config crosscheck-with-z3=true
// RUN: %clang_analyze_cc1 -triple x86_64-unknown-linux-gnu -w -verify %s \
// RUN:   -analyzer-checker=core \
// RUN:   -analyzer-config crosscheck-with-z3=true \
// RUN:   -analyzer-config support-symbolic-integer-casts=true
// RUN: %clang_analyze_cc1 -triple x86_64-unknown-linux-gnu -w -verify %s \
// RUN:   -analyzer-checker=core \
// RUN:   -analyzer-constraints=unsupported-z3

// REQUIRES: z3

// The SMT conversion of a shift applies the usual arithmetic conversions to
// both operands, so '(_BitInt(17))b >> (int)a' becomes a 32-bit int bitvector.
// The unary operator on top of it has type _BitInt(17), and the missing
// implicit cast back to that type was only added when the storage sizes of
// the two types differed. _BitInt(17) and int are both stored in 32 bits, so
// no cast was added and a 32-bit bitvector ended up labelled as a 17-bit
// _BitInt. Comparing it against a 17-bit constraint value then failed with
// "AST's must have the same sort!".

int a;
_BitInt(17) b;
void negate_shift(void) {
  b = -(b >> a);
  0 / b / 0; // expected-warning{{Division by zero [core.DivideZero]}}
}

void complement_shift(_BitInt(17) x, int y) {
  _BitInt(17) r = ~(x >> y);
  0 / r / 0; // expected-warning{{Division by zero [core.DivideZero]}}
}

void complement_unsigned_shift(unsigned _BitInt(17) x, int y) {
  unsigned _BitInt(17) r = ~(x << y);
  0 / r / 0; // expected-warning{{Division by zero [core.DivideZero]}}
}

// Wider than int: on x86_64 the shift is done in 64-bit long, which is also
// how _BitInt(40) is stored.
void negate_shift_by_long(_BitInt(40) x, long y) {
  _BitInt(40) r = -(x >> y);
  0 / r / 0; // expected-warning{{Division by zero [core.DivideZero]}}
}

// _BitInt(32) has the same value width as int on x86_64, so the shift result
// already has the width the unary operator expects and no cast is needed.
void negate_shift_32(_BitInt(32) x, int y) {
  _BitInt(32) r = -(x >> y);
  0 / r / 0; // expected-warning{{Division by zero [core.DivideZero]}}
}
