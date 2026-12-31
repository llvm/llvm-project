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

// x >> y becomes a 32-bit int when converting to Z3 since y is of type `int`,
// and the unary - becomes `_BitInt(17)` which is stored in 32 bits. Since both
// are stored in 32 bits, no implicit cast was inserted between them, which led
// to a 17-bit constraint being applied to a 32-bit value, causing a crash.

void negate_shift(_BitInt(17) x, int y) {
  x = -(x >> y);
  0 / x / 0; // expected-warning{{Division by zero [core.DivideZero]}}
}

// Same case with unary ~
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
