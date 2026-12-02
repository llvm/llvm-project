// RUN: %clang_cc1 -fsyntax-only -std=c23 -verify %s

// This is the latest version of fallthrough that we support.
_Static_assert(__has_c_attribute(fallthrough) == 201910L);

void f(int n) {
  switch (n) {
  case 0:
    n += 1;
    [[fallthrough]]; // ok
  case 1:
    if (n) {
      [[fallthrough]]; // ok
    } else {
      return;
    }
  case 2:
    for (int n = 0; n != 10; ++n)
      [[fallthrough]]; // expected-error {{does not directly precede switch label}} \
                       // expected-warning {{ISO C does not allow an attribute list to appear here}}
  case 3:
    while (1)
      [[fallthrough]]; // expected-error {{does not directly precede switch label}} \
      // expected-warning {{ISO C does not allow an attribute list to appear here}}
  case 4:
    while (0)
      [[fallthrough]]; // expected-error {{does not directly precede switch label}} \
      // expected-warning {{ISO C does not allow an attribute list to appear here}}
  case 5:
    do [[fallthrough]]; while (1); // expected-error {{does not directly precede switch label}} \
    // expected-warning {{ISO C does not allow an attribute list to appear here}}
  case 6:
    do [[fallthrough]]; while (0); // expected-error {{does not directly precede switch label}} \
    // expected-warning {{ISO C does not allow an attribute list to appear here}}
  case 7:
    switch (n) {
    case 0:
      // FIXME: This should be an error, even though the next thing we do is to
      // fall through in an outer switch statement.
      [[fallthrough]];
    }
  case 8:
    [[fallthrough]]; // expected-error {{does not directly precede switch label}}
    goto label;
  label:
  case 9:
    n += 1;
  case 10: // no warning, -Wimplicit-fallthrough is not enabled in this test, and does not need to
           // be enabled for these diagnostics to be produced.
    break;
  }
}

[[fallthrough]] typedef int n1; // expected-error {{'fallthrough' attribute cannot be applied to a declaration}}
typedef int [[fallthrough]] n2; // expected-error {{'fallthrough' attribute cannot be applied to types}}
typedef int n3 [[fallthrough]]; // expected-error {{'fallthrough' attribute cannot be applied to a declaration}}

enum [[fallthrough]] E { // expected-error {{'fallthrough' attribute cannot be applied to a declaration}}
  One
};
struct [[fallthrough]] S { // expected-error {{'fallthrough' attribute cannot be applied to a declaration}}
  int i;
};

[[fallthrough]] // expected-error {{'fallthrough' attribute cannot be applied to a declaration}}
void g(void) {
  [[fallthrough]] int n; // expected-error {{'fallthrough' attribute cannot be applied to a declaration}}
  [[fallthrough]] ++n; // expected-error {{'fallthrough' attribute only applies to empty statements}}

  switch (n) {
    // FIXME: This should be an error.
    [[fallthrough]];
    return;

  case 0:
    [[fallthrough, fallthrough]]; // ok
  case 1:
    [[fallthrough(0)]]; // expected-error {{argument list}}
  case 2:
    break;
  }
}

// Fallthrough in a GNU statement expression used as a VarDecl initializer
// must not crash FallthroughMapper when another fallthrough exists later.
int stmt_expr_fallthrough_init(int a) {
  int b = ({
    int c = 0;
    switch (a) {
    case 1:
      c = 1;
      [[fallthrough]];
    case 2:
      c += 2;
    }
    c;
  });
  switch (a) {
  case 1:
    b++;
    [[fallthrough]];
  default:
    b++;
  }
  return b;
}

