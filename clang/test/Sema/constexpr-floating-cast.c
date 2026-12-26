// RUN: %clang_cc1 -std=c23 -triple x86_64 -pedantic-errors -verify %s
// RUN: %clang_cc1 -std=c23 -triple x86_64 -pedantic-errors -verify -fexperimental-new-constant-interpreter %s

struct Inner { float f; };
struct Outer { double d; struct Inner inner; };

constexpr double two = 2.0;
constexpr struct Outer outer = {3.0, {4.0f}};

static_assert((int)two == 2);
static_assert((int)(two) == 2);
static_assert((int)outer.d == 3);
static_assert((int)outer.inner.f == 4);

int array[(int)two];
struct BitField { int width : (int)two; };
enum E { Enumerator = (int)two };

void test(int n) {
  switch (n) {
  case (int)two:
    break;
  }
}

constexpr double too_big = 1e30;
int overflow[(int)too_big]; // expected-error {{variable length array declaration not allowed at file scope}}

const double not_constexpr = 2.0;
static_assert((int)not_constexpr == 2); // expected-error {{folding it to a constant is a GNU extension}}

const struct Outer *ptr = &outer;
static_assert((int)ptr->d == 3); // expected-error {{static assertion expression is not an integral constant expression}}

static_assert((int)(two + 1.0) == 3); // expected-error {{folding it to a constant is a GNU extension}}
