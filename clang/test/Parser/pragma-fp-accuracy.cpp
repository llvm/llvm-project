// RUN: %clang_cc1 -triple x86_64 -fsyntax-only -verify -std=c++20 %s

#if !__has_extension(pragma_clang_fp_accuracy)
#error "expected pragma_clang_fp_accuracy extension"
#endif

namespace ns {
#pragma clang fp accuracy(1)
}

template <typename T> T valid_template(T x, T y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

auto valid_lambda = [](float x, float y) {
#pragma clang fp accuracy(2.5)
  return x / y;
};

void invalid_true() {
// expected-error@+1 {{unexpected argument 'true' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(true)
}

void invalid_nullptr() {
// expected-error@+1 {{unexpected argument 'nullptr' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(nullptr)
}

void invalid_utf16_string() {
// expected-error@+1 {{unexpected argument 'u"2.5"' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(u"2.5")
}

void invalid_utf8_char() {
// expected-error@+1 {{unexpected argument 'u8'a'' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(u8'a')
}

constexpr float Accuracy = 2.5f;
void invalid_constexpr_variable() {
// expected-error@+1 {{unexpected argument 'Accuracy' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(Accuracy)
}

template <int N> float invalid_template_parameter(float x, float y) {
// expected-error@+1 {{unexpected argument 'N' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(N)
  return x / y;
}

constexpr long double operator""_ulp(long double V) { return V; }
void invalid_user_defined_literal() {
// expected-error@+1 {{unexpected argument '2.5_ulp' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(2.5_ulp)
}

void invalid_user_defined_integer_literal() {
// expected-error@+1 {{unexpected argument '3_ulp' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(3_ulp)
}

void valid_digit_separator() {
#pragma clang fp accuracy(1'000)
}

struct S {
// expected-error@+1 {{this pragma cannot appear in struct declaration}}
#pragma clang fp accuracy(2.5)
  float f(float x, float y) {
#pragma clang fp accuracy(2.5)
    return x / y;
  }
};

float in_expression(float x, float y) {
  return x / y +
// expected-error@+1 {{expected expression}}
#pragma clang fp accuracy(2.5)
    x;
}
