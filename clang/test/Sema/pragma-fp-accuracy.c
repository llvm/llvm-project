// RUN: %clang_cc1 -triple x86_64 -fsyntax-only -verify %s

// Check the values accepted by '#pragma clang fp accuracy'. The value must be
// a non-negative numeric literal; infinities, NaNs and values of other types
// are rejected.

// These match the definitions in glibc's math.h.
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
#define HUGE_VAL (__builtin_huge_val())

void inf_identifier(void) {
// expected-error@+1 {{unexpected argument 'inf' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(inf)
}

void infinity_macro(void) {
// expected-error@+1 {{unexpected argument '(' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(INFINITY)
}

void huge_val_macro(void) {
// expected-error@+1 {{unexpected argument '(' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(HUGE_VAL)
}

void inf_builtin(void) {
// expected-error@+1 {{unexpected argument '__builtin_inff' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(__builtin_inff())
}

void inf_division(void) {
// expected-error@+1 {{expected ')'}}
#pragma clang fp accuracy(1.0/0.0)
}

void nan_identifier(void) {
// expected-error@+1 {{unexpected argument 'nan' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(nan)
}

void nan_macro(void) {
// expected-error@+1 {{unexpected argument '(' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(NAN)
}

void nan_builtin(void) {
// expected-error@+1 {{unexpected argument '__builtin_nanf' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(__builtin_nanf(""))
}

void nan_division(void) {
// expected-error@+1 {{expected ')'}}
#pragma clang fp accuracy(0.0/0.0)
}

void negative(void) {
// expected-error@+1 {{unexpected argument '-' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(-1.0)
}

void negative_zero(void) {
// expected-error@+1 {{unexpected argument '-' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(-0.0)
}

// Values of other types.

void type_string(void) {
// expected-error@+1 {{unexpected argument '"2.5"' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy("2.5")
}

void type_char(void) {
// expected-error@+1 {{unexpected argument ''2'' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy('2')
}

void type_imaginary(void) {
// expected-error@+1 {{unexpected argument '2.5i' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(2.5i)
}

void type_cast(void) {
// expected-error@+1 {{unexpected argument '(' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy((float)2.5)
}

struct S {
  float f;
};
void type_compound_literal(void) {
// expected-error@+1 {{unexpected argument '(' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy((struct S){2.5f})
}

void type_variable(float acc) {
// expected-error@+1 {{unexpected argument 'acc' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(acc)
}

const float ConstAccuracy = 2.5f;
void type_const_variable(void) {
// expected-error@+1 {{unexpected argument 'ConstAccuracy' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(ConstAccuracy)
}

enum { EnumAccuracy = 2 };
void type_enum(void) {
// expected-error@+1 {{unexpected argument 'EnumAccuracy' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(EnumAccuracy)
}

void type_address(void) {
// expected-error@+1 {{unexpected argument '&' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(&ConstAccuracy)
}

void type_function(void) {
// expected-error@+1 {{unexpected argument 'type_function' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(type_function)
}

void type_keyword(void) {
// expected-error@+1 {{unexpected argument 'float' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(float)
}

void type_sizeof(void) {
// expected-error@+1 {{unexpected argument 'sizeof' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(sizeof(float))
}

// Literals are accepted and clamped to the representable range, including
// literals too large for their type.

void limits(void) {
  {
#pragma clang fp accuracy(__FLT_MAX__)
  }
  {
#pragma clang fp accuracy(__DBL_MAX__)
  }
  {
#pragma clang fp accuracy(1e39)
  }
  {
#pragma clang fp accuracy(__FLT_DENORM_MIN__)
  }
  {
#pragma clang fp accuracy(1e-400)
  }
  {
#pragma clang fp accuracy(18446744073709551615u)
  }
  {
#pragma clang fp accuracy(1e999)
  }
  {
#pragma clang fp accuracy(1e999f)
  }
  {
#pragma clang fp accuracy(0x1p99999)
  }
  {
#pragma clang fp accuracy(1000000000000000000000)
  }
}
