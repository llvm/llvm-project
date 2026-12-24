// RUN: %clang_cc1 -triple x86_64 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64 -fsyntax-only -verify -ffixed-point -DFIXED_POINT %s

#if !__has_extension(pragma_clang_fp_accuracy)
#error "expected pragma_clang_fp_accuracy extension"
#endif

// File scope is allowed.
#pragma clang fp accuracy(2.5)
#pragma clang fp accuracy(default)

#define ACC 2.5
#define DEFAULT_ACC default

void valid(void) {
  {
#pragma clang fp accuracy(2.5)
  }
  {
#pragma clang fp accuracy(3)
  }
  {
#pragma clang fp accuracy(0)
  }
  {
#pragma clang fp accuracy(0.0)
  }
  {
#pragma clang fp accuracy(0x10)
  }
  {
#pragma clang fp accuracy(0x1p1)
  }
  {
#pragma clang fp accuracy(25e-1)
  }
  {
#pragma clang fp accuracy(1e4)
  }
  {
#pragma clang fp accuracy(1e30)
  }
  {
#pragma clang fp accuracy(18446744073709551615)
  }
  {
#pragma clang fp accuracy(1e-30)
  }
  {
#pragma clang fp accuracy(2.5f)
  }
  {
#pragma clang fp accuracy(2.5L)
  }
  {
#pragma clang fp accuracy(3u)
  }
  {
#pragma clang fp accuracy(3ull)
  }
  {
#pragma clang fp accuracy(default)
  }
  {
#pragma clang fp accuracy(ACC)
  }
  {
#pragma clang fp accuracy(DEFAULT_ACC)
  }
  {
#pragma clang fp reciprocal(on) accuracy(2.5) contract(fast)
  }
  {
// The last value wins.
#pragma clang fp accuracy(1) accuracy(2)
  }
  {
#pragma clang fp accuracy(2.5)
    {
#pragma clang fp accuracy(default)
    }
  }
}

void invalid_type_wide_string(void) {
// expected-error@+1 {{unexpected argument 'L"2.5"' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(L"2.5")
}

void invalid_type_utf8_string(void) {
// expected-error@+1 {{unexpected argument 'u8"2.5"' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(u8"2.5")
}

void invalid_type_keyword_double(void) {
// expected-error@+1 {{unexpected argument 'double' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(double)
}

void invalid_identifier(void) {
// expected-error@+1 {{unexpected argument 'foo' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(foo)
}

void invalid_identifier_case(void) {
// expected-error@+1 {{unexpected argument 'DEFAULT' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(DEFAULT)
}

void invalid_plus(void) {
// expected-error@+1 {{unexpected argument '+' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(+1)
}

void invalid_parens(void) {
// expected-error@+1 {{unexpected argument '(' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy((2.5))
}

void invalid_expression(void) {
// expected-error@+1 {{expected ')'}}
#pragma clang fp accuracy(1+1)
}

#ifdef FIXED_POINT
void invalid_fixed_point(void) {
// expected-error@+1 {{unexpected argument '0.5k' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy(0.5k)
}
#endif

void invalid_literal(void) {
// expected-error@+1 {{invalid suffix '.3' on floating constant}}
#pragma clang fp accuracy(1.2.3)
}

void invalid_hex_literal(void) {
// expected-error@+1 {{hexadecimal floating constant requires an exponent}}
#pragma clang fp accuracy(0x1.8)
}

void invalid_suffix(void) {
// expected-error@+1 {{invalid suffix 'ulp' on floating constant}}
#pragma clang fp accuracy(2.5ulp)
}

void missing_paren(void) {
// expected-error@+1 {{expected '('}}
#pragma clang fp accuracy 2.5
}

void missing_argument(void) {
// expected-error@+1 {{unexpected argument ')' to '#pragma clang fp accuracy'; expected a non-negative integer or floating-point literal, or 'default'}}
#pragma clang fp accuracy()
}

void missing_argument_eod(void) {
// expected-error@+1 {{expected '('}}
#pragma clang fp accuracy
}

void missing_rparen(void) {
// expected-error@+1 {{expected ')'}}
#pragma clang fp accuracy(2.5
}

void too_many_arguments(void) {
// expected-error@+1 {{expected ')'}}
#pragma clang fp accuracy(1, 2)
}

void extra_tokens(void) {
// expected-warning@+1 {{extra tokens at end of '#pragma clang fp' - ignored}}
#pragma clang fp accuracy(1) *
}

void extra_identifier(void) {
// expected-error@+1 {{invalid option 'junk'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}}
#pragma clang fp accuracy(1) junk
}

void bad_option_spelling(void) {
// expected-error@+1 {{invalid option 'Accuracy'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}}
#pragma clang fp Accuracy(1)
}

float placement(float x, float y) {
  float z = x / y;
// expected-error@+1 {{'#pragma clang fp' can only appear at file scope or at the start of a compound statement}}
#pragma clang fp accuracy(2.5)
  return z;
}

struct S {
  int a;
// expected-error@+1 {{this pragma cannot appear in struct declaration}}
#pragma clang fp accuracy(2.5)
  int b;
};
