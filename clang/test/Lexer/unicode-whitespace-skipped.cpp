// RUN: %clang_cc1 -x c++ -std=c++23 -pedantic-errors -fsyntax-only -verify %s
// RUN: %clang_cc1 -x c -std=c23 -pedantic-errors -fsyntax-only -verify %s

// expected-error@+2 {{treating character '　' U+3000 as whitespace}}
#if 0
　#line 1
#endif

// expected-error@+2 {{treating character '　' U+3000 as whitespace}}
#if 0
#　line 1
#endif

// expected-error@+2 {{treating character '　' U+3000 as whitespace}}
#if 0
\u3000#line 1
#endif

// expected-error@+2 {{treating character '　' U+3000 as whitespace}}
#if 0
#\u3000line 1
#endif

// Unicode whitespace outside of directives in skipped blocks is also diagnosed
// consistently with non-skipped code.
// expected-error@+5 {{treating character '　' U+3000 as whitespace}}
// expected-error@+5 {{treating character '　' U+3000 as whitespace}}
// expected-error@+5 {{treating character '　' U+3000 as whitespace}}
// expected-error@+5 {{treating character '　' U+3000 as whitespace}}
#if 0
　
　 foo
\u3000
\u3000 foo
#endif

// Unicode whitespace between '#' and 'else' must be recognized consistently
// whether the preceding branch is taken or skipped.

// expected-error@+3 {{taken branch}}
// expected-error@+3 {{treating character '　' U+3000 as whitespace}}
#if 1
#error "taken branch"
#　else
#error "else branch"
#endif

// expected-error@+4 {{treating character '　' U+3000 as whitespace}}
// expected-error@+4 {{else branch}}
#if 0
#error "taken branch"
#　else
#error "else branch"
#endif

// Macro lookahead while evaluating #elif must not diagnose Unicode whitespace
// more than once.
#define F(x) x
// expected-error@+2 {{treating character '　' U+3000 as whitespace}}
#if 0
#elif F　+ 1
#endif

int x;
