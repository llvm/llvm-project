// RUN: %clang_cc1 -std=c++98 -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected %s
// RUN: %clang_cc1 -std=c++11 -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected %s
// RUN: %clang_cc1 -std=c++14 -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected %s
// RUN: %clang_cc1 -std=c++17 -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected %s
// RUN: %clang_cc1 -std=c++20 -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected %s
// RUN: %clang_cc1 -std=c++23 -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected %s
// RUN: %clang_cc1 -std=c++2c -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected %s


namespace cwg3005 { // cwg3005: 21

void f(
    int _, // #cwg3005-first-param
    int _)
    // expected-error@-1 {{redefinition of parameter '_'}}
    //   expected-note@#cwg3005-first-param {{previous declaration is here}}
{
    int _;
    // expected-error@-1 {{redefinition of '_'}}
    //   expected-note@#cwg3005-first-param {{previous definition is here}}
}

} // namespace cwg3005

namespace cwg3018 { // cwg3018: partial
#if __cplusplus >= 202400L
#define CWG3018_FOO
#define CWG3018_M defined(CWG3018_FOO)

// expected-error@+2 {{'defined' cannot appear within this context}}
// expected-error@+1 {{expected value in expression}}
#if __has_embed(__FILE__ limit(1 + defined(CWG3018_FOO)))
#endif

// expected-error@+2 {{'defined' cannot appear within this context}}
// expected-error@+1 {{expected value in expression}}
#if __has_embed(__FILE__ limit(0 && defined(CWG3018_FOO)))
#endif

// expected-warning@+3 {{macro expansion producing 'defined' has undefined behavior}}
// expected-error@+2 {{'defined' cannot appear within this context}}
// expected-error@+1 {{expected value in expression}}
#if __has_embed(__FILE__ limit(1 + CWG3018_M))
#endif

#if defined(CWG3018_FOO) && __has_embed(__FILE__ limit(1))
#endif

// FIXME: Per [cpp.embed.param.limit], the preprocessing token 'defined' is
// disallowed anywhere in limit's pp-balanced-token-seq, even when not
// evaluated as a defined-macro-expression.
const unsigned char data[] = {
#embed __FILE__ limit(1 + __has_embed(__FILE__ prefix(defined)))
};
#if __has_embed(__FILE__ limit(1 + __is_identifier(defined)))
#endif

#undef CWG3018_M
#undef CWG3018_FOO
#endif
} // namespace cwg3018

namespace cwg3035 { // cwg3035: no
#if __cplusplus >= 201103L
static union {
  int x = [] { return 42; }();
  // FIXME-error@-1 {{lambda expressions are not allowed in anonymous unions}}
};
#endif
} // namespace cwg3035

// cwg3058: na

// cwg3088 is in cwg3088.cpp
