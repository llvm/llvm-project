// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -include %s -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -emit-pch -o %t %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -include-pch %t -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -include-pch %t -fsyntax-only -verify -fexperimental-new-constant-interpreter %s
// expected-no-diagnostics

#ifndef HEADER
#define HEADER

constexpr bool equal(const char8_t *LHS, const char8_t *RHS) {
  while (*LHS && *LHS == *RHS) {
    ++LHS;
    ++RHS;
  }
  return *LHS == *RHS;
}

constexpr const char8_t *IntName = __builtin_mangled_name(int);

template <class T> constexpr const char8_t *name() {
  return __builtin_mangled_name(T);
}

template <class T> constexpr bool is_int() {
  return __is_same(T, int);
}

#else

static_assert(equal(IntName, u8"_ZTSi"));
static_assert(equal(name<long>(), u8"_ZTSl"));
static_assert(is_int<int>());
static_assert(!is_int<long>());

#endif
