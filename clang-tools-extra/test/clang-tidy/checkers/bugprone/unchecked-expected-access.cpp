// RUN: %check_clang_tidy -std=c++23-or-later %s bugprone-unchecked-expected-access %t -- -- -I %S/Inputs/unchecked-expected-access

#include "std/types/expected.h"
#include <utility>

struct Foo {
  void foo() const {}
};

// Value and error accesses.

void value_and_error_access(std::expected<int, int> e) {
  e.value();
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unchecked access to 'std::expected' value
  if (e) {
    *e;
    e.error();
    // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: unchecked access to 'std::expected' error
  } else {
    e.error();
  }
}

void unchecked_arrow_operator_access(std::expected<Foo, int> e) {
  e->foo();
  // CHECK-MESSAGES: :[[@LINE-1]]:4: warning: unchecked access to 'std::expected' value
}

// Comparisons.

void comparisons(std::expected<int, int> a, std::expected<int, int> b) {
  if (a == b && b)
    *a;
  if (a == 5)
    *a;
  if (a != 5)
    *a;
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unchecked access to 'std::expected' value
  if (a == std::unexpected(1))
    a.error();
}

// Constructors, assignments and `emplace`.

void constructors_assignments_and_emplace(std::expected<int, int> a,
                                          std::expected<long, int> b,
                                          bool cond) {
  std::expected<int, int> e;
  *e;
  e = std::unexpected(1);
  *e;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: unchecked access to 'std::expected' value
  e.error();

  if (b) {
    std::expected<int, int> c(b);
    *c;
  }

  if (cond)
    a.emplace(1);
  *a;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: unchecked access to 'std::expected' value
}

// `transform`, `std::forward` and calls returning an expected.

int transform(std::expected<int, int> e) {
  auto r = e.transform([](int v) { return v + 1; });
  if (!e)
    return *r;
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: unchecked access to 'std::expected' value
  return *r;
}

int forward(std::expected<int, int> &e) {
  if (!e)
    return 0;
  return *std::forward<std::expected<int, int> &>(e);
}

int function_pointer(std::expected<int, int> (*fp)(), bool cond) {
  auto e = fp();
  if (cond) {
    if (!e)
      return 0;
  }
  if (cond)
    return *e;
  return *e;
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: unchecked access to 'std::expected' value
}

// Templates are analyzed through their instantiations.

template <class Exp> int forward_without_check(Exp &&e) {
  return *std::forward<Exp>(e);
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: unchecked access to 'std::expected' value
}

int instantiate_forward_without_check(std::expected<int, int> e) {
  return forward_without_check(e);
}

template <class Exp> int forward_after_check(Exp &&e) {
  if (!e)
    return 0;
  return *std::forward<Exp>(e);
}

int instantiate_forward_after_check(std::expected<int, int> e) {
  return forward_after_check(e);
}

template <class T> T uninstantiated(std::expected<T, int> e) {
  return *e;
}

// Constructor initializers.

struct InitFromExpected {
  InitFromExpected(std::expected<int, int> e) : x(*e) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:51: warning: unchecked access to 'std::expected' value
  int x;
};

struct InitReferenceFromExpected {
  InitReferenceFromExpected(const std::expected<int, int> &e) : x(e.error()) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:69: warning: unchecked access to 'std::expected' error
  const int &x;
};

// Accesses inside macros are reported where the macro is used.

#define DEREF(x) *x

void access_in_macro(std::expected<int, int> e) {
  DEREF(e);
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: unchecked access to 'std::expected' value
}

// Lambdas are not analyzed yet.

void lambda(std::expected<int, int> e) {
  [&e] { *e; }();
}
