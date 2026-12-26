// RUN: %check_clang_tidy -std=c++17-or-later %s portability-function-pointer-equality %t

#include <set>

void f();
void g();

void test_unevaluated() {
  // Unevaluated/compile-time contexts cannot be affected by link-time ICF.
  static_assert(f != (g));
  static_assert((&f) != &g);
  if constexpr (f == g) {
    (void)0;
  }
}

void test_lambda_captures() {
  [s = std::set<void (*)()>()](){};
  // CHECK-MESSAGES: :[[@LINE-1]]:4: warning: associative or unordered container 's' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

  std::set<void (*)()> set;
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: associative or unordered container 'set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

  // Not really an issue, because in theory the warning should be omitted
  // before set, but wanted to document this as a known case of a harmless but
  // redundant warning.
  [s = set](){};
  // CHECK-MESSAGES: :[[@LINE-1]]:4: warning: associative or unordered container 's' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
}
