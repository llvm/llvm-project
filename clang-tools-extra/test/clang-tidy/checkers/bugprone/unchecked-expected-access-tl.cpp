// RUN: %check_clang_tidy -std=c++17-or-later %s bugprone-unchecked-expected-access %t -- -- -I %S/Inputs/unchecked-expected-access

#include "tl/expected.hpp"

struct Foo {
  void foo() const {}
};

void unchecked_access(tl::expected<Foo, int> e) {
  e.value();
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unchecked access to 'tl::expected' value [bugprone-unchecked-expected-access]
  *e;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: unchecked access to 'tl::expected' value [bugprone-unchecked-expected-access]
  e->foo();
  // CHECK-MESSAGES: :[[@LINE-1]]:4: warning: unchecked access to 'tl::expected' value [bugprone-unchecked-expected-access]
  e.error();
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unchecked access to 'tl::expected' error [bugprone-unchecked-expected-access]
}

void checked_access(tl::expected<int, int> e) {
  if (e) {
    *e;
  } else {
    e.error();
  }
}

int map_after_check(tl::expected<int, int> e) {
  if (!e)
    return 0;
  return *e.map([](int v) { return v + 1; });
}
