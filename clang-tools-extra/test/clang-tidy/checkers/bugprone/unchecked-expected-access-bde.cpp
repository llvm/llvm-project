// RUN: %check_clang_tidy -std=c++11-or-later -check-suffixes=,VALUE %s \
// RUN:   bugprone-unchecked-expected-access %t -- -- \
// RUN:   -I %S/Inputs/unchecked-expected-access
// RUN: %check_clang_tidy -std=c++11-or-later %s \
// RUN:   bugprone-unchecked-expected-access %t -- \
// RUN:   -config="{CheckOptions:  \
// RUN:     {bugprone-unchecked-expected-access.IgnoreValueCalls: true}}" -- \
// RUN:   -I %S/Inputs/unchecked-expected-access

#include "bde/types/bsl_expected.h"

struct Foo {
  void foo() const {}
};

struct Derived : bsl::expected<Foo, int> {};

void unchecked_access(bsl::expected<Foo, int> e) {
  e.value();
  // CHECK-MESSAGES-VALUE: :[[@LINE-1]]:5: warning: unchecked access to 'bsl::expected' value
  *e;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: unchecked access to 'bsl::expected' value
  e->foo();
  // CHECK-MESSAGES: :[[@LINE-1]]:4: warning: unchecked access to 'bsl::expected' value
  e.error();
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unchecked access to 'bsl::expected' error
}

// The only call to an expected is to a member of its base class.
void unchecked_pointer_access(bsl::expected<Foo, int> *e) {
  e->error();
  // CHECK-MESSAGES: :[[@LINE-1]]:6: warning: unchecked access to 'bsl::expected' error
}

void unchecked_void_access(bsl::expected<void, int> e) {
  e.value();
  // CHECK-MESSAGES-VALUE: :[[@LINE-1]]:5: warning: unchecked access to 'bsl::expected' value
  e.error();
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unchecked access to 'bsl::expected' error
}

void checked_access(bsl::expected<Foo, int> e, bsl::expected<void, int> v) {
  if (e.has_value())
    e->foo();
  else
    e.error();

  if (v)
    v.value();
  else
    v.error();
}

int make_unexpected_error() {
  return bsl::make_unexpected_error<Foo>(1).error();
}

void derived_class(Derived d, Derived &(*get)()) {
  d.value();
  d->foo();
  get().error();
}
