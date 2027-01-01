// RUN: %check_clang_tidy -std=c++14-or-later %s modernize-use-trailing-return-type %t -- -- -fno-delayed-template-parsing
#include <string>
#include <vector>

void test_lambda_positive() {
  auto l1 = [](auto x) { return x; };
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use a trailing return type for this lambda [modernize-use-trailing-return-type]
  // CHECK-FIXES: auto l1 = [](auto x) -> auto { return x; };
}

template <template <typename> class C>
void test_lambda_positive_template() {
  auto l1 = []() { return C<int>{}; };
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use a trailing return type for this lambda [modernize-use-trailing-return-type]
  // CHECK-FIXES: auto l1 = []() -> auto { return C<int>{}; };
  auto l2 = []() { return 0; };
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use a trailing return type for this lambda [modernize-use-trailing-return-type]
  // CHECK-FIXES: auto l2 = []() -> auto { return 0; };
}

template <class T> struct Box { T Value; };

// Closure and unnamed types cannot be spelled, so only 'auto' is valid.
void test_lambda_unspellable_return_type() {
  auto l1 = [](int x) { return [x]() { return x; }; };
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use a trailing return type for this lambda [modernize-use-trailing-return-type]
  // CHECK-MESSAGES: :[[@LINE-2]]:32: warning: use a trailing return type for this lambda [modernize-use-trailing-return-type]
  // CHECK-FIXES: auto l1 = [](int x) -> auto { return [x]() -> int { return x; }; };
  auto l2 = []() { struct {} s; return s; };
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use a trailing return type for this lambda [modernize-use-trailing-return-type]
  // CHECK-FIXES: auto l2 = []() -> auto { struct {} s; return s; };
  auto l3 = []() { struct S {}; return Box<S>{}; };
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use a trailing return type for this lambda [modernize-use-trailing-return-type]
  // CHECK-FIXES: auto l3 = []() -> auto { struct S {}; return Box<S>{}; };
}
