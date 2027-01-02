// RUN: %check_clang_tidy -std=c++17-or-later %s fuchsia-trailing-return %t

#include <utility>

int add_one(const int arg) { return arg; }

auto get_add_one() -> int (*)(const int) {
  // CHECK-MESSAGES: [[@LINE-1]]:1: warning: a trailing return type is disallowed for this function declaration
  // CHECK-NEXT: auto get_add_one() -> int (*)(const int) {
  return add_one;
}

auto lambda = [](double x, double y) {return x + y;};

auto lambda2 = [](double x, double y) -> double {return x + y;};

int main() {
  get_add_one()(5);
  return 0;
}

template <typename T1, typename T2>
auto fn(const T1 &lhs, const T2 &rhs) -> decltype(lhs + rhs) {
  return lhs + rhs;
}

// Now check that implicit and explicit C++17 deduction guides don't trigger this warning (PR#47614).

template <typename T>
struct ImplicitDeductionGuides {
  ImplicitDeductionGuides(const T &);
};

template <typename T>
struct UserDefinedDeductionGuides {
  UserDefinedDeductionGuides(T);
  template <typename T1, typename T2>
  UserDefinedDeductionGuides(T1, T2);
};

template <typename T1, typename T2>
UserDefinedDeductionGuides(T1, T2) -> UserDefinedDeductionGuides<std::pair<T1, T2>>;

void foo() {
  ImplicitDeductionGuides X(42);
  UserDefinedDeductionGuides s(1, "abc");
}

template <typename T>
struct Box {
  auto get() const -> T;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: a trailing return type is disallowed for this function declaration
  template <typename U>
  auto combine(const U &Other) const -> int;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: a trailing return type is disallowed for this function declaration
};

template <typename T>
T Box<T>::get() const { return T(); }

template <typename T>
template <typename U>
int Box<T>::combine(const U &Other) const { return sizeof(Other); }

template struct Box<long>;

int useBox() { return Box<int>{}.get() + Box<char>{}.combine(1); }
