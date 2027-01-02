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

template <typename T1, typename T2>
auto add(const T1 &lhs, const T2 &rhs)
    -> typename std::decay<decltype(lhs + rhs)>::type {
  return lhs + rhs;
}

template <typename T>
auto next(T v)
    -> std::enable_if_t<std::is_same<T, int>::value, decltype(v + 1)> {
  return v + 1;
}

template <typename T>
auto has_int_size(const T &)
    -> std::is_same<decltype(std::declval<T>().size()), int>;

struct Widget {
  int count = 0;
};

auto count_of(Widget &w) -> decltype(w.count) & { return w.count; }

auto count_ptr(const Widget &w) -> const decltype(w.count) * { return &w.count; }

auto decltype_auto(int &x) -> decltype(auto) { return (x); }
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: a trailing return type is disallowed for this function declaration

int call_decltype_functions() {
  Widget w;
  int x = 0;
  return add(1, 2) + next(3) + count_of(w) + *count_ptr(w) + decltype_auto(x);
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
