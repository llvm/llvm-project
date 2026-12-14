// RUN: %check_clang_tidy -std=c++20-or-later %s safecxx-mark-safe %t

// Outside the safety feature, nothing is reported.
int legacy(int x) { return x; }

#feature on safety

int twice(int x) { return 2 * x; }
// CHECK-MESSAGES: :[[@LINE-1]]:5: warning: function 'twice' is not declared 'safe' [safecxx-mark-safe]
// CHECK-FIXES: int twice(int x) safe { return 2 * x; }

int nothrow(int x) noexcept { return x; }
// CHECK-MESSAGES: :[[@LINE-1]]:5: warning: function 'nothrow' is not declared 'safe'
// CHECK-FIXES: int nothrow(int x) noexcept safe { return x; }

auto trailing(int x) -> int { return x; }
// CHECK-MESSAGES: :[[@LINE-1]]:6: warning: function 'trailing' is not declared 'safe'
// CHECK-FIXES: auto trailing(int x) safe -> int { return x; }

int already(int x) safe { return x; }

// Every declaration changes.
int declared(int x);
// CHECK-FIXES: int declared(int x) safe;
int declared(int x) { return x; }
// CHECK-MESSAGES: :[[@LINE-1]]:5: warning: function 'declared' is not declared 'safe'
// CHECK-FIXES: int declared(int x) safe { return x; }

struct Fp {
  Fp(int e) : e(e) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: function 'Fp' is not declared 'safe'
  // CHECK-FIXES: Fp(int e) safe : e(e) {}
  int exponent() const { return e; }
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: function 'exponent' is not declared 'safe'
  // CHECK-FIXES: int exponent() const safe { return e; }
  int scaled(int k) const &;
  // CHECK-FIXES: int scaled(int k) const & safe;
  virtual int base() { return e; }
  Fp(const Fp&) = default;
  int e;
};

int Fp::scaled(int k) const & { return k * e; }
// CHECK-MESSAGES: :[[@LINE-1]]:9: warning: function 'scaled' is not declared 'safe'
// CHECK-FIXES: int Fp::scaled(int k) const & safe { return k * e; }

template <class T> T id(T t) { return t; }
// CHECK-MESSAGES: :[[@LINE-1]]:22: warning: function 'id' is not declared 'safe'
// CHECK-FIXES: template <class T> T id(T t) safe { return t; }
int use_id() { return id(1); }
// CHECK-MESSAGES: :[[@LINE-1]]:5: warning: function 'use_id' is not declared 'safe'

#define DECLARE(name) int name(int x)
DECLARE(from_macro);
int from_macro(int x) { return x; }

extern "C" int c_api(int x) { return x; }
int main() { auto l = [](int x) { return x; }; return l(0); }

// Explicit specializations of a member function template share the
// template's declaration, which changes once.
struct Conv {
  template <class T> T to(int x) const;
  // CHECK-FIXES: template <class T> T to(int x) const safe;
};
template <> int Conv::to<int>(int x) const { return x; }
// CHECK-MESSAGES: :[[@LINE-1]]:23: warning: function 'to<int>' is not declared 'safe'
// CHECK-FIXES: template <> int Conv::to<int>(int x) const safe { return x; }
template <> long Conv::to<long>(int x) const { return x; }
// CHECK-MESSAGES: :[[@LINE-1]]:24: warning: function 'to<long>' is not declared 'safe'
// CHECK-FIXES: template <> long Conv::to<long>(int x) const safe { return x; }
