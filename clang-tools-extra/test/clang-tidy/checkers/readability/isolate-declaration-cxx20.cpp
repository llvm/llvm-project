// RUN: %check_clang_tidy -std=c++20-or-later %s readability-isolate-declaration %t

void f() {
  decltype([] {}) a, b;
  // CHECK-MESSAGES: [[@LINE-1]]:3: warning: multiple declarations in a single statement reduces readability
  // CHECK-FIXES: decltype([] {}) a, b;
  a = b;

  int x = [] { return 1; }(), y = 2;
  // CHECK-MESSAGES: [[@LINE-1]]:3: warning: multiple declarations in a single statement reduces readability
  // CHECK-FIXES: int x = [] { return 1; }();
  // CHECK-FIXES-NEXT: int y = 2;
}
