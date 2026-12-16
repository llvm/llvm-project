// RUN: %clang_cc1 -std=c++23 -ast-print %s | FileCheck %s

struct Functor {
  void operator()(int = 0, int = 0);
  int operator[](int, int, int = 0);
};

void test(Functor f) {
  auto lambda = [](int, int = 0) {};
  lambda(1);
  f();
  f[2, 3];
  // CHECK: lambda(1);
  // CHECK-NEXT: f();
  // CHECK-NEXT: f[2, 3];
}
