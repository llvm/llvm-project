struct Grid {
  int operator[](int row) const;
  int operator[](const char *name) const;
};

int test_single(const Grid &g) {
  return g[0];
  // RUN: %clang_cc1 -fsyntax-only -code-completion-at=%s:%(line-1):12 %s -o - | FileCheck -check-prefix=CHECK-SINGLE %s
  // CHECK-SINGLE: OVERLOAD: [#int#]operator[](<#int row#>)
  // CHECK-SINGLE: OVERLOAD: [#int#]operator[](<#const char *name#>)
}

#if __cplusplus >= 202302L
struct Matrix {
  int operator[](int row, int col) const;
  int operator[](int row, const char *name) const;
};

int test_multi(const Matrix &m) {
  return m[0, 0];
  // RUN: %clang_cc1 -std=c++23 -fsyntax-only -code-completion-at=%s:%(line-1):15 %s -o - | FileCheck -check-prefix=CHECK-MULTI %s
  // CHECK-MULTI: OVERLOAD: [#int#]operator[](int row, <#int col#>)
  // CHECK-MULTI: OVERLOAD: [#int#]operator[](int row, <#const char *name#>)
}
#endif

struct Base {
  int operator[](int x) const;
};
struct Derived : Base {};

int test_inherited(const Derived &d) {
  return d[0];
  // RUN: %clang_cc1 -fsyntax-only -code-completion-at=%s:%(line-1):12 %s -o - | FileCheck -check-prefix=CHECK-INHERIT %s
  // CHECK-INHERIT: OVERLOAD: [#int#]operator[](<#int x#>)
}
