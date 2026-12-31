// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -verify %s -o -

// An unsupported scalar expression must not crash the code that uses its value.

struct S {
  int a[4];
};

void g(unsigned long);

void f(int i) {
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: ScalarExprEmitter::VisitOffsetOfExpr Can't eval expr as int}}
  g(__builtin_offsetof(struct S, a[i]));
}
