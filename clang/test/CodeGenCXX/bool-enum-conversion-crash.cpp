// RUN: %clang_cc1 -triple x86_64-unknown-unknown -emit-llvm -verify -o %t %s
// expected-no-diagnostics

enum class a : bool;
struct b {
  a f : 1;
};
void foo(b *x, const a *y) {
  x->f = *y;
}
