// RUN: %clang_cc1 -triple riscv64 -target-feature +zihintntl -std=c++17 -fsyntax-only -verify %s
// expected-no-diagnostics

int value();

void test(int *p) {
  static_assert(noexcept(__builtin_riscv_ntl_load(p, 2)));
  static_assert(noexcept(__builtin_riscv_ntl_store(p, 0, 2)));
  static_assert(!noexcept(__builtin_riscv_ntl_store(p, value(), 2)));
}
