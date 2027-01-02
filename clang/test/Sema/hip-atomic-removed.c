// RUN: %clang_cc1 -std=c89 -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c23 -fsyntax-only -verify %s

// Diagnose the removed builtin even when implicit function declarations are
// allowed. The old builtins were registered outside HIP mode as well.
int test(int *p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, 5); // expected-error {{builtin '__hip_atomic_load' is unsupported; use '__scoped_atomic_load_n' instead}}
}
