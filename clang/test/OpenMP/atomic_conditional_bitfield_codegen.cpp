// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -emit-llvm-only -verify %s

struct S { int x : 5, y : 9; };

void atomic_conditional_bitfield(bool c, S &s, int &n, int &v) {
#pragma omp atomic read
  // expected-error@+1 {{cannot compile this OpenMP atomic conditional bit-field yet}}
  v = (c ? s.x : n);
#pragma omp atomic write
  // expected-error@+1 {{cannot compile this OpenMP atomic conditional bit-field yet}}
  (c ? s.x : n) = 4;
#pragma omp atomic update
  // expected-error@+1 {{cannot compile this OpenMP atomic conditional bit-field yet}}
  (c ? s.x : n) += 1;
#pragma omp atomic capture
  // expected-error@+1 {{cannot compile this OpenMP atomic conditional bit-field yet}}
  v = ++(c ? s.x : s.y);
#pragma omp atomic compare
  // expected-error@+1 {{cannot compile this OpenMP atomic conditional bit-field yet}}
  if ((c ? s.x : s.y) == 0) (c ? s.x : s.y) = 1;
#pragma omp atomic compare weak
  // expected-error@+1 {{cannot compile this OpenMP atomic conditional bit-field yet}}
  if ((c ? s.x : s.y) == 0) (c ? s.x : s.y) = 1;
}
