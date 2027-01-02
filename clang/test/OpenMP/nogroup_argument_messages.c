// RUN: %clang_cc1 -fopenmp -fopenmp-version=60 -fsyntax-only -verify %s
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=60 -fsyntax-only -verify %s

void scalar_arguments(int x, double d, void *p, _Complex double z) {
#pragma omp taskloop nogroup(x)
  for (int i = 0; i < 4; ++i) {}
#pragma omp taskloop nogroup(d)
  for (int i = 0; i < 4; ++i) {}
#pragma omp taskloop nogroup(p)
  for (int i = 0; i < 4; ++i) {}
#pragma omp taskloop nogroup(z)
  for (int i = 0; i < 4; ++i) {}
}

struct Record { int value; };
void nonscalar_argument(struct Record r) {
#pragma omp taskloop nogroup(r) // expected-error {{statement requires expression of scalar type}}
  for (int i = 0; i < 4; ++i) {}
}
