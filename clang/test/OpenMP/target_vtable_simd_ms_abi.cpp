// RUN: %clang_cc1 -verify -fopenmp-simd -Wno-openmp-mapping -triple x86_64-pc-windows-msvc -fsyntax-only %s
// RUN: %clang_cc1 -verify=omp -fopenmp -Wno-openmp-mapping -triple x86_64-pc-windows-msvc -fsyntax-only %s

// -fopenmp-simd doesn't offload, so the vtable of a mapped class isn't
// emitted and its deleted operator delete must not be used.
// expected-no-diagnostics

struct NoDelete {
  virtual ~NoDelete(); // omp-error {{attempt to use a deleted function}}
  void operator delete(void *) = delete; // omp-note {{explicitly marked deleted here}}
};
extern NoDelete nd;
void f() {
#pragma omp target map(nd)
  ;
}
