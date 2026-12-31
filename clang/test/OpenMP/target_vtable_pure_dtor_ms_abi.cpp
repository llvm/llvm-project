// RUN: %clang_cc1 -verify -fopenmp -Wno-openmp-mapping -triple x86_64-pc-windows-msvc -fsyntax-only %s
// RUN: %clang_cc1 -verify -fopenmp -Wno-openmp-mapping -triple x86_64-pc-windows-msvc -fcxx-exceptions -fexceptions -fsyntax-only %s
// expected-no-diagnostics

// A pure virtual destructor is never called through the vtable, so its
// deleted operator delete must not be used when the class is mapped.

struct Abs {
  virtual ~Abs() = 0;
  void operator delete(void *) = delete;
};
extern Abs *p;
extern Abs &r;
void f() {
#pragma omp target map(p)
  ;
#pragma omp target map(r)
  ;
}
