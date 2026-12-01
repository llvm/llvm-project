// RUN: %clang_cc1 -fopenmp -Wno-openmp-mapping -Wno-unused-value -x c++ \
// RUN:   -triple x86_64-pc-windows-msvc -emit-pch -o %t %s
// RUN: %clang_cc1 -verify -fopenmp -Wno-openmp-mapping -Wno-unused-value \
// RUN:   -x c++ -triple x86_64-pc-windows-msvc -include-pch %t \
// RUN:   -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// A mapped class that is still incomplete at the end of a PCH has its vtable
// marked once it is completed in the main file. This used to crash.

#ifndef HEADER
#define HEADER
class Late;
extern Late *L;
void test() {
#pragma omp target map(L)
  L;
}
#else
class Late { public: virtual ~Late(); };
// CHECK-DAG: @"??_7Late@@6B@" = alias
// CHECK-DAG: define {{.*}}@"??_GLate@@{{[^"]*}}"(
#endif
