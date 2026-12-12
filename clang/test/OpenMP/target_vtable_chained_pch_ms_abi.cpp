// RUN: rm -rf %t && split-file %s %t
// RUN: %clang_cc1 -fopenmp -Wno-openmp-mapping -Wno-unused-value -x c++-header \
// RUN:   -triple x86_64-pc-windows-msvc -emit-pch -o %t/h1.pch %t/h1.h
// RUN: %clang_cc1 -fopenmp -Wno-openmp-mapping -Wno-unused-value -x c++-header \
// RUN:   -triple x86_64-pc-windows-msvc -include-pch %t/h1.pch \
// RUN:   -emit-pch -o %t/h2.pch %t/h2.h
// RUN: %clang_cc1 -verify -fopenmp -Wno-openmp-mapping -Wno-unused-value \
// RUN:   -x c++ -triple x86_64-pc-windows-msvc -include-pch %t/h2.pch \
// RUN:   -emit-llvm %t/main.cpp -o - | FileCheck %s

// Mapped classes that are still incomplete at the end of each PCH in a chain
// have their vtables marked once they are completed in the main file.

//--- h1.h
class Late1;
extern Late1 *L1;
void test1() {
#pragma omp target map(L1)
  L1;
}

//--- h2.h
class Late2;
extern Late2 *L2;
void test2() {
#pragma omp target map(L1, L2)
  L1;
}

//--- main.cpp
// expected-no-diagnostics
class Late1 { public: virtual ~Late1(); };
class Late2 { public: virtual ~Late2(); };
// CHECK-DAG: @"??_7Late1@@6B@" = alias
// CHECK-DAG: @"??_7Late2@@6B@" = alias
// CHECK-DAG: define {{.*}}@"??_GLate1@@{{[^"]*}}"(
// CHECK-DAG: define {{.*}}@"??_GLate2@@{{[^"]*}}"(
