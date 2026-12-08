// Test without PCH.
// RUN: %clang_cc1 -triple x86_64 -std=c++17 -include %s -emit-llvm -o - %s | FileCheck %s

// Test with PCH.
// RUN: %clang_cc1 -triple x86_64 -std=c++17 -emit-pch -o %t %s
// RUN: %clang_cc1 -triple x86_64 -std=c++17 -include-pch %t -emit-llvm -o - %s | FileCheck %s

#ifndef HEADER
#define HEADER

inline float rcp(float x) {
#pragma clang fp accuracy(2.5)
  return 1.0f / x;
}

template <typename T> T div_template(T x, T y) {
#pragma clang fp accuracy(0.5)
  return x / y;
}

// The file scope state at the end of the header applies to the main file.
#pragma clang fp accuracy(16)

#else

// CHECK-LABEL: define {{.*}}use_header
float use_header(float x, float y) {
  return rcp(x) + div_template(x, y) + (float)div_template(1.0, (double)y);
}

float file_scope(float x, float y) { return x / y; }

// CHECK-LABEL: define {{.*}}rcp
// CHECK: fdiv float 1.000000e+00, %{{.*}}, !fpmath ![[ACC2_5:[0-9]+]]
// CHECK-LABEL: define {{.*}}div_template{{.*}}(float
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC0_5:[0-9]+]]
// CHECK-LABEL: define {{.*}}div_template{{.*}}(double
// CHECK: fdiv double %{{.*}}, %{{.*}}, !fpmath ![[ACC0_5]]
// CHECK-LABEL: define {{.*}}file_scope
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC16:[0-9]+]]

// CHECK-DAG: ![[ACC16]] = !{float 1.600000e+01}
// CHECK-DAG: ![[ACC2_5]] = !{float 2.500000e+00}
// CHECK-DAG: ![[ACC0_5]] = !{float 5.000000e-01}

#endif
