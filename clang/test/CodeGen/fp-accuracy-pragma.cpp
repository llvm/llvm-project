// RUN: %clang_cc1 -triple x86_64 -std=c++20 -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64 -std=c++20 -fdelayed-template-parsing -emit-llvm -o - %s | FileCheck %s

// Check that '#pragma clang fp accuracy' is lexically scoped in C++: it
// applies to templates, lambdas, default arguments and member initializers
// written inside its scope, and not to code written outside it.

template <typename T> T div_in_template(T x, T y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// A template defined outside the pragma scope.
template <typename T> T div_outside(T x, T y) { return x / y; }

// A class similar to std::complex whose operator/ is defined outside the
// pragma scope.
struct Complex {
  float re, im;
};
inline Complex operator/(Complex a, float b) { return {a.re / b, a.im / b}; }

// CHECK-LABEL: define {{.*}}instantiate_templates
float instantiate_templates(float x, float y) {
#pragma clang fp accuracy(1)
  return div_in_template(x, y) + div_outside(x, y) +
         (Complex{x, y} / y).re;
}

// The instantiation uses the pragma in effect at the template definition.
// CHECK-LABEL: define {{.*}}div_in_template{{.*}}(float
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5:[0-9]+]]

// CHECK-LABEL: define {{.*}}div_outside{{.*}}(float
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}

// CHECK-LABEL: define {{.*}}Complex{{.*}}(
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}

typedef float float4 __attribute__((ext_vector_type(4)));

// Instantiated with a vector type.
float4 instantiate_vector(float4 x, float4 y) {
  return div_in_template(x, y) + div_outside(x, y);
}
// CHECK-LABEL: define {{.*}}instantiate_vector
// CHECK-LABEL: define {{.*}}div_in_template{{.*}}(<4 x float>
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK-LABEL: define {{.*}}div_outside{{.*}}(<4 x float>
// CHECK: fdiv <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}

// Instantiated after the pragma scope ends.
double instantiate_double(double x, double y) {
  return div_in_template(x, y);
}
// CHECK-LABEL: define {{.*}}div_in_template{{.*}}(double
// CHECK: fdiv double %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]

// CHECK-LABEL: define {{.*}}lambdas
float lambdas(float x, float y) {
#pragma clang fp accuracy(2.5)
  auto inside = [](float a, float b) { return a / b; };
  auto reset = [](float a, float b) {
#pragma clang fp accuracy(default)
    return a / b;
  };
  return inside(x, y) + reset(x, y);
}
// CHECK-LABEL: define {{.*}}lambdas{{.*}}clEff
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK-LABEL: define {{.*}}lambdas{{.*}}clEff
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}

template <int N> float dependent_scale(float x) {
#pragma clang fp accuracy(3)
  return x / N;
}

// CHECK-LABEL: define {{.*}}use_dependent
float use_dependent(float x) { return dependent_scale<3>(x); }
// CHECK-LABEL: define {{.*}}dependent_scale
// CHECK: fdiv float %{{.*}}, 3.000000e+00, !fpmath ![[ACC3:[0-9]+]]

constexpr float folded = 1.0f / 3.0f;
// CHECK-LABEL: define {{.*}}use_constexpr
// CHECK-NEXT: entry:
// CHECK-NEXT: %local = alloca float, align 4
// CHECK-NEXT: store float f0x3E124925, ptr %local, align 4
// CHECK-NEXT: ret float f0x3EF3CF3E{{$}}
float use_constexpr() {
#pragma clang fp accuracy(2.5)
  constexpr float local = 1.0f / 7.0f;
  return folded + local;
}

// Functions named sqrt are only affected in OpenCL.
int sqrt(int);
float sqrt(float);
struct NotFloat {
  int a[8];
};
NotFloat sqrt(NotFloat);

// CHECK-LABEL: define {{.*}}sqrt_function
// CHECK: call void @_Z4sqrt8NotFloat(ptr {{.*}}){{$}}
// CHECK: call noundef float @_Z4sqrtf(float noundef %{{.*}}){{$}}
// CHECK: call noundef i32 @_Z4sqrti(i32 noundef %{{.*}}){{$}}
int sqrt_function(int x, float y, NotFloat s) {
#pragma clang fp accuracy(2.5)
  sqrt(s);
  return sqrt(y) + sqrt(x);
}

#pragma clang fp accuracy(2.5)
float global_x = 3.0f;
float global_y = 7.0f;
// A dynamic initializer under a file scope pragma.
float global_div = global_x / global_y;

float default_arg(float x, float y = global_x / global_y) { return x + y; }

struct WithNSDMI {
  float v = global_x / global_y;
};
#pragma clang fp accuracy(default)

// CHECK-LABEL: define {{.*}}__cxx_global_var_init
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]

// CHECK-LABEL: define {{.*}}use_default_arg_and_nsdmi
float use_default_arg_and_nsdmi(float x) {
  WithNSDMI w;
  return default_arg(x) + w.v;
}
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK-LABEL: define {{.*}}WithNSDMI
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]

// CHECK-DAG: ![[ACC2_5]] = !{float 2.500000e+00}
// CHECK-DAG: ![[ACC3]] = !{float 3.000000e+00}
