// RUN: %clang_cc1 -triple x86_64-linux-gnu -ffp-eval-method=extended -emit-llvm -o - %s | FileCheck %s

int variadic(int, ...);
extern double global;

// The evaluation method should apply to a variadic call in a template
// instantiation.
template <typename T>
void template_variadic_call(T t, double d) {
  variadic(0, d);
}

void use_template_variadic_call(double d) {
  template_variadic_call<int>(0, d);
}

// CHECK-LABEL: define {{.*}} @_Z22template_variadic_callIiEvT_d(
// CHECK:       %[[EXT:.+]] = fpext double %{{.+}} to x86_fp80
// CHECK:       call {{.*}}i32 (i32, ...) @_Z8variadiciz(i32 noundef 0, x86_fp80 noundef %[[EXT]])

// The evaluation method should apply to a variadic call in a default argument.
template <typename T>
int template_default_arg(T t, int i = variadic(0, global)) {
  return i;
}

int use_template_default_arg() {
  return template_default_arg(0);
}

// CHECK-LABEL: define {{.*}} @_Z24use_template_default_argv(
// CHECK:       %[[EXT:.+]] = fpext double %{{.+}} to x86_fp80
// CHECK:       call {{.*}}i32 (i32, ...) @_Z8variadiciz(i32 noundef 0, x86_fp80 noundef %[[EXT]])

// The evaluation method should apply to a binary operator in a template
// instantiation.
template <typename T>
T template_add(T a, T b) {
  return a + b;
}

float use_template_add(float a, float b) {
  return template_add(a, b);
}

// CHECK-LABEL: define {{.*}} @_Z12template_addIfET_S0_S0_(
// CHECK:       %[[A:.+]] = fpext float %{{.+}} to x86_fp80
// CHECK:       %[[B:.+]] = fpext float %{{.+}} to x86_fp80
// CHECK:       fadd x86_fp80 %[[A]], %[[B]]

// The evaluation method should apply to a compound assignment in a template
// instantiation.
template <typename T>
T template_add_assign(T a, T b) {
  a += b;
  return a;
}

float use_template_add_assign(float a, float b) {
  return template_add_assign(a, b);
}

// CHECK-LABEL: define {{.*}} @_Z19template_add_assignIfET_S0_S0_(
// CHECK:       fadd x86_fp80
