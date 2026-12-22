// RUN: %clang_cc1 -triple x86_64-linux-gnu -emit-llvm -o - %s | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-linux-gnu -emit-llvm -o - %s | FileCheck %s %}
// RUN: %clang_cc1 -triple x86_64-linux-gnu -emit-llvm -fdelayed-template-parsing -o - %s | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-linux-gnu -emit-llvm -fdelayed-template-parsing -o - %s | FileCheck %s %}

template <typename T>
T templ_01(T x, T y) {
#pragma STDC FENV_ACCESS ON
  return x + y;
}

float func_01(float x, float y) {
  return templ_01(x, y);
}

// CHECK-LABEL: define {{.*}} @_Z8templ_01IfET_S0_S0_
// CHECK-SAME:  (float noundef %{{.*}}, float noundef %{{.*}}) #[[ATTR01:[0-9]+]]{{.*}} {
// CHECK:       call float @llvm.experimental.constrained.fadd.f32


extern float global;

template <typename T>
T templ_default_arg(T x, T y = __builtin_sqrtf(global)) {
  return y;
}

// The call in the default argument is instantiated at the first use, and
// should not use the FP options in effect there.
float func_default_arg_strict(float x) {
#pragma STDC FENV_ACCESS ON
  return templ_default_arg(x);
}

// CHECK-LABEL: define {{.*}} float @_Z23func_default_arg_strictf(
// CHECK:       call float @llvm.experimental.constrained.sqrt.f32({{.*}}, metadata !"round.tonearest", metadata !"fpexcept.ignore")

float func_default_arg(float x) {
  return templ_default_arg(x);
}

// CHECK-LABEL: define {{.*}} float @_Z16func_default_argf(
// CHECK:       call float @llvm.sqrt.f32(


template <typename Ty>
Ty templ_02(Ty x, Ty y) {
  return x + y;
}

#pragma STDC FENV_ROUND FE_UPWARD

template <typename Ty>
Ty templ_03(Ty x, Ty y) {
  return x - y;
}

#pragma STDC FENV_ROUND FE_TONEAREST

float func_02(float x, float y) {
  return templ_02(x, y);
}

// CHECK-LABEL: define {{.*}} float @_Z8templ_02IfET_S0_S0_
// CHECK:       fadd float %{{[0-9]+}}, %{{[0-9]+}}

float func_03(float x, float y) {
  return templ_03(x, y);
}

// CHECK-LABEL: define {{.*}} float @_Z8templ_03IfET_S0_S0_
// CHECK:       call float @llvm.experimental.constrained.fsub.f32({{.*}}, metadata !"round.upward", metadata !"fpexcept.ignore")


#pragma STDC FENV_ROUND FE_TONEAREST

namespace PR63542 {
  template <class Compare> float stable_sort(float x, Compare) {
    float result = x + x;
    stable_sort(x, int());
    return result;
  }
  float linkage_wrap() { return stable_sort(0.0, 1); }
}

// CHECK-LABEL: define {{.*}} float @_ZN7PR6354211stable_sortIiEEffT_(
// CHECK:         fadd float

// These pragmas set non-default FP environment before delayed parsing occurs.
// It is used to check that the parsing uses FP options defined by command line
// options or by pragma before the template definition but not by these pragmas.
#pragma STDC FENV_ROUND FE_TOWARDZERO
#pragma STDC FENV_ACCESS ON

// CHECK: attributes #[[ATTR01]] = { {{.*}}strictfp
