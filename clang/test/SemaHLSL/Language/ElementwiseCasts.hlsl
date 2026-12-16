// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -finclude-default-header -fnative-half-type %s -ast-dump | FileCheck %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -finclude-default-header -std=hlsl2021 -fsyntax-only -verify=quiet %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -finclude-default-header -std=hlsl202x -fsyntax-only -verify=deprecation %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -finclude-default-header -std=hlsl202y -fsyntax-only -verify=deprecation %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -finclude-default-header -std=hlsl202x -Wno-deprecated-hlsl-elementwise-cast -fsyntax-only -verify=quiet %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -finclude-default-header -std=hlsl202x -Wno-deprecated -fsyntax-only -verify=quiet %s

// quiet-no-diagnostics

using namespace hlsl;

// truncation
// CHECK-LABEL: call1
// CHECK: CStyleCastExpr {{.*}} 'int[1]' <HLSLElementwiseCast>
// CHECK-NEXT: ImplicitCastExpr {{.*}} 'int[2]' <HLSLArrayRValue> part_of_explicit_cast
// CHECK-NEXT: DeclRefExpr {{.*}} 'int[2]' lvalue Var {{.*}} 'A' 'int[2]'
export void call1() {
  int A[2] = {0,1};
  int B[1] = {4};
  B = (int[1])A; // deprecation-warning {{C-style elementwise casts are deprecated}}
}

// flat cast of equal size
// CHECK-LABEL: call2
// CHECK: CStyleCastExpr {{.*}} 'float[1]' <HLSLElementwiseCast>
// CHECK-NEXT: ImplicitCastExpr {{.*}} 'int[1]' <HLSLArrayRValue> part_of_explicit_cast
// CHECK-NEXT: DeclRefExpr {{.*}} 'int[1]' lvalue Var {{.*}} 'A' 'int[1]'
export void call2() {
  int A[1] = {0};
  float B[1] = {1.0};
  B = (float[1])A; // deprecation-warning {{C-style elementwise casts are deprecated}}
}

struct S {
  int A;
  float F;
};

// cast from a struct
// CHECK-LABEL: call3
// CHECK: CStyleCastExpr {{.*}} 'int[2]' <HLSLElementwiseCast>
// CHECK-NEXT: ImplicitCastExpr {{.*}} 'S' <LValueToRValue> part_of_explicit_cast
// CHECK-NEXT: DeclRefExpr {{.*}} 'S' lvalue Var {{.*}} 'SS' 'S'
export void call3() {
  S SS = {1,1.0};
  int A[2] = (int[2])SS; // deprecation-warning {{C-style elementwise casts are deprecated}}
}

// cast from a vector
// CHECK-LABEL: call4
// CHECK: CStyleCastExpr {{.*}} 'float[3]' <HLSLElementwiseCast>
// CHECK-NEXT: ImplicitCastExpr {{.*}} 'int3':'vector<int, 3>' <LValueToRValue> part_of_explicit_cast
// CHECK-NEXT: DeclRefExpr {{.*}} 'int3':'vector<int, 3>' lvalue Var {{.*}} 'A' 'int3'
export void call4() {
  int3 A = {1,2,3};
  float B[3] = (float[3])A; // deprecation-warning {{C-style elementwise casts are deprecated}}
}

void builtin_casts(S Value, int2 Vector, int Scalar) {
  int2 FromRecord = (int2)Value; // deprecation-warning {{C-style elementwise casts are deprecated in HLSL 202x and later; use 'hlsl::elementwise_cast' instead}}
  S FromVector = (S)Vector; // deprecation-warning {{C-style elementwise casts are deprecated}}
  int Truncated = (int)Value; // deprecation-warning {{C-style elementwise casts are deprecated}}

  int2 BuiltinVector = __builtin_elementwise_cast(int2, Value);
  S BuiltinRecord = __builtin_elementwise_cast(S, Vector);
  int BuiltinScalar = __builtin_elementwise_cast(int, Value);
  S BuiltinTemplate = hlsl::elementwise_cast<S>(Vector);
}
