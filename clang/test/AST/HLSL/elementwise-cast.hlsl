// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -std=hlsl202x -ast-dump %s | FileCheck %s
// RUN: %clang_cc1 -triple spirv-unknown-vulkan-library -std=hlsl202x -ast-dump %s | FileCheck %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -std=hlsl202x -ast-print %s | FileCheck %s --check-prefix=PRINT
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -std=hlsl202x -emit-pch -o %t %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -std=hlsl202x -include-pch %t -ast-dump-all %s | FileCheck %s --check-prefixes=CHECK,PCH

#ifndef ELEMENTWISE_CAST_HLSL
#define ELEMENTWISE_CAST_HLSL

typedef int int2 __attribute__((ext_vector_type(2)));
typedef float float2x2 __attribute__((matrix_type(2, 2)));

struct S {
  int A;
  float B;
};

// CHECK-LABEL: FunctionDecl {{.*}} record_to_vector 'int2 (S)'
// CHECK: BuiltinElementwiseCastExpr {{.*}} 'int2':'vector<int, 2>' <HLSLElementwiseCast>
// CHECK-NEXT: ImplicitCastExpr {{.*}} 'S' <LValueToRValue> part_of_explicit_cast
// CHECK-NEXT: DeclRefExpr {{.*}} 'S' lvalue ParmVar {{.*}} 'value' 'S'
// PRINT: return __builtin_elementwise_cast(int2, value);
int2 record_to_vector(S value) {
  return __builtin_elementwise_cast(int2, value);
}

// CHECK-LABEL: FunctionDecl {{.*}} array_to_record 'S (int[2])'
// CHECK: BuiltinElementwiseCastExpr {{.*}} 'S' <HLSLElementwiseCast>
// CHECK-NEXT: ImplicitCastExpr {{.*}} 'int[2]' <HLSLArrayRValue> part_of_explicit_cast
// CHECK-NEXT: DeclRefExpr {{.*}} 'int[2]' lvalue ParmVar {{.*}} 'value' 'int[2]'
// PRINT: return __builtin_elementwise_cast(S, value);
S array_to_record(int value[2]) {
  return __builtin_elementwise_cast(S, value);
}

// CHECK-LABEL: FunctionDecl {{.*}} matrix_to_array 'void (float2x2)'
// CHECK: VarDecl {{.*}} arr 'float[4]' cinit
// CHECK-NEXT: BuiltinElementwiseCastExpr {{.*}} 'float[4]' <HLSLElementwiseCast>
// CHECK-NEXT: ImplicitCastExpr {{.*}} 'float2x2':'matrix<float, 2, 2>' <LValueToRValue> part_of_explicit_cast
// PRINT: float arr[4] = __builtin_elementwise_cast(float[4], value);
void matrix_to_array(float2x2 value) {
  float arr[4] = __builtin_elementwise_cast(float[4], value);
}

// CHECK-LABEL: FunctionTemplateDecl {{.*}} convert
// CHECK: BuiltinElementwiseCastExpr {{.*}} 'To' <Dependent>
// CHECK-NEXT: DeclRefExpr {{.*}} 'From' lvalue ParmVar {{.*}} 'value' 'From'
// PCH: FunctionDecl {{.*}} convert 'S (int[2])' implicit_instantiation
// PCH: BuiltinElementwiseCastExpr {{.*}} 'S' <HLSLElementwiseCast>
// CHECK: FunctionDecl {{.*}} convert 'vector<int, 2> (S)' implicit_instantiation
// CHECK: BuiltinElementwiseCastExpr {{.*}} 'vector<int, 2>' <HLSLElementwiseCast>
// PRINT: return __builtin_elementwise_cast(To, value);
template <typename To, typename From> To convert(From value) {
  return __builtin_elementwise_cast(To, value);
}

int2 instantiate(S value) {
  return convert<int2>(value);
}

#else

// PCH-LABEL: FunctionDecl {{.*}} instantiate_from_pch 'S (int[2])'
// PCH: DeclRefExpr {{.*}} 'S (int[2])' {{.*}} 'convert'
S instantiate_from_pch(int value[2]) {
  return convert<S>(value);
}

#endif
