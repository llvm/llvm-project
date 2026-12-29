// RUN: %clang_cc1 -finclude-default-header -x hlsl -triple dxil-pc-shadermodel6.3-library %s -emit-llvm -disable-llvm-passes -o - | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -finclude-default-header -x hlsl -triple dxil-pc-shadermodel6.3-library %s -fclangir -emit-cir -o - | FileCheck %s -check-prefix=CIR %}
// RUN: %if cir-enabled %{ %clang_cc1 -finclude-default-header -x hlsl -triple dxil-pc-shadermodel6.3-library %s -fclangir -emit-llvm -o - | FileCheck %s %}

// ==================================================================
// Float Matrix vs Float Matrix
// ==================================================================

// CIR-LABEL: cir.func {{.*}}test_float_lt
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(olt, %[[A:.*]], %[[B:.*]]) : !cir.matrix<2 x 2 x !cir.float>, !cir.matrix<2 x 2 x !cir.bool> signaling

// CHECK-LABEL: define {{.*}}test_float_lt
// CHECK: fcmp {{.*}}olt <4 x float>
bool2x2 test_float_lt(float2x2 A, float2x2 B) {
  return A < B;
}

// CIR-LABEL: cir.func {{.*}}test_float_gt
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(ogt, %[[A:.*]], %[[B:.*]]) : !cir.matrix<3 x 3 x !cir.float>, !cir.matrix<3 x 3 x !cir.bool> signaling

// CHECK-LABEL: define {{.*}}test_float_gt
// CHECK: fcmp {{.*}}ogt <9 x float>
bool3x3 test_float_gt(float3x3 A, float3x3 B) {
  return A > B;
}

// CIR-LABEL: cir.func {{.*}}test_float_le
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(ole, %[[A:.*]], %[[B:.*]]) : !cir.matrix<4 x 4 x !cir.float>, !cir.matrix<4 x 4 x !cir.bool> signaling

// CHECK-LABEL: define {{.*}}test_float_le
// CHECK: fcmp {{.*}}ole <16 x float>
bool4x4 test_float_le(float4x4 A, float4x4 B) {
  return A <= B;
}

// CIR-LABEL: cir.func {{.*}}test_float_ge
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(oge, %[[A:.*]], %[[B:.*]]) : !cir.matrix<2 x 3 x !cir.float>, !cir.matrix<2 x 3 x !cir.bool> signaling

// CHECK-LABEL: define {{.*}}test_float_ge
// CHECK: fcmp {{.*}}oge <6 x float>
bool2x3 test_float_ge(float2x3 A, float2x3 B) {
  return A >= B;
}

// CIR-LABEL: cir.func {{.*}}test_float_eq
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(oeq, %[[A:.*]], %[[B:.*]]) : !cir.matrix<2 x 2 x !cir.float>, !cir.matrix<2 x 2 x !cir.bool>

// CHECK-LABEL: define {{.*}}test_float_eq
// CHECK: fcmp {{.*}}oeq <4 x float>
bool2x2 test_float_eq(float2x2 A, float2x2 B) {
  return A == B;
}

// CIR-LABEL: cir.func {{.*}}test_float_neq
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(une, %[[A:.*]], %[[B:.*]]) : !cir.matrix<2 x 2 x !cir.float>, !cir.matrix<2 x 2 x !cir.bool>

// CHECK-LABEL: define {{.*}}test_float_neq
// CHECK: fcmp {{.*}}une <4 x float>
bool2x2 test_float_neq(float2x2 A, float2x2 B) {
  return A != B;
}

// ==================================================================
// Integer Matrix vs Integer Matrix
// ==================================================================

// CIR-LABEL: cir.func {{.*}}test_int_lt
// CIR: %[[RESULT:.*]] = cir.vec.cmp(lt, %[[A:.*]], %[[B:.*]]) : !cir.matrix<2 x 2 x !s32i>, !cir.matrix<2 x 2 x !cir.bool>

// CHECK-LABEL: define {{.*}}test_int_lt
// CHECK: icmp slt <4 x i32>
bool2x2 test_int_lt(int2x2 A, int2x2 B) {
  return A < B;
}

// CIR-LABEL: cir.func {{.*}}test_int_ge
// CIR: %[[RESULT:.*]] = cir.vec.cmp(ge, %[[A:.*]], %[[B:.*]]) : !cir.matrix<2 x 2 x !s32i>, !cir.matrix<2 x 2 x !cir.bool>

// CHECK-LABEL: define {{.*}}test_int_ge
// CHECK: icmp sge <4 x i32>
bool2x2 test_int_ge(int2x2 A, int2x2 B) {
  return A >= B;
}

// CIR-LABEL: cir.func {{.*}}test_int_eq
// CIR: %[[RESULT:.*]] = cir.vec.cmp(eq, %[[A:.*]], %[[B:.*]]) : !cir.matrix<2 x 2 x !s32i>, !cir.matrix<2 x 2 x !cir.bool>

// CHECK-LABEL: define {{.*}}test_int_eq
// CHECK: icmp eq <4 x i32>
bool2x2 test_int_eq(int2x2 A, int2x2 B) {
  return A == B;
}

// ==================================================================
// Matrix vs Scalar (Broadcast)
// ==================================================================

// CIR-LABEL: cir.func {{.*}}test_scalar_lt
// CIR: %[[B_MAT:.*]] = cir.vec.splat %[[B:.*]] : !cir.float, !cir.matrix<2 x 2 x !cir.float>
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(olt, %[[A:.*]], %[[B_MAT]]) : !cir.matrix<2 x 2 x !cir.float>, !cir.matrix<2 x 2 x !cir.bool> signaling

// CHECK-LABEL: define {{.*}}test_scalar_lt
// CHECK: [[SPLAT:%.*]] = insertelement <4 x float> poison, float {{%.*}}, i64 0
// CHECK: [[B_MAT:%.*]] = shufflevector <4 x float> [[SPLAT]], <4 x float> poison, <4 x i32> zeroinitializer
// CHECK: fcmp {{.*}}olt <4 x float> {{%.*}}, [[B_MAT]]
bool2x2 test_scalar_lt(float2x2 A, float B) {
  return A < B;
}

// CIR-LABEL: cir.func {{.*}}test_scalar_neq
// CIR: %[[B_MAT:.*]] = cir.vec.splat %[[B:.*]] : !cir.float, !cir.matrix<2 x 2 x !cir.float>
// CIR: %[[RESULT:.*]] = cir.vec.fcmp(une, %[[A:.*]], %[[B_MAT]]) : !cir.matrix<2 x 2 x !cir.float>, !cir.matrix<2 x 2 x !cir.bool>

// CHECK-LABEL: define {{.*}}test_scalar_neq
// CHECK: [[SPLAT:%.*]] = insertelement <4 x float> poison, float {{%.*}}, i64 0
// CHECK: [[B_MAT:%.*]] = shufflevector <4 x float> [[SPLAT]], <4 x float> poison, <4 x i32> zeroinitializer
// CHECK: fcmp {{.*}}une <4 x float> {{%.*}}, [[B_MAT]]
bool2x2 test_scalar_neq(float2x2 A, float B) {
  return A != B;
}
