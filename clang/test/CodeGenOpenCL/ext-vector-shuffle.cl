// RUN: %clang_cc1 %s -cl-opt-disable -emit-llvm -o - | FileCheck %s

// CHECK-LABEL: @test1(
// CHECK-NOT: {{extract|insert}}element
// CHECK: [[XY:%.*]] = shufflevector <4 x float> %{{.*}}, <4 x float> poison, <2 x i32> <i32 0, i32 1>
// CHECK-NEXT: load <4 x float>
// CHECK-NEXT: [[WZ:%.*]] = shufflevector <4 x float> %{{.*}}, <4 x float> poison, <2 x i32> <i32 3, i32 2>
// CHECK-NEXT: fadd <2 x float> [[XY]], [[WZ]]

// CHECK-LABEL: @test2(
// CHECK-NOT: {{extract|insert}}element
// CHECK: shufflevector <4 x float> %{{.*}}, <4 x float> poison, <2 x i32> <i32 3, i32 3>
// CHECK-NEXT: store <2 x float>
// CHECK-NEXT: load <2 x float>
// CHECK-NEXT: [[XYXY:%.*]] = shufflevector <2 x float> %{{.*}}, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>
// CHECK-NEXT: load <2 x float>
// CHECK-NEXT: [[YXYX:%.*]] = shufflevector <2 x float> %{{.*}}, <2 x float> poison, <4 x i32> <i32 1, i32 0, i32 1, i32 0>
// CHECK-NEXT: fadd <4 x float> [[XYXY]], [[YXYX]]

// CHECK-LABEL: @test3(
// CHECK-NOT: {{extract|insert}}element
// CHECK: [[ZW:%.*]] = shufflevector <4 x float> %{{.*}}, <4 x float> poison, <2 x i32> <i32 2, i32 3>
// CHECK-NEXT: [[VEXT:%.*]] = shufflevector <2 x float> [[ZW]], <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
// CHECK-NEXT: [[VECINIT:%.*]] = shufflevector <4 x float> [[VEXT]], <4 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
// CHECK-NEXT: load <4 x float>
// CHECK-NEXT: [[XY:%.*]] = shufflevector <4 x float> %{{.*}}, <4 x float> poison, <2 x i32> <i32 0, i32 1>
// CHECK-NEXT: [[VEXT1:%.*]] = shufflevector <2 x float> [[XY]], <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
// CHECK-NEXT: shufflevector <4 x float> [[VECINIT]], <4 x float> [[VEXT1]], <4 x i32> <i32 0, i32 1, i32 4, i32 5>

typedef __attribute__(( ext_vector_type(2) )) float float2;
typedef __attribute__(( ext_vector_type(4) )) float float4;

float2 test1(float4 V) {
  return V.xy + V.wz;
}

float4 test2(float4 V) {
  float2 W = V.ww;
  return W.xyxy + W.yxyx;
}

float4 test3(float4 V1, float4 V2) { return (float4)(V1.zw, V2.xy); }
