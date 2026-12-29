// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library \
// RUN:   -finclude-default-header -fnative-half-type -emit-llvm \
// RUN:   -disable-llvm-passes -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple spirv-unknown-vulkan-library \
// RUN:   -finclude-default-header -fnative-half-type -emit-llvm \
// RUN:   -disable-llvm-passes -o - %s | FileCheck %s

// CHECK-LABEL: define {{.*}}float @{{.*}}scalar
// CHECK: call {{.*}}float @llvm.hlsl.evaluate.attribute.centroid.f32(float
float scalar(float value) {
  return EvaluateAttributeCentroid(value);
}

// CHECK-LABEL: define {{.*}}half @{{.*}}scalar_half
// CHECK: call {{.*}}half @llvm.hlsl.evaluate.attribute.centroid.f16(half
half scalar_half(half value) {
  return EvaluateAttributeCentroid(value);
}

// CHECK-LABEL: define {{.*}}<4 x float> @{{.*}}vector4
// CHECK: call {{.*}}<4 x float> @llvm.hlsl.evaluate.attribute.centroid.v4f32(<4 x float>
float4 vector4(float4 value) {
  return EvaluateAttributeCentroid(value);
}

// CHECK-LABEL: define {{.*}}<3 x half> @{{.*}}vector_half
// CHECK: call {{.*}}<3 x half> @llvm.hlsl.evaluate.attribute.centroid.v3f16(<3 x half>
half3 vector_half(half3 value) {
  return EvaluateAttributeCentroid(value);
}

// CHECK-LABEL: define {{.*}}<5 x float> @{{.*}}long_vector
// CHECK: call {{.*}}<5 x float> @llvm.hlsl.evaluate.attribute.centroid.v5f32(<5 x float>
vector<float, 5> long_vector(vector<float, 5> value) {
  return EvaluateAttributeCentroid(value);
}

// CHECK-LABEL: define {{.*}}<6 x float> @{{.*}}matrix
// CHECK: call {{.*}}<6 x float> @llvm.hlsl.evaluate.attribute.centroid.v6f32(<6 x float>
float2x3 matrix(float2x3 value) {
  return EvaluateAttributeCentroid(value);
}
