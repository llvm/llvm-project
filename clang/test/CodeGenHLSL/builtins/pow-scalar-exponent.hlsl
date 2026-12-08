// RUN: %clang_cc1 -std=hlsl202x -finclude-default-header -triple dxil-pc-shadermodel6.3-library \
// RUN:   -fnative-half-type -Werror -Wno-deprecated-declarations -emit-llvm -o - %s | FileCheck %s -DHALF=half
// RUN: %clang_cc1 -std=hlsl202x -finclude-default-header -triple dxil-pc-shadermodel6.3-library \
// RUN:   -Werror -Wno-deprecated-declarations -emit-llvm -o - %s | FileCheck %s -DHALF=float
// RUN: %clang_cc1 -std=hlsl202x -finclude-default-header -triple spirv-unknown-vulkan-library \
// RUN:   -fnative-half-type -Werror -Wno-deprecated-declarations -emit-llvm -o - %s | FileCheck %s -DHALF=half
// RUN: %clang_cc1 -std=hlsl202x -finclude-default-header -triple spirv-unknown-vulkan-library \
// RUN:   -Werror -Wno-deprecated-declarations -emit-llvm -o - %s | FileCheck %s -DHALF=float

using namespace hlsl;

// CHECK-LABEL: define {{.*}}test_pow_scalar_int
// CHECK: [[CONV:%.*]] = sitofp {{.*}} i32 %{{.*}} to float
// CHECK: [[INSERT:%.*]] = insertelement <2 x float> poison, float [[CONV]], i64 0
// CHECK: [[SPLAT:%.*]] = shufflevector <2 x float> [[INSERT]], <2 x float> poison, <2 x i32> zeroinitializer
// CHECK: [[POW:%.*]] = call {{.*}}<2 x float> @llvm.pow.v2f32(<2 x float> %{{.*}}, <2 x float> [[SPLAT]])
// CHECK: ret <2 x float> [[POW]]
float2 test_pow_scalar_int(float2 base, int exponent) {
  return pow(base, exponent);
}

// CHECK-LABEL: define {{.*}}test_pow_scalar_float
// CHECK: [[INSERT:%.*]] = insertelement <3 x float> poison, float %{{.*}}, i64 0
// CHECK: [[SPLAT:%.*]] = shufflevector <3 x float> [[INSERT]], <3 x float> poison, <3 x i32> zeroinitializer
// CHECK: [[POW:%.*]] = call {{.*}}<3 x float> @llvm.pow.v3f32(<3 x float> %{{.*}}, <3 x float> [[SPLAT]])
// CHECK: ret <3 x float> [[POW]]
float3 test_pow_scalar_float(float3 base, float exponent) {
  return pow(base, exponent);
}

// CHECK-LABEL: define {{.*}}test_pow_scalar_half
// CHECK: [[INSERT:%.*]] = insertelement <4 x [[HALF]]> poison, [[HALF]] %{{.*}}, i64 0
// CHECK: [[SPLAT:%.*]] = shufflevector <4 x [[HALF]]> [[INSERT]], <4 x [[HALF]]> poison, <4 x i32> zeroinitializer
// CHECK: [[POW:%.*]] = call {{.*}}<4 x [[HALF]]> @llvm.pow.v4{{f16|f32}}(<4 x [[HALF]]> %{{.*}}, <4 x [[HALF]]> [[SPLAT]])
// CHECK: ret <4 x [[HALF]]> [[POW]]
half4 test_pow_scalar_half(half4 base, half exponent) {
  return pow(base, exponent);
}

// CHECK-LABEL: define {{.*}}test_pow_scalar_long_vector
// CHECK: [[INSERT:%.*]] = insertelement <5 x float> poison, float %{{.*}}, i64 0
// CHECK: [[SPLAT:%.*]] = shufflevector <5 x float> [[INSERT]], <5 x float> poison, <5 x i32> zeroinitializer
// CHECK: [[POW:%.*]] = call {{.*}}<5 x float> @llvm.pow.v5f32(<5 x float> %{{.*}}, <5 x float> [[SPLAT]])
// CHECK: ret <5 x float> [[POW]]
vector<float, 5> test_pow_scalar_long_vector(vector<float, 5> base,
                                            float exponent) {
  return pow(base, exponent);
}
