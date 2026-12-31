// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library \
// RUN:   -finclude-default-header -fnative-half-type -emit-llvm -O0 -o - %s \
// RUN:   | FileCheck %s --check-prefix=DXIL
// RUN: %clang_cc1 -triple spirv-unknown-vulkan-library \
// RUN:   -finclude-default-header -fnative-half-type -emit-llvm -O0 -o - %s \
// RUN:   | FileCheck %s --check-prefix=SPIRV

// DXIL-LABEL: define void @test_column_major
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 0, i8 0)
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 0, i8 1)
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 1, i8 0)
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 1, i8 1)
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 2, i8 0)
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 2, i8 1)
// SPIRV-LABEL: define {{.*}}void @test_column_major
// SPIRV-COUNT-6: call {{.*}}float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7)
[shader("pixel")]
float test_column_major(column_major float2x3 value : COLOR) : SV_Target {
  float2x3 result = EvaluateAttributeCentroid(value);
  return result[0][0] + result[0][1] + result[0][2] +
         result[1][0] + result[1][1] + result[1][2];
}

// DXIL-LABEL: define void @test_row_major
// DXIL: call {{.*}}half @llvm.dx.eval.centroid.f16(i32 0, i32 0, i8 0)
// DXIL: call {{.*}}half @llvm.dx.eval.centroid.f16(i32 0, i32 1, i8 0)
// DXIL: call {{.*}}half @llvm.dx.eval.centroid.f16(i32 0, i32 0, i8 1)
// DXIL: call {{.*}}half @llvm.dx.eval.centroid.f16(i32 0, i32 1, i8 1)
// DXIL: call {{.*}}half @llvm.dx.eval.centroid.f16(i32 0, i32 0, i8 2)
// DXIL: call {{.*}}half @llvm.dx.eval.centroid.f16(i32 0, i32 1, i8 2)
// SPIRV-LABEL: define {{.*}}void @test_row_major
// SPIRV-COUNT-6: call {{.*}}half @llvm.spv.eval.centroid.f16.p7(ptr addrspace(7)
[shader("pixel")]
half test_row_major(row_major half2x3 value : COLOR) : SV_Target {
  half2x3 result = EvaluateAttributeCentroid(value);
  return result[0][0] + result[0][1] + result[0][2] +
         result[1][0] + result[1][1] + result[1][2];
}
