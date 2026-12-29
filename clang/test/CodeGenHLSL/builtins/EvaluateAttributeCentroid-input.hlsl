// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library \
// RUN:   -finclude-default-header -emit-llvm -O0 -o - %s \
// RUN:   | FileCheck %s --check-prefix=DXIL
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library \
// RUN:   -finclude-default-header -emit-llvm -O2 -o - %s \
// RUN:   | FileCheck %s --check-prefix=DXIL
// RUN: %clang_cc1 -triple spirv-unknown-vulkan-library \
// RUN:   -finclude-default-header -emit-llvm -O0 -o - %s \
// RUN:   | FileCheck %s --check-prefix=SPIRV
// RUN: %clang_cc1 -triple spirv-unknown-vulkan-library \
// RUN:   -finclude-default-header -emit-llvm -O2 -o - %s \
// RUN:   | FileCheck %s --check-prefix=SPIRV
// RUN: %if directx-registered-target %{ %clang_cc1 \
// RUN:   -triple dxil-pc-shadermodel6.3-library -finclude-default-header \
// RUN:   -emit-obj -o %t.dxil %s %}
// RUN: %if spirv-registered-target %{ %clang_cc1 \
// RUN:   -triple spirv-unknown-vulkan-library -finclude-default-header \
// RUN:   -emit-obj -o %t.spv %s %}
// RUN: %if spirv-registered-target && spirv-val %{ \
// RUN:   spirv-val --target-env spv1.4 %t.spv %}

float2 helper(float2 value) {
  return EvaluateAttributeCentroid(value.yx);
}

struct Input {
  float4 position : SV_Position;
  noperspective sample float3 color : COLOR0;
};

// DXIL-LABEL: define void @main
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 1, i32 0, i8 1)
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 1, i32 0, i8 0)
// SPIRV-LABEL: define {{.*}}void @main
// SPIRV: call {{.*}}float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7)
// SPIRV: call {{.*}}float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7)
[shader("pixel")]
float2 main(Input input) : SV_Target {
  return helper(input.color.xy);
}

// DXIL-LABEL: define void @dynamic_array
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 0, i8 0)
// DXIL: [[ROW1:%.*]] = call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 1, i8 0)
// DXIL: [[IS_ROW1:%.*]] = icmp eq i32 {{.*}}, {{[18]}}
// DXIL: select i1 [[IS_ROW1]], float [[ROW1]], float {{.*}}
// DXIL: call {{.*}}float @llvm.dx.eval.centroid.f32(i32 0, i32 0, i8 1)
// SPIRV-LABEL: define {{.*}}void @dynamic_array
// SPIRV-COUNT-3: call {{.*}}float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7)
[shader("pixel")]
float dynamic_array(float2 values[2] : COLOR,
                    nointerpolation uint index : INDEX,
                    bool choose : SV_IsFrontFace) : SV_Target {
  if (!choose)
    return 0;
  return EvaluateAttributeCentroid(values[index].x) +
         EvaluateAttributeCentroid(values[0].y);
}
