// RUN: %clang_cc1 -finclude-default-header -x hlsl -triple dxil-pc-shadermodel6.3-library %s -fnative-half-type -emit-llvm -disable-llvm-passes -o - | FileCheck %s --check-prefixes=CHECK,NATIVE_HALF -DTARGET=dx
// RUN: %clang_cc1 -finclude-default-header -x hlsl -triple spirv-unknown-vulkan-library %s -emit-llvm -disable-llvm-passes -o - | FileCheck %s --check-prefixes=CHECK,NO_HALF -DTARGET=spv

// CHECK-LABEL: test_ddx_coarse_half2x3
// NATIVE_HALF: call fast <6 x half> @llvm.[[TARGET]].ddx.coarse.v6f16(<6 x half> %{{.*}})
// NO_HALF: call fast <6 x float> @llvm.[[TARGET]].ddx.coarse.v6f32(<6 x float> %{{.*}})
half2x3 test_ddx_coarse_half2x3(half2x3 p0) { return ddx_coarse(p0); }

// CHECK-LABEL: test_ddx_coarse_half3x4
// NATIVE_HALF: call fast <12 x half> @llvm.[[TARGET]].ddx.coarse.v12f16(<12 x half> %{{.*}})
// NO_HALF: call fast <12 x float> @llvm.[[TARGET]].ddx.coarse.v12f32(<12 x float> %{{.*}})
half3x4 test_ddx_coarse_half3x4(half3x4 p0) { return ddx_coarse(p0); }

// CHECK-LABEL: test_ddx_coarse_half4x4
// NATIVE_HALF: call fast <16 x half> @llvm.[[TARGET]].ddx.coarse.v16f16(<16 x half> %{{.*}})
// NO_HALF: call fast <16 x float> @llvm.[[TARGET]].ddx.coarse.v16f32(<16 x float> %{{.*}})
half4x4 test_ddx_coarse_half4x4(half4x4 p0) { return ddx_coarse(p0); }

// CHECK-LABEL: test_ddx_coarse_float2x3
// CHECK: call fast <6 x float> @llvm.[[TARGET]].ddx.coarse.v6f32(<6 x float> %{{.*}})
float2x3 test_ddx_coarse_float2x3(float2x3 p0) { return ddx_coarse(p0); }

// CHECK-LABEL: test_ddx_coarse_float3x4
// CHECK: call fast <12 x float> @llvm.[[TARGET]].ddx.coarse.v12f32(<12 x float> %{{.*}})
float3x4 test_ddx_coarse_float3x4(float3x4 p0) { return ddx_coarse(p0); }

// CHECK-LABEL: test_ddx_coarse_float4x4
// CHECK: call fast <16 x float> @llvm.[[TARGET]].ddx.coarse.v16f32(<16 x float> %{{.*}})
float4x4 test_ddx_coarse_float4x4(float4x4 p0) { return ddx_coarse(p0); }
