// RUN: %clang_cc1 -finclude-default-header -x hlsl -triple dxil-pc-shadermodel6.3-library %s -fnative-half-type -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK,DXCHECK
// RUN: %clang_cc1 -finclude-default-header -x hlsl -triple spirv-unknown-vulkan-library %s -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK,SPVCHECK

// CHECK-LABEL: test_fwidth_half2x3
// DXCHECK: call fast <6 x half> @llvm.dx.ddx.coarse.v6f16(<6 x half> %{{.*}})
// DXCHECK: call fast <6 x half> @llvm.fabs.v6f16(<6 x half> %{{.*}})
// DXCHECK: call fast <6 x half> @llvm.dx.ddy.coarse.v6f16(<6 x half> %{{.*}})
// DXCHECK: call fast <6 x half> @llvm.fabs.v6f16(<6 x half> %{{.*}})
// DXCHECK: fadd fast <6 x half> %{{.*}}, %{{.*}}
// SPVCHECK: call fast noundef nofpclass(nan inf) <6 x float> @llvm.spv.fwidth.v6f32(<6 x float> %{{.*}})
half2x3 test_fwidth_half2x3(half2x3 p0) { return fwidth(p0); }

// CHECK-LABEL: test_fwidth_half3x4
// DXCHECK: call fast <12 x half> @llvm.dx.ddx.coarse.v12f16(<12 x half> %{{.*}})
// DXCHECK: call fast <12 x half> @llvm.fabs.v12f16(<12 x half> %{{.*}})
// DXCHECK: call fast <12 x half> @llvm.dx.ddy.coarse.v12f16(<12 x half> %{{.*}})
// DXCHECK: call fast <12 x half> @llvm.fabs.v12f16(<12 x half> %{{.*}})
// DXCHECK: fadd fast <12 x half> %{{.*}}, %{{.*}}
// SPVCHECK: call fast noundef nofpclass(nan inf) <12 x float> @llvm.spv.fwidth.v12f32(<12 x float> %{{.*}})
half3x4 test_fwidth_half3x4(half3x4 p0) { return fwidth(p0); }

// CHECK-LABEL: test_fwidth_half4x4
// DXCHECK: call fast <16 x half> @llvm.dx.ddx.coarse.v16f16(<16 x half> %{{.*}})
// DXCHECK: call fast <16 x half> @llvm.fabs.v16f16(<16 x half> %{{.*}})
// DXCHECK: call fast <16 x half> @llvm.dx.ddy.coarse.v16f16(<16 x half> %{{.*}})
// DXCHECK: call fast <16 x half> @llvm.fabs.v16f16(<16 x half> %{{.*}})
// DXCHECK: fadd fast <16 x half> %{{.*}}, %{{.*}}
// SPVCHECK: call fast noundef nofpclass(nan inf) <16 x float> @llvm.spv.fwidth.v16f32(<16 x float> %{{.*}})
half4x4 test_fwidth_half4x4(half4x4 p0) { return fwidth(p0); }

// CHECK-LABEL: test_fwidth_float2x3
// DXCHECK: call fast <6 x float> @llvm.dx.ddx.coarse.v6f32(<6 x float> %{{.*}})
// DXCHECK: call fast <6 x float> @llvm.fabs.v6f32(<6 x float> %{{.*}})
// DXCHECK: call fast <6 x float> @llvm.dx.ddy.coarse.v6f32(<6 x float> %{{.*}})
// DXCHECK: call fast <6 x float> @llvm.fabs.v6f32(<6 x float> %{{.*}})
// DXCHECK: fadd fast <6 x float> %{{.*}}, %{{.*}}
// SPVCHECK: call fast noundef nofpclass(nan inf) <6 x float> @llvm.spv.fwidth.v6f32(<6 x float> %{{.*}})
float2x3 test_fwidth_float2x3(float2x3 p0) { return fwidth(p0); }

// CHECK-LABEL: test_fwidth_float3x4
// DXCHECK: call fast <12 x float> @llvm.dx.ddx.coarse.v12f32(<12 x float> %{{.*}})
// DXCHECK: call fast <12 x float> @llvm.fabs.v12f32(<12 x float> %{{.*}})
// DXCHECK: call fast <12 x float> @llvm.dx.ddy.coarse.v12f32(<12 x float> %{{.*}})
// DXCHECK: call fast <12 x float> @llvm.fabs.v12f32(<12 x float> %{{.*}})
// DXCHECK: fadd fast <12 x float> %{{.*}}, %{{.*}}
// SPVCHECK: call fast noundef nofpclass(nan inf) <12 x float> @llvm.spv.fwidth.v12f32(<12 x float> %{{.*}})
float3x4 test_fwidth_float3x4(float3x4 p0) { return fwidth(p0); }

// CHECK-LABEL: test_fwidth_float4x4
// DXCHECK: call fast <16 x float> @llvm.dx.ddx.coarse.v16f32(<16 x float> %{{.*}})
// DXCHECK: call fast <16 x float> @llvm.fabs.v16f32(<16 x float> %{{.*}})
// DXCHECK: call fast <16 x float> @llvm.dx.ddy.coarse.v16f32(<16 x float> %{{.*}})
// DXCHECK: call fast <16 x float> @llvm.fabs.v16f32(<16 x float> %{{.*}})
// DXCHECK: fadd fast <16 x float> %{{.*}}, %{{.*}}
// SPVCHECK: call fast noundef nofpclass(nan inf) <16 x float> @llvm.spv.fwidth.v16f32(<16 x float> %{{.*}})
float4x4 test_fwidth_float4x4(float4x4 p0) { return fwidth(p0); }
