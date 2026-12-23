// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -emit-llvm -finclude-default-header -disable-llvm-passes -o - %s | FileCheck %s --check-prefixes=CHECK,CHECK-F32
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -fnative-half-type -emit-llvm -finclude-default-header -disable-llvm-passes -o - %s | FileCheck %s --check-prefixes=CHECK,CHECK-F16

// DXIL accepts half for SV_CullDistance. Without native 16-bit types it is a
// 32-bit float (CompType 9), and with them it is a 16-bit float (CompType 8).
// SPIR-V rejects half, which is covered by
// clang/test/SemaHLSL/Semantics/culldistance.vs-ps.hlsl.

struct VSOut {
  float4 Pos : SV_Position;
  half2 C : SV_CullDistance;
};
[shader("vertex")]
VSOut vs_main(float4 In : A) {
  VSOut O;
  O.Pos = In;
  O.C = (half2)In.xy;
  return O;
}
[shader("pixel")]
float4 ps_main(float4 Pos : SV_Position,
               half2 C : SV_CullDistance) : SV_Target {
  return Pos * C.x;
}

// CHECK-LABEL: define void @vs_main()
// CHECK-F32: call void @llvm.dx.store.output.v2f32(i32 1, i32 0, i8 0, <2 x float>
// CHECK-F16: call void @llvm.dx.store.output.v2f16(i32 1, i32 0, i8 0, <2 x half>
// CHECK-LABEL: define void @ps_main()
// CHECK-F32: call <2 x float> @llvm.dx.load.input.v2f32(i32 1, i32 0, i8 0, i32 poison)
// CHECK-F16: call <2 x half> @llvm.dx.load.input.v2f16(i32 1, i32 0, i8 0, i32 poison)

// CHECK-F32-DAG: !{i32 1, !"SV_CullDistance", i32 9, i32 7, ![[#]], i32 2, i32 1, i8 2, i32 1, i8 0, i8 0, i8 0, i32 0}
// CHECK-F16-DAG: !{i32 1, !"SV_CullDistance", i32 8, i32 7, ![[#]], i32 2, i32 1, i8 2, i32 1, i8 0, i8 0, i8 0, i32 0}
