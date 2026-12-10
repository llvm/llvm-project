// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -emit-llvm -finclude-default-header -disable-llvm-passes -o - %s | FileCheck %s --check-prefix=CHECK-DXIL
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -emit-llvm -finclude-default-header -disable-llvm-passes -o - %s | FileCheck %s --check-prefix=CHECK-SPIRV

struct VSOut {
  float4 Pos : SV_Position;
  float2 Cull1[2] : SV_CullDistance1;
  float Cull0 : SV_CullDistance0;
};

// The vertex shader writes the cull distances as system values. Its own input
// with the same name is an arbitrary semantic.
[shader("vertex")]
VSOut vs_main(float4 In : SV_CullDistance) {
  VSOut O;
  O.Pos = In;
  O.Cull1[0] = In.xy;
  O.Cull1[1] = In.zw;
  O.Cull0 = In.x;
  return O;
}

[shader("pixel")]
float4 ps_main(float4 Pos : SV_Position, float Cull0 : SV_CullDistance0,
               float2 Cull1[2] : SV_CullDistance1) : SV_Target {
  return Pos * Cull0 + Cull1[1].y;
}

// CHECK-DXIL-LABEL: define void @vs_main()
// CHECK-DXIL: call <4 x float> @llvm.dx.load.input.v4f32(i32 0, i32 0, i8 0, i32 poison)
// CHECK-DXIL: call void @llvm.dx.store.output.v4f32(i32 0, i32 0, i8 0,
// CHECK-DXIL: call void @llvm.dx.store.output.v2f32(i32 1, i32 0, i8 0,
// CHECK-DXIL: call void @llvm.dx.store.output.v2f32(i32 1, i32 1, i8 0,
// CHECK-DXIL: call void @llvm.dx.store.output.f32(i32 2, i32 0, i8 0,
// CHECK-DXIL-LABEL: define void @ps_main()
// CHECK-DXIL: call <4 x float> @llvm.dx.load.input.v4f32(i32 0, i32 0, i8 0, i32 poison)
// CHECK-DXIL: call float @llvm.dx.load.input.f32(i32 1, i32 0, i8 0, i32 poison)
// CHECK-DXIL: call <2 x float> @llvm.dx.load.input.v2f32(i32 2, i32 0, i8 0, i32 poison)
// CHECK-DXIL: call <2 x float> @llvm.dx.load.input.v2f32(i32 2, i32 1, i8 0, i32 poison)

// The operands of an element are, in order:
//   SigId, Name, CompType, SemanticKind, SemanticIndices, Interpolation, Rows,
//   Cols, StartRow, StartCol, UsageMask, DynIndexMask, GSStream
// The vertex input is a float (9), arbitrary (kind 0) element. The outputs and
// pixel inputs are float (9), linear (2) CullDistance (kind 7) elements, which
// share the clip/cull rows after the position (StartRow 1): index 1 is two rows
// of two columns, and index 0 one column packed at StartCol 2 of the outputs.
// CHECK-DXIL-DAG: !{ptr @vs_main, ![[#VS_IN:]], ![[#VS_OUT:]]}
// CHECK-DXIL-DAG: ![[#VS_IN]] = !{![[#VS_IN_CULL:]]}
// CHECK-DXIL-DAG: ![[#VS_IN_CULL]] = !{i32 0, !"SV_CullDistance", i32 9, i32 0, ![[#ZERO:]], i32 0, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
// CHECK-DXIL-DAG: ![[#VS_OUT]] = !{![[#VS_OUT_POS:]], ![[#VS_OUT_CULL1:]], ![[#VS_OUT_CULL0:]]}
// CHECK-DXIL-DAG: ![[#VS_OUT_CULL1]] = !{i32 1, !"SV_CullDistance", i32 9, i32 7, ![[#ONE_TWO:]], i32 2, i32 2, i8 2, i32 1, i8 0, i8 0, i8 0, i32 0}
// CHECK-DXIL-DAG: ![[#VS_OUT_CULL0]] = !{i32 2, !"SV_CullDistance", i32 9, i32 7, ![[#ZERO]], i32 2, i32 1, i8 1, i32 1, i8 2, i8 0, i8 0, i32 0}
// CHECK-DXIL-DAG: !{ptr @ps_main, ![[#PS_IN:]], ![[#PS_OUT:]]}
// CHECK-DXIL-DAG: ![[#PS_IN]] = !{![[#PS_IN_POS:]], ![[#PS_IN_CULL0:]], ![[#PS_IN_CULL1:]]}
// CHECK-DXIL-DAG: ![[#PS_IN_CULL0]] = !{i32 1, !"SV_CullDistance", i32 9, i32 7, ![[#ZERO]], i32 2, i32 1, i8 1, i32 1, i8 0, i8 0, i8 0, i32 0}
// CHECK-DXIL-DAG: ![[#PS_IN_CULL1]] = !{i32 2, !"SV_CullDistance", i32 9, i32 7, ![[#ONE_TWO]], i32 2, i32 2, i8 2, i32 1, i8 1, i8 0, i8 0, i32 0}
// CHECK-DXIL-DAG: ![[#ZERO]] = !{i32 0}
// CHECK-DXIL-DAG: ![[#ONE_TWO]] = !{i32 1, i32 2}

// CHECK-SPIRV-DAG: @SV_CullDistance0 = {{.*}} addrspace(7) {{.*}} <4 x float>, !spirv.Decorations ![[#VS_IN_LOC:]]
// CHECK-SPIRV-DAG: @SV_CullDistance = {{.*}} addrspace(8) global [5 x float], !spirv.Decorations ![[#CULL:]]
// CHECK-SPIRV-DAG: @SV_CullDistance.{{[0-9]+}} = {{.*}} addrspace(7) {{.*}} [5 x float], !spirv.Decorations ![[#CULL]]

// CHECK-SPIRV-LABEL: define void @vs_main()
// CHECK-SPIRV: %[[CULL1:.*]] = extractvalue %struct.VSOut %{{.*}}, 1
// CHECK-SPIRV: %[[CULL1_0:.*]] = extractvalue [2 x <2 x float>] %[[CULL1]], 0
// CHECK-SPIRV: %[[X0:.*]] = extractelement <2 x float> %[[CULL1_0]], i64 0
// CHECK-SPIRV: %[[P1:.*]] = call ptr addrspace(8) {{.*}} @llvm.structured.gep.p8(ptr addrspace(8) elementtype([5 x float]) @SV_CullDistance, i32 1)
// CHECK-SPIRV: store float %[[X0]], ptr addrspace(8) %[[P1]]
// CHECK-SPIRV: @llvm.structured.gep.p8(ptr addrspace(8) elementtype([5 x float]) @SV_CullDistance, i32 2)
// CHECK-SPIRV: %[[CULL1_1:.*]] = extractvalue [2 x <2 x float>] %[[CULL1]], 1
// CHECK-SPIRV: @llvm.structured.gep.p8(ptr addrspace(8) elementtype([5 x float]) @SV_CullDistance, i32 3)
// CHECK-SPIRV: @llvm.structured.gep.p8(ptr addrspace(8) elementtype([5 x float]) @SV_CullDistance, i32 4)
// CHECK-SPIRV: %[[CULL0:.*]] = extractvalue %struct.VSOut %{{.*}}, 2
// CHECK-SPIRV: %[[P0:.*]] = call ptr addrspace(8) {{.*}} @llvm.structured.gep.p8(ptr addrspace(8) elementtype([5 x float]) @SV_CullDistance, i32 0)
// CHECK-SPIRV: store float %[[CULL0]], ptr addrspace(8) %[[P0]]

// CHECK-SPIRV-LABEL: define void @ps_main()
// CHECK-SPIRV: %[[Q0:.*]] = call ptr addrspace(7) {{.*}} @llvm.structured.gep.p7(ptr addrspace(7) elementtype([5 x float]) @SV_CullDistance.{{[0-9]+}}, i32 0)
// CHECK-SPIRV: %[[IN0:.*]] = load float, ptr addrspace(7) %[[Q0]]
// CHECK-SPIRV: @llvm.structured.gep.p7(ptr addrspace(7) elementtype([5 x float]) @SV_CullDistance.{{[0-9]+}}, i32 1)
// CHECK-SPIRV: @llvm.structured.gep.p7(ptr addrspace(7) elementtype([5 x float]) @SV_CullDistance.{{[0-9]+}}, i32 2)
// CHECK-SPIRV: insertvalue [2 x <2 x float>] poison, <2 x float> %{{.*}}, 0
// CHECK-SPIRV: @llvm.structured.gep.p7(ptr addrspace(7) elementtype([5 x float]) @SV_CullDistance.{{[0-9]+}}, i32 3)
// CHECK-SPIRV: @llvm.structured.gep.p7(ptr addrspace(7) elementtype([5 x float]) @SV_CullDistance.{{[0-9]+}}, i32 4)
// CHECK-SPIRV: insertvalue [2 x <2 x float>] %{{.*}}, <2 x float> %{{.*}}, 1
// CHECK-SPIRV: call spir_func <4 x float> @{{.*}}ps_main{{.*}}(<4 x float> %{{.*}}, float %[[IN0]],

// The built-in has no interpolation decorations.
// CHECK-SPIRV-DAG: ![[#CULL]] = !{![[#CULL_BUILTIN:]]}
// CHECK-SPIRV-DAG: ![[#CULL_BUILTIN]] = !{i32 11, i32 4}
//                                            |       `-> BuiltIn CullDistance
//                                            `-> SPIR-V decoration 'BuiltIn'
