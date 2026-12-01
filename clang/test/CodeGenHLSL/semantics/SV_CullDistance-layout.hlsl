// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -emit-llvm -finclude-default-header -disable-llvm-passes -o - %s | FileCheck %s --check-prefix=CHECK-DXIL
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -emit-llvm -finclude-default-header -disable-llvm-passes -o - %s | FileCheck %s --check-prefix=CHECK-SPIRV

// Semantic indices of SV_CullDistance that are not contiguous or that are on
// the fields of a nested struct.
//
// DXIL: each leaf is its own signature element with its semantic index.
// SPIR-V: each leaf starts at an offset into the CullDistance array, in
// increasing semantic index order, regardless of gaps or declaration order.

// Indices 0 and 5: index 5 directly follows index 0 in the SPIR-V array.
struct GapOut {
  float4 Pos : SV_Position;
  float C0 : SV_CullDistance0;
  float2 C5 : SV_CullDistance5;
};
[shader("vertex")]
GapOut vs_gap(float4 In : A) {
  GapOut O;
  O.Pos = In;
  O.C0 = In.x;
  O.C5 = In.yz;
  return O;
}

// The fields of a nested struct, declared in decreasing index order: B (index
// 1) is at 0 to 1 of the SPIR-V array and A (index 2) is at 2.
struct Inner {
  float A : SV_CullDistance2;
  float2 B : SV_CullDistance1;
};
struct NestedOut {
  float4 Pos : SV_Position;
  Inner I;
};
[shader("vertex")]
NestedOut vs_nested(float4 In : A) {
  NestedOut O;
  O.Pos = In;
  O.I.A = In.x;
  O.I.B = In.yz;
  return O;
}

// CHECK-DXIL-LABEL: define void @vs_gap()
// CHECK-DXIL: call void @llvm.dx.store.output.f32(i32 1, i32 0, i8 0,
// CHECK-DXIL: call void @llvm.dx.store.output.v2f32(i32 2, i32 0, i8 0,
// CHECK-DXIL-LABEL: define void @vs_nested()
// CHECK-DXIL: call void @llvm.dx.store.output.f32(i32 1, i32 0, i8 0,
// CHECK-DXIL: call void @llvm.dx.store.output.v2f32(i32 2, i32 0, i8 0,

// The operands of an element are, in order:
//   SigId, Name, CompType, SemanticKind, SemanticIndices, Interpolation, Rows,
//   Cols, StartRow, StartCol, UsageMask, DynIndexMask, GSStream
// CHECK-DXIL-DAG: !{ptr @vs_gap, ![[#GAP_IN:]], ![[#GAP_OUT:]]}
// CHECK-DXIL-DAG: ![[#GAP_OUT]] = !{![[#GAP_POS:]], ![[#GAP_C0:]], ![[#GAP_C5:]]}
// CHECK-DXIL-DAG: ![[#GAP_C0]] = !{i32 1, !"SV_CullDistance", i32 9, i32 7, ![[#IDX0:]], i32 2, i32 1, i8 1,
// CHECK-DXIL-DAG: ![[#GAP_C5]] = !{i32 2, !"SV_CullDistance", i32 9, i32 7, ![[#IDX5:]], i32 2, i32 1, i8 2,
// CHECK-DXIL-DAG: !{ptr @vs_nested, ![[#NESTED_IN:]], ![[#NESTED_OUT:]]}
// CHECK-DXIL-DAG: ![[#NESTED_OUT]] = !{![[#NESTED_POS:]], ![[#NESTED_A:]], ![[#NESTED_B:]]}
// CHECK-DXIL-DAG: ![[#NESTED_A]] = !{i32 1, !"SV_CullDistance", i32 9, i32 7, ![[#IDX2:]], i32 2, i32 1, i8 1,
// CHECK-DXIL-DAG: ![[#NESTED_B]] = !{i32 2, !"SV_CullDistance", i32 9, i32 7, ![[#IDX1:]], i32 2, i32 1, i8 2,
// CHECK-DXIL-DAG: ![[#IDX0]] = !{i32 0}
// CHECK-DXIL-DAG: ![[#IDX1]] = !{i32 1}
// CHECK-DXIL-DAG: ![[#IDX2]] = !{i32 2}
// CHECK-DXIL-DAG: ![[#IDX5]] = !{i32 5}

// Each entry point has its own CullDistance array of three floats.

// CHECK-SPIRV-LABEL: define void @vs_gap()
// CHECK-SPIRV: %[[C0:.*]] = extractvalue %struct.GapOut %{{.*}}, 1
// CHECK-SPIRV: %[[P0:.*]] = call ptr addrspace(8) {{.*}} @llvm.structured.gep.p8(ptr addrspace(8) elementtype([3 x float]) @[[GAP:SV_CullDistance]], i32 0)
// CHECK-SPIRV: store float %[[C0]], ptr addrspace(8) %[[P0]]
// CHECK-SPIRV: %[[C5:.*]] = extractvalue %struct.GapOut %{{.*}}, 2
// CHECK-SPIRV: %[[C5_X:.*]] = extractelement <2 x float> %[[C5]], i64 0
// CHECK-SPIRV: %[[P1:.*]] = call ptr addrspace(8) {{.*}} @llvm.structured.gep.p8(ptr addrspace(8) elementtype([3 x float]) @[[GAP]], i32 1)
// CHECK-SPIRV: store float %[[C5_X]], ptr addrspace(8) %[[P1]]
// CHECK-SPIRV: %[[C5_Y:.*]] = extractelement <2 x float> %[[C5]], i64 1
// CHECK-SPIRV: %[[P2:.*]] = call ptr addrspace(8) {{.*}} @llvm.structured.gep.p8(ptr addrspace(8) elementtype([3 x float]) @[[GAP]], i32 2)
// CHECK-SPIRV: store float %[[C5_Y]], ptr addrspace(8) %[[P2]]

// CHECK-SPIRV-LABEL: define void @vs_nested()
// CHECK-SPIRV: @llvm.structured.gep.p8(ptr addrspace(8) elementtype([3 x float]) @[[NESTED:SV_CullDistance.[0-9]+]], i32 2)
// CHECK-SPIRV: @llvm.structured.gep.p8(ptr addrspace(8) elementtype([3 x float]) @[[NESTED]], i32 0)
// CHECK-SPIRV: @llvm.structured.gep.p8(ptr addrspace(8) elementtype([3 x float]) @[[NESTED]], i32 1)
