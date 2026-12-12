// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-pixel -x hlsl -emit-llvm -finclude-default-header -disable-llvm-passes -DSEM=SV_Depth -o - %s | FileCheck %s -DSEM=SV_Depth -DKIND=17 --check-prefixes=CHECK-DXIL,CHECK-DXIL32,CHECK-DXIL-SCALAR
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-pixel -x hlsl -emit-llvm -finclude-default-header -disable-llvm-passes -DSEM=SV_DepthLessEqual -o - %s | FileCheck %s -DSEM=SV_DepthLessEqual -DKIND=18 --check-prefixes=CHECK-DXIL,CHECK-DXIL32,CHECK-DXIL-SCALAR
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-pixel -x hlsl -emit-llvm -finclude-default-header -disable-llvm-passes -DSEM=SV_DepthGreaterEqual -DTYPE=float1x1 -o - %s | FileCheck %s -DSEM=SV_DepthGreaterEqual -DKIND=19 --check-prefixes=CHECK-DXIL,CHECK-DXIL32,CHECK-DXIL-MATRIX
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-pixel -x hlsl -emit-llvm -finclude-default-header -fnative-half-type -disable-llvm-passes -DSEM=SV_Depth -DTYPE=half -o - %s | FileCheck %s -DSEM=SV_Depth -DKIND=17 --check-prefixes=CHECK-DXIL,CHECK-DXIL16
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-pixel -x hlsl -emit-llvm -finclude-default-header -disable-llvm-passes -DSEM=SV_Depth -o - %s | FileCheck %s -DSEM=SV_Depth --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-SCALAR,CHECK-SPIRV-DEPTH
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-pixel -x hlsl -emit-llvm -finclude-default-header -disable-llvm-passes -DSEM=SV_DepthLessEqual -DTYPE=half -o - %s | FileCheck %s -DSEM=SV_DepthLessEqual --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-SCALAR,CHECK-SPIRV-LESS
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-pixel -x hlsl -emit-llvm -finclude-default-header -disable-llvm-passes -DSEM=SV_DepthGreaterEqual1 -DTYPE=float1 -o - %s | FileCheck %s -DSEM=SV_DepthGreaterEqual --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-GREATER,CHECK-SPIRV-VECTOR

// FIXME: Enable once the SPIR-V backend can store a float1x1 struct member.
// It emits an OpCompositeExtract on a scalar for the store of the [1 x <1 x float>] member.
// %clang_cc1 -triple spirv-pc-vulkan1.3-pixel -x hlsl -emit-llvm -finclude-default-header -disable-llvm-passes -DSEM=SV_DepthGreaterEqual1 -DTYPE=float1x1 -o - %s | FileCheck %s -DSEM=SV_DepthGreaterEqual --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-GREATER,CHECK-SPIRV-MATRIX

#ifndef TYPE
#define TYPE float
#endif

struct Output {
  TYPE Depth : SEM;
  float4 Color : SV_Target;
};

Output main(float4 p : A) {
  Output O;
  O.Depth = (TYPE)p.z;
  O.Color = p;
  return O;
}

// The depth is an output element that does not consume a render target row.
// CHECK-DXIL-LABEL: define void @main()
// CHECK-DXIL-SCALAR: call void @llvm.dx.store.output.f32(i32 0, i32 0, i8 0, float %{{.*}})
// CHECK-DXIL-MATRIX: call void @llvm.dx.store.output.v1f32(i32 0, i32 0, i8 0, <1 x float> %{{.*}})
// CHECK-DXIL16: call void @llvm.dx.store.output.f16(i32 0, i32 0, i8 0, half %{{.*}})
// CHECK-DXIL: call void @llvm.dx.store.output.v4f32(i32 1, i32 0, i8 0, <4 x float> %{{.*}})

// CHECK-DXIL32-DAG: !{i32 0, !"[[SEM]]", i32 9, i32 [[KIND]], ![[#ZERO:]], i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
// CHECK-DXIL16-DAG: !{i32 0, !"[[SEM]]", i32 8, i32 [[KIND]], ![[#ZERO:]], i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
// CHECK-DXIL-DAG: !{i32 1, !"SV_Target", i32 9, i32 16, ![[#ZERO]], i32 0, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
// CHECK-DXIL-DAG: ![[#ZERO]] = !{i32 0}

// FragDepth is a 32-bit float scalar. A 32-bit half is stored as is, and a
// one-element vector or 1x1 matrix is stored as its element. The semantic index
// is ignored.
// CHECK-SPIRV-DAG: @[[SEM]] = external hidden thread_local addrspace(8) global float, !spirv.Decorations ![[#MD_0:]]
// CHECK-SPIRV-DAG: @SV_Target0 = external hidden thread_local addrspace(8) global <4 x float>, !spirv.Decorations ![[#MD_2:]]
// CHECK-SPIRV-LABEL: define void @main()
// CHECK-SPIRV-VECTOR: [[ELT:%.*]] = extractelement <1 x float> %{{.*}}, i64 0
// CHECK-SPIRV-VECTOR: store float [[ELT]], ptr addrspace(8) @[[SEM]], align 4
// CHECK-SPIRV-MATRIX: [[ROW:%.*]] = extractvalue [1 x <1 x float>] %{{.*}}, 0
// CHECK-SPIRV-MATRIX: [[ELT:%.*]] = extractelement <1 x float> [[ROW]], i64 0
// CHECK-SPIRV-MATRIX: store float [[ELT]], ptr addrspace(8) @[[SEM]], align 4
// CHECK-SPIRV-SCALAR: store float %{{.*}}, ptr addrspace(8) @[[SEM]], align 4

// Writing FragDepth requires DepthReplacing. The conservative depth outputs
// also declare DepthLess or DepthGreater.
// CHECK-SPIRV-DEPTH: !spirv.ExecutionMode = !{![[#REPLACING:]]}{{$}}
// CHECK-SPIRV-LESS: !spirv.ExecutionMode = !{![[#REPLACING:]], ![[#LESS:]]}{{$}}
// CHECK-SPIRV-GREATER: !spirv.ExecutionMode = !{![[#REPLACING:]], ![[#GREATER:]]}{{$}}
// CHECK-SPIRV-DAG: ![[#REPLACING]] = !{ptr @main, i32 12}
// CHECK-SPIRV-LESS-DAG: ![[#LESS]] = !{ptr @main, i32 15}
// CHECK-SPIRV-GREATER-DAG: ![[#GREATER]] = !{ptr @main, i32 14}

// CHECK-SPIRV-DAG: ![[#MD_0]] = !{![[#BUILTIN:]]}
// CHECK-SPIRV-DAG: ![[#BUILTIN]] = !{i32 11, i32 22}
//                                      |       `-> BuiltIn FragDepth
//                                      `-> SPIR-V decoration 'BuiltIn'
// The render target keeps location 0.
// CHECK-SPIRV-DAG: ![[#MD_2]] = !{![[#LOC:]]}
// CHECK-SPIRV-DAG: ![[#LOC]] = !{i32 30, i32 0}
