; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - | FileCheck %s
; RUN: llc -O3 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}
; RUN: %if spirv-tools %{ llc -O3 -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; Input and Output variables marked `!spirv.signed` have signed integer types.
; Values are bitcast to and from them on load and store, including through the
; GEPs Clang emits at -O3. The unmarked `in_u` comes first, so the signed types
; cannot come from the type cache.

; CHECK-DAG: OpName %[[#IN_U:]] "in_u"
; CHECK-DAG: OpName %[[#IN_S:]] "in_s"
; CHECK-DAG: OpName %[[#IN_V2:]] "in_v2"
; CHECK-DAG: OpName %[[#IN_A:]] "in_a"
; CHECK-DAG: OpName %[[#IN_AV:]] "in_av"
; CHECK-DAG: OpName %[[#IN_16:]] "in_16"
; CHECK-DAG: OpName %[[#IN_64:]] "in_64"
; CHECK-DAG: OpName %[[#IN_N:]] "in_n"
; CHECK-DAG: OpName %[[#OUT_S:]] "out_s"
; CHECK-DAG: OpName %[[#OUT_A:]] "out_a"
; CHECK-DAG: OpName %[[#OUT_A1:]] "out_a1"
; CHECK-DAG: OpName %[[#OUT_N:]] "out_n"

; CHECK-DAG: %[[#U32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#S32:]] = OpTypeInt 32 1
; CHECK-DAG: %[[#S16:]] = OpTypeInt 16 1
; CHECK-DAG: %[[#S64:]] = OpTypeInt 64 1
; CHECK-DAG: %[[#S32V2:]] = OpTypeVector %[[#S32]] 2
; CHECK-DAG: %[[#S32V4:]] = OpTypeVector %[[#S32]] 4
; CHECK-DAG: %[[#S32A2:]] = OpTypeArray %[[#S32]] %[[#]]
; CHECK-DAG: %[[#S32V4A3:]] = OpTypeArray %[[#S32V4]] %[[#]]
; CHECK-DAG: %[[#S32A2A2:]] = OpTypeArray %[[#S32A2]] %[[#]]
; CHECK-DAG: %[[#PIN_U32:]] = OpTypePointer Input %[[#U32]]
; CHECK-DAG: %[[#PIN_S32:]] = OpTypePointer Input %[[#S32]]
; CHECK-DAG: %[[#PIN_S32V2:]] = OpTypePointer Input %[[#S32V2]]
; CHECK-DAG: %[[#PIN_S32V4:]] = OpTypePointer Input %[[#S32V4]]
; CHECK-DAG: %[[#PIN_S32A2:]] = OpTypePointer Input %[[#S32A2]]
; CHECK-DAG: %[[#PIN_S32V4A3:]] = OpTypePointer Input %[[#S32V4A3]]
; CHECK-DAG: %[[#PIN_S16:]] = OpTypePointer Input %[[#S16]]
; CHECK-DAG: %[[#PIN_S64:]] = OpTypePointer Input %[[#S64]]
; CHECK-DAG: %[[#POUT_S32:]] = OpTypePointer Output %[[#S32]]
; CHECK-DAG: %[[#POUT_S32A2:]] = OpTypePointer Output %[[#S32A2]]
; CHECK-DAG: %[[#IN_U]] = OpVariable %[[#PIN_U32]] Input
; CHECK-DAG: %[[#IN_S]] = OpVariable %[[#PIN_S32]] Input
; CHECK-DAG: %[[#IN_V2]] = OpVariable %[[#PIN_S32V2]] Input
; CHECK-DAG: %[[#IN_A]] = OpVariable %[[#PIN_S32A2]] Input
; CHECK-DAG: %[[#IN_AV]] = OpVariable %[[#PIN_S32V4A3]] Input
; CHECK-DAG: %[[#IN_16]] = OpVariable %[[#PIN_S16]] Input
; CHECK-DAG: %[[#IN_64]] = OpVariable %[[#PIN_S64]] Input
; CHECK-DAG: %[[#IN_N]] = OpVariable %[[#]] Input
; CHECK-DAG: %[[#OUT_S]] = OpVariable %[[#POUT_S32]] Output
; CHECK-DAG: %[[#OUT_A]] = OpVariable %[[#POUT_S32A2]] Output
; CHECK-DAG: %[[#OUT_A1]] = OpVariable %[[#POUT_S32A2]] Output

; CHECK: %[[#U:]] = OpLoad %[[#U32]] %[[#IN_U]]
; CHECK: %[[#S:]] = OpLoad %[[#S32]] %[[#IN_S]]
; CHECK-NEXT: %[[#SU:]] = OpBitcast %[[#U32]] %[[#S]]
; CHECK-NEXT: %[[#SUM:]] = OpIAdd %[[#U32]] %[[#SU]] %[[#U]]
; CHECK-NEXT: %[[#SUMS:]] = OpBitcast %[[#S32]] %[[#SUM]]
; CHECK-NEXT: OpStore %[[#OUT_S]] %[[#SUMS]]
; CHECK: %[[#V2:]] = OpLoad %[[#S32V2]] %[[#IN_V2]]
; CHECK-NEXT: OpBitcast %[[#]] %[[#V2]]
; CHECK: OpLoad %[[#S16]] %[[#IN_16]]
; CHECK: OpLoad %[[#S64]] %[[#IN_64]]

; OpBitcast does not take arrays: they are converted element by element.
; CHECK: %[[#A:]] = OpLoad %[[#S32A2]] %[[#IN_A]]
; CHECK-NEXT: %[[#A0:]] = OpCompositeExtract %[[#S32]] %[[#A]] 0
; CHECK-NEXT: %[[#A0U:]] = OpBitcast %[[#U32]] %[[#A0]]
; CHECK-NEXT: %[[#A1:]] = OpCompositeExtract %[[#S32]] %[[#A]] 1
; CHECK-NEXT: %[[#A1U:]] = OpBitcast %[[#U32]] %[[#A1]]
; CHECK-NEXT: %[[#AU:]] = OpCompositeConstruct %[[#]] %[[#A0U]] %[[#A1U]]
; CHECK-NEXT: %[[#B0:]] = OpCompositeExtract %[[#U32]] %[[#AU]] 0
; CHECK-NEXT: %[[#B0S:]] = OpBitcast %[[#S32]] %[[#B0]]
; CHECK-NEXT: %[[#B1:]] = OpCompositeExtract %[[#U32]] %[[#AU]] 1
; CHECK-NEXT: %[[#B1S:]] = OpBitcast %[[#S32]] %[[#B1]]
; CHECK-NEXT: %[[#AS:]] = OpCompositeConstruct %[[#S32A2]] %[[#B0S]] %[[#B1S]]
; CHECK-NEXT: OpStore %[[#OUT_A]] %[[#AS]]

; GEPs: element 0 through the base pointer, constant byte offsets, and dynamic
; indices.
; CHECK: %[[#P0:]] = OpAccessChain %[[#PIN_S32]] %[[#IN_A]]
; CHECK-NEXT: OpLoad %[[#S32]] %[[#P0]]
; CHECK: %[[#P1:]] = OpInBoundsAccessChain %[[#PIN_S32]] %[[#IN_A]]
; CHECK-NEXT: OpLoad %[[#S32]] %[[#P1]]
; CHECK: %[[#Q0:]] = OpInBoundsAccessChain %[[#POUT_S32]] %[[#OUT_A]]
; CHECK-NEXT: %[[#E0:]] = OpBitcast %[[#S32]]
; CHECK-NEXT: OpStore %[[#Q0]] %[[#E0]]
; CHECK: %[[#Q1:]] = OpInBoundsAccessChain %[[#POUT_S32]] %[[#OUT_A]]
; CHECK: %[[#PV:]] = OpAccessChain %[[#PIN_S32V4]] %[[#IN_AV]] %[[#U]]
; CHECK-NEXT: OpLoad %[[#S32V4]] %[[#PV]]
; CHECK: %[[#QD:]] = OpAccessChain %[[#POUT_S32]] %[[#OUT_A]] %[[#U]]
; CHECK-NEXT: %[[#ED:]] = OpBitcast %[[#S32]]
; CHECK-NEXT: OpStore %[[#QD]] %[[#ED]]

; Nested arrays are converted recursively, and a GEP of a GEP is retyped after
; its base.
; CHECK: %[[#N:]] = OpLoad %[[#S32A2A2]] %[[#IN_N]]
; CHECK-NEXT: %[[#NR:]] = OpCompositeExtract %[[#S32A2]] %[[#N]] 0
; CHECK-NEXT: %[[#NE:]] = OpCompositeExtract %[[#S32]] %[[#NR]] 0
; CHECK-NEXT: OpBitcast %[[#U32]] %[[#NE]]
; CHECK: %[[#NS:]] = OpCompositeConstruct %[[#S32A2A2]]
; CHECK-NEXT: OpStore %[[#OUT_N]] %[[#NS]]
; CHECK: %[[#ROW:]] = OpInBoundsAccessChain %[[#PIN_S32A2]] %[[#IN_N]]
; CHECK-NEXT: %[[#EL:]] = OpAccessChain %[[#PIN_S32]] %[[#ROW]]
; CHECK-NEXT: OpLoad %[[#S32]] %[[#EL]]

; <1 x i32> (HLSL `int1`) is a scalar.
; CHECK: %[[#A1S:]] = OpCompositeConstruct %[[#S32A2]]
; CHECK-NEXT: OpStore %[[#OUT_A1]] %[[#A1S]]

@in_u = external hidden thread_local addrspace(7) externally_initialized constant i32, !spirv.Decorations !{!{i32 30, i32 0}}
@in_s = external hidden thread_local addrspace(7) externally_initialized constant i32, !spirv.Decorations !{!{i32 30, i32 1}}, !spirv.signed !{}
@in_v2 = external hidden thread_local addrspace(7) externally_initialized constant <2 x i32>, !spirv.Decorations !{!{i32 30, i32 2}}, !spirv.signed !{}
@in_16 = external hidden thread_local addrspace(7) externally_initialized constant i16, !spirv.Decorations !{!{i32 30, i32 3}}, !spirv.signed !{}
@in_64 = external hidden thread_local addrspace(7) externally_initialized constant i64, !spirv.Decorations !{!{i32 30, i32 4}}, !spirv.signed !{}
@in_a = external hidden thread_local addrspace(7) externally_initialized constant [2 x i32], !spirv.Decorations !{!{i32 30, i32 5}}, !spirv.signed !{}
@in_av = external hidden thread_local addrspace(7) externally_initialized constant [3 x <4 x i32>], !spirv.Decorations !{!{i32 30, i32 7}}, !spirv.signed !{}
@in_n = external hidden thread_local addrspace(7) externally_initialized constant [2 x [2 x i32]], !spirv.Decorations !{!{i32 30, i32 10}}, !spirv.signed !{}
@out_s = external hidden thread_local addrspace(8) global i32, !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}
@out_a = external hidden thread_local addrspace(8) global [2 x i32], !spirv.Decorations !{!{i32 30, i32 1}}, !spirv.signed !{}
@out_a1 = external hidden thread_local addrspace(8) global [2 x <1 x i32>], !spirv.Decorations !{!{i32 30, i32 3}}, !spirv.signed !{}
@out_n = external hidden thread_local addrspace(8) global [2 x [2 x i32]], !spirv.Decorations !{!{i32 30, i32 5}}, !spirv.signed !{}

define void @main() #0 {
entry:
  %u = load i32, ptr addrspace(7) @in_u, align 4
  %s = load i32, ptr addrspace(7) @in_s, align 4
  %su = add i32 %s, %u
  store i32 %su, ptr addrspace(8) @out_s, align 4
  %v2 = load <2 x i32>, ptr addrspace(7) @in_v2, align 8
  %v2y = extractelement <2 x i32> %v2, i32 1
  %s16 = load i16, ptr addrspace(7) @in_16, align 2
  %s16w = sext i16 %s16 to i32
  %s64 = load i64, ptr addrspace(7) @in_64, align 8
  %s64n = trunc i64 %s64 to i32
  %a = load [2 x i32], ptr addrspace(7) @in_a, align 4
  store [2 x i32] %a, ptr addrspace(8) @out_a, align 4
  %a0 = load i32, ptr addrspace(7) @in_a, align 4
  %a1 = load i32, ptr addrspace(7) getelementptr inbounds nuw (i8, ptr addrspace(7) @in_a, i32 4), align 4
  store i32 %a1, ptr addrspace(8) @out_a, align 4
  store i32 %a0, ptr addrspace(8) getelementptr inbounds nuw (i8, ptr addrspace(8) @out_a, i32 4), align 4
  %pv = getelementptr [3 x <4 x i32>], ptr addrspace(7) @in_av, i32 0, i32 %u
  %v4 = load <4 x i32>, ptr addrspace(7) %pv, align 16
  %v4w = extractelement <4 x i32> %v4, i32 3
  %qd = getelementptr [2 x i32], ptr addrspace(8) @out_a, i32 0, i32 %u
  store i32 %v4w, ptr addrspace(8) %qd, align 4
  %n = load [2 x [2 x i32]], ptr addrspace(7) @in_n, align 4
  store [2 x [2 x i32]] %n, ptr addrspace(8) @out_n, align 4
  %row = getelementptr inbounds nuw [2 x [2 x i32]], ptr addrspace(7) @in_n, i32 0, i32 1
  %el = getelementptr [2 x i32], ptr addrspace(7) %row, i32 0, i32 %u
  %ne = load i32, ptr addrspace(7) %el, align 4
  %x = add i32 %v2y, %s16w
  %y = add i32 %x, %s64n
  %z = add i32 %y, %ne
  %v1 = insertelement <1 x i32> poison, i32 %z, i32 0
  %a1v = insertvalue [2 x <1 x i32>] poison, <1 x i32> %v1, 0
  %a1w = insertvalue [2 x <1 x i32>] %a1v, <1 x i32> %v1, 1
  store [2 x <1 x i32>] %a1w, ptr addrspace(8) @out_a1, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }
