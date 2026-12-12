; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - | FileCheck %s --implicit-check-not="OpTypeInt {{[0-9]+}} 1"

; `!spirv.signed` is ignored on variables of floats, structs and i1, and on
; variables that are not Input or Output. Not validated: spirv-val rejects i1
; (OpTypeBool) interface variables.

; CHECK-DAG: OpName %[[#]] "in_f"
; CHECK-DAG: OpName %[[#]] "in_struct"
; CHECK-DAG: OpName %[[#]] "in_bool"
; CHECK-DAG: OpName %[[#]] "priv"

@in_f = external hidden thread_local addrspace(7) externally_initialized constant float, !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}
@in_struct = external hidden thread_local addrspace(7) externally_initialized constant { i32, float }, !spirv.Decorations !{!{i32 30, i32 1}}, !spirv.signed !{}
@in_bool = external hidden thread_local addrspace(7) externally_initialized constant i1, !spirv.Decorations !{!{i32 30, i32 2}}, !spirv.signed !{}
@priv = internal addrspace(10) global i32 0, !spirv.signed !{}

define void @main() #0 {
entry:
  %f = load float, ptr addrspace(7) @in_f, align 4
  %s = load { i32, float }, ptr addrspace(7) @in_struct, align 4
  %b = load i1, ptr addrspace(7) @in_bool, align 1
  %si = extractvalue { i32, float } %s, 0
  %fi = fptosi float %f to i32
  %bi = zext i1 %b to i32
  %x = add i32 %si, %fi
  %y = add i32 %x, %bi
  store i32 %y, ptr addrspace(10) @priv, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }
