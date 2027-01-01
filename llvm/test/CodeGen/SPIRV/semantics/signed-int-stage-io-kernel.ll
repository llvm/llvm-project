; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; `!spirv.signed` is ignored outside shaders: the Kernel capability forbids
; signed integer types.

; CHECK-NOT: OpTypeInt {{[0-9]+}} 1

@in_s = external hidden addrspace(7) externally_initialized constant i32, !spirv.Decorations !{!{i32 11, i32 38}}, !spirv.signed !{}

define spir_kernel void @k(ptr addrspace(1) %out) {
entry:
  %v = load i32, ptr addrspace(7) @in_s, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
