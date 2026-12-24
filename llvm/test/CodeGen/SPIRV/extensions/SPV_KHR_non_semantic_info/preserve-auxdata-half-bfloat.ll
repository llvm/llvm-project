; FIXME: AuxData matches OpTypeFloat by bit width only and takes the first
; match in the module. half (OpTypeFloat 16) is declared first here, so the
; bfloat constant (16320) is wrongly typed as half instead of bfloat
; (OpTypeFloat 16 0).

; RUN: llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   | FileCheck %s --implicit-check-not=OpTypeFloat
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   -filetype=obj | spirv-val %}

; CHECK: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK: OpTypeFloat 16 0
; CHECK: OpConstant %[[#HALF]] 15872
; CHECK: OpConstant %[[#HALF]] 16320

@a = addrspace(1) global i8 0, !half.md !0, !bfloat.md !1

define spir_func half @g(half %a, half %b) {
  %r = fadd half %a, %b
  ret half %r
}

define spir_func bfloat @f(bfloat %a, bfloat %b) {
  %r = fadd bfloat %a, %b
  ret bfloat %r
}

!0 = !{half 1.5}
!1 = !{bfloat 1.5}
