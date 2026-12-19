; Types that only the AuxData records use must be declared once.

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info -spirv-preserve-auxdata %s -o - \
; RUN:   | FileCheck %s --implicit-check-not=OpTypeVoid \
; RUN:   --implicit-check-not='OpTypeInt 32' --implicit-check-not=OpTypeFloat
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info -spirv-preserve-auxdata \
; RUN:   %s -o - -filetype=obj | spirv-val %}

; AMD triples emit AuxData records by default, and their modules have a
; variable of type i32.
; RUN: llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - | FileCheck %s --check-prefix=AMD \
; RUN:   --implicit-check-not=OpTypeVoid --implicit-check-not='OpTypeInt 32' \
; RUN:   --implicit-check-not=OpTypeFloat
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - -filetype=obj | spirv-val %}

; CHECK: OpTypeVoid
; CHECK: OpTypeInt 32 0
; CHECK: OpTypeFloat 32

; AMD: OpTypeInt 32 0
; AMD: OpTypeVoid
; AMD: OpTypeFloat 32

@a = addrspace(1) global i8 0, !some.md !0
@b = addrspace(1) global i8 0, !other.md !1

!0 = !{i32 5, float 1.0}
!1 = !{i32 6, float 2.0}
