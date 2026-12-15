; Types that only the AuxData records use must be declared once.

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info -spirv-preserve-auxdata %s -o - \
; RUN:   | FileCheck %s --implicit-check-not=OpTypeVoid \
; RUN:   --implicit-check-not='OpTypeInt 32' --implicit-check-not=OpTypeFloat
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info -spirv-preserve-auxdata \
; RUN:   %s -o - -filetype=obj | not spirv-val 2>&1 | FileCheck %s --check-prefix=VAL %}

; CHECK: OpTypeVoid
; CHECK: OpTypeInt 32 0
; CHECK: OpTypeFloat 32
; FIXME: The second record declares i32 and float again.
; CHECK: OpTypeInt 32 0
; CHECK: OpTypeFloat 32

; VAL: error: {{.*}}Duplicate non-aggregate type declarations are not allowed

@a = addrspace(1) global i8 0, !some.md !0
@b = addrspace(1) global i8 0, !other.md !1

!0 = !{i32 5, float 1.0}
!1 = !{i32 6, float 2.0}
