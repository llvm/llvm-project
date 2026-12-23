; Test documenting that AuxData emits capability-gated scalar types
; (half, double, i64) without declaring the corresponding capabilities
; (Float16, Float64, Int64) when the module's code does not use those types.
;

; RUN: llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   | FileCheck %s --implicit-check-not='OpCapability Float16' \
; RUN:   --implicit-check-not='OpCapability Float64' \
; RUN:   --implicit-check-not='OpCapability Int64'
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   -filetype=obj | not spirv-val 2>&1 | FileCheck %s --check-prefix=VAL %}

; VAL: error: line {{[0-9]+}}: Using a 16-bit floating point type requires the Float16 or Float16Buffer capability, or an extension that explicitly enables 16-bit floating point.

; CHECK: [[HALF:%[0-9]+]] = OpTypeFloat 16
; CHECK: OpConstant [[HALF]] 15872
; CHECK: [[DOUBLE:%[0-9]+]] = OpTypeFloat 64
; CHECK: OpConstant [[DOUBLE]] 1.5
; CHECK: [[I64:%[0-9]+]] = OpTypeInt 64 0
; CHECK: OpConstant [[I64]] 42

@a = addrspace(1) global i8 0, !half.md !0, !double.md !1, !i64.md !2

define spir_func void @f() {
  ret void
}

!0 = !{half 1.5}
!1 = !{double 1.5}
!2 = !{i64 42}
