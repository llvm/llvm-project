; A module with bfloat (OpTypeFloat 16 0) in code and a half constant in
; AuxData metadata must not reuse bfloat for the half constant.
;
; FIXME: AuxData declares OpTypeFloat 16 without the Float16 capability, so
; spirv-val fails until AuxData declares required capabilities (or skips
; constants whose types are not already declared).

; RUN: llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   | FileCheck %s --implicit-check-not='OpCapability Float16'
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   -filetype=obj | not spirv-val 2>&1 | FileCheck %s --check-prefix=VAL %}

; VAL: error: line {{[0-9]+}}: Using a 16-bit floating point type requires the Float16 or Float16Buffer capability, or an extension that explicitly enables 16-bit floating point.

; CHECK: [[BF:%[0-9]+]] = OpTypeFloat 16 0
; CHECK: [[HALF:%[0-9]+]] = OpTypeFloat 16
; CHECK: OpConstant [[HALF]] 15872

@a = addrspace(1) global i8 0, !some.md !0

define spir_func bfloat @f(bfloat %a, bfloat %b) {
  %r = fadd bfloat %a, %b
  ret bfloat %r
}

!0 = !{half 1.5}
