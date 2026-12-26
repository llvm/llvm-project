; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; RUN: llc -O0 -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; Without arbitrary precision integer extensions, narrow integers are widened to
; the next legal width and later users assume the bits above the original width
; are zero. The results of ops that can set those bits must be masked back to the
; original width.

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#I64:]] = OpTypeInt 64 0
; CHECK-DAG: %[[#MASK4:]] = OpConstant %[[#I8]] 15
; CHECK-DAG: %[[#MASK24:]] = OpConstant %[[#I32]] 16777215
; CHECK-DAG: %[[#MASK40:]] = OpConstant %[[#I64]] 1099511627775

; CHECK-LABEL: Begin function add_i24
; CHECK: %[[#ADD:]] = OpIAdd %[[#I32]] %[[#]] %[[#]]
; CHECK: %[[#ADD_M:]] = OpBitwiseAnd %[[#I32]] %[[#ADD]] %[[#MASK24]]
; CHECK: OpReturnValue %[[#ADD_M]]
define spir_func i32 @add_i24(i32 %a, i32 %b) {
  %x = trunc i32 %a to i24
  %y = trunc i32 %b to i24
  %r = add i24 %x, %y
  %z = zext i24 %r to i32
  ret i32 %z
}

; CHECK-LABEL: Begin function sub_i24
; CHECK: %[[#SUB:]] = OpISub %[[#I32]] %[[#]] %[[#]]
; CHECK: %[[#SUB_M:]] = OpBitwiseAnd %[[#I32]] %[[#SUB]] %[[#MASK24]]
; CHECK: OpReturnValue %[[#SUB_M]]
define spir_func i32 @sub_i24(i32 %a, i32 %b) {
  %x = trunc i32 %a to i24
  %y = trunc i32 %b to i24
  %r = sub i24 %x, %y
  %z = zext i24 %r to i32
  ret i32 %z
}

; CHECK-LABEL: Begin function mul_i24
; CHECK: %[[#MUL:]] = OpIMul %[[#I32]] %[[#]] %[[#]]
; CHECK: %[[#MUL_M:]] = OpBitwiseAnd %[[#I32]] %[[#MUL]] %[[#MASK24]]
; CHECK: OpReturnValue %[[#MUL_M]]
define spir_func i32 @mul_i24(i32 %a, i32 %b) {
  %x = trunc i32 %a to i24
  %y = trunc i32 %b to i24
  %r = mul i24 %x, %y
  %z = zext i24 %r to i32
  ret i32 %z
}

; CHECK-LABEL: Begin function shl_i24
; CHECK: %[[#SHL:]] = OpShiftLeftLogical %[[#I32]] %[[#]] %[[#]]
; CHECK: %[[#SHL_M:]] = OpBitwiseAnd %[[#I32]] %[[#SHL]] %[[#MASK24]]
; CHECK: OpReturnValue %[[#SHL_M]]
define spir_func i32 @shl_i24(i32 %a, i32 %b) {
  %x = trunc i32 %a to i24
  %y = trunc i32 %b to i24
  %r = shl i24 %x, %y
  %z = zext i24 %r to i32
  ret i32 %z
}

; CHECK-LABEL: Begin function add_i4{{$}}
; CHECK: %[[#ADD4:]] = OpIAdd %[[#I8]] %[[#]] %[[#]]
; CHECK: %[[#ADD4_M:]] = OpBitwiseAnd %[[#I8]] %[[#ADD4]] %[[#MASK4]]
; CHECK: %[[#ZEXT4:]] = OpUConvert %[[#I32]] %[[#ADD4_M]]
; CHECK: OpReturnValue %[[#ZEXT4]]
define spir_func i32 @add_i4(i32 %a, i32 %b) {
  %x = trunc i32 %a to i4
  %y = trunc i32 %b to i4
  %r = add i4 %x, %y
  %z = zext i4 %r to i32
  ret i32 %z
}

; CHECK-LABEL: Begin function add_i40
; CHECK: %[[#ADD40:]] = OpIAdd %[[#I64]] %[[#]] %[[#]]
; CHECK: %[[#ADD40_M:]] = OpBitwiseAnd %[[#I64]] %[[#ADD40]] %[[#MASK40]]
; CHECK: OpReturnValue %[[#ADD40_M]]
define spir_func i40 @add_i40(i64 %a, i64 %b) {
  %x = trunc i64 %a to i40
  %y = trunc i64 %b to i40
  %r = add i40 %x, %y
  ret i40 %r
}

; A negative result is sign extended to the widened width.
; CHECK-LABEL: Begin function fptosi_i24
; CHECK: %[[#FPTOSI:]] = OpConvertFToS %[[#I32]] %[[#]]
; CHECK: %[[#FPTOSI_M:]] = OpBitwiseAnd %[[#I32]] %[[#FPTOSI]] %[[#MASK24]]
; CHECK: OpReturnValue %[[#FPTOSI_M]]
define spir_func i32 @fptosi_i24(float %f) {
  %r = fptosi float %f to i24
  %z = zext i24 %r to i32
  ret i32 %z
}

; The -1 result has all bits of the widened width set.
; CHECK-LABEL: Begin function ucmp_i4
; CHECK: %[[#ULT:]] = OpULessThan %[[#]] %[[#]] %[[#]]
; CHECK: %[[#UCMP:]] = OpSelect %[[#I8]] %[[#ULT]] %[[#]] %[[#]]
; CHECK: %[[#UCMP_M:]] = OpBitwiseAnd %[[#I8]] %[[#UCMP]] %[[#MASK4]]
; CHECK: %[[#UCMP_Z:]] = OpUConvert %[[#I32]] %[[#UCMP_M]]
; CHECK: OpReturnValue %[[#UCMP_Z]]
define spir_func i32 @ucmp_i4(i32 %a, i32 %b) {
  %r = call i4 @llvm.ucmp.i4.i32(i32 %a, i32 %b)
  %z = zext i4 %r to i32
  ret i32 %z
}
