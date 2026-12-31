; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -verify-machineinstrs -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -verify-machineinstrs -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; SPIR-V (without sub-byte int extensions) widens sub-pow2 scalars to the next
; legal width by relabeling the LLT only, without inserting any sign-extension.
; Sign-sensitive ops (e.g. signed icmp, ashr, sdiv) on such operands would then
; read the sign bit at the wrong position. The pre-legalizer must emit a
; sign-extend-in-register before the widening so the wide-width signed op
; observes the correct sign bit.

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I16:]] = OpTypeInt 16 0
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#K4:]] = OpConstant %[[#I8]] 4
; CHECK-DAG: %[[#K15:]] = OpConstant %[[#I8]] 15
; CHECK-DAG: %[[#K8:]] = OpConstant %[[#I32]] 8
; CHECK-DAG: %[[#K4095:]] = OpConstant %[[#I16]] 4095
; CHECK-DAG: %[[#K63:]] = OpConstant %[[#I8]] 63

; ----------------------------------------------------------------------------
; icmp slt i4 against zero (the canonical XLA F4E2M1FN sign-bit-check pattern).
; CHECK: OpFunction
; CHECK: %[[#X1:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL1:]] = OpShiftLeftLogical %[[#I8]] %[[#X1]] %[[#K4]]
; CHECK: %[[#SX1:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL1]] %[[#K4]]
; CHECK: OpSLessThan %[[#]] %[[#SX1]] %[[#]]
define spir_kernel void @icmp_slt_i4_zero(i4 %x, ptr addrspace(1) %out) {
  %c = icmp slt i4 %x, 0
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; icmp sle i4: same widening as slt, different SPIR-V opcode.
; CHECK: OpFunction
; CHECK: %[[#X_SLE:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL_SLE:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SLE]] %[[#K4]]
; CHECK: %[[#SX_SLE:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_SLE]] %[[#K4]]
; CHECK: OpSLessThanEqual %[[#]] %[[#SX_SLE]] %[[#]]
define spir_kernel void @icmp_sle_i4_zero(i4 %x, ptr addrspace(1) %out) {
  %c = icmp sle i4 %x, 0
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; icmp sgt i4.
; CHECK: OpFunction
; CHECK: %[[#X_SGT:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL_SGT:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SGT]] %[[#K4]]
; CHECK: %[[#SX_SGT:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_SGT]] %[[#K4]]
; CHECK: OpSGreaterThan %[[#]] %[[#SX_SGT]] %[[#]]
define spir_kernel void @icmp_sgt_i4_zero(i4 %x, ptr addrspace(1) %out) {
  %c = icmp sgt i4 %x, 0
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; icmp sge i4.
; CHECK: OpFunction
; CHECK: %[[#X_SGE:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL_SGE:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SGE]] %[[#K4]]
; CHECK: %[[#SX_SGE:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_SGE]] %[[#K4]]
; CHECK: OpSGreaterThanEqual %[[#]] %[[#SX_SGE]] %[[#]]
define spir_kernel void @icmp_sge_i4_zero(i4 %x, ptr addrspace(1) %out) {
  %c = icmp sge i4 %x, 0
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; icmp slt i4 between two registers: both operands must be sign-extended.
; CHECK: OpFunction
; CHECK: %[[#X2:]] = OpFunctionParameter
; CHECK: %[[#Y2:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLA2:]] = OpShiftLeftLogical %[[#I8]] %[[#X2]] %[[#K4]]
; CHECK: %[[#SXA2:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA2]] %[[#K4]]
; CHECK: %[[#SHLB2:]] = OpShiftLeftLogical %[[#I8]] %[[#Y2]] %[[#K4]]
; CHECK: %[[#SXB2:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB2]] %[[#K4]]
; CHECK: OpSLessThan %[[#]] %[[#SXA2]] %[[#SXB2]]
define spir_kernel void @icmp_slt_i4_reg(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %c = icmp slt i4 %x, %y
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; ashr i4: arithmetic right shift on a widened operand needs the sign bit at
; the top of the wider register.
; CHECK: OpFunction
; CHECK: %[[#X3:]] = OpFunctionParameter
; CHECK: %[[#Y3:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLA3:]] = OpShiftLeftLogical %[[#I8]] %[[#X3]] %[[#K4]]
; CHECK: %[[#SXA3:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA3]] %[[#K4]]
; CHECK: %[[#SHLB3:]] = OpShiftLeftLogical %[[#I8]] %[[#Y3]] %[[#K4]]
; CHECK: %[[#SXB3:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB3]] %[[#K4]]
; CHECK: OpShiftRightArithmetic %[[#I8]] %[[#SXA3]] %[[#SXB3]]
define spir_kernel void @ashr_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = ashr i4 %x, %y
  %z = sext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; sdiv i4: signed division.
; CHECK: OpFunction
; CHECK: %[[#X4:]] = OpFunctionParameter
; CHECK: %[[#Y4:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLA4:]] = OpShiftLeftLogical %[[#I8]] %[[#X4]] %[[#K4]]
; CHECK: %[[#SXA4:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA4]] %[[#K4]]
; CHECK: %[[#SHLB4:]] = OpShiftLeftLogical %[[#I8]] %[[#Y4]] %[[#K4]]
; CHECK: %[[#SXB4:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB4]] %[[#K4]]
; CHECK: %[[#R4:]] = OpSDiv %[[#I8]] %[[#SXA4]] %[[#SXB4]]
; CHECK: OpBitwiseAnd %[[#I8]] %[[#R4]] %[[#K15]]
define spir_kernel void @sdiv_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = sdiv i4 %x, %y
  %z = sext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; smin i4: signed minimum.
; CHECK: OpFunction
; CHECK: %[[#X_SMIN:]] = OpFunctionParameter
; CHECK: %[[#Y_SMIN:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLA_SMIN:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SMIN]] %[[#K4]]
; CHECK: %[[#SXA_SMIN:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA_SMIN]] %[[#K4]]
; CHECK: %[[#SHLB_SMIN:]] = OpShiftLeftLogical %[[#I8]] %[[#Y_SMIN]] %[[#K4]]
; CHECK: %[[#SXB_SMIN:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB_SMIN]] %[[#K4]]
; CHECK: %[[#R_SMIN:]] = OpExtInst %[[#I8]] %[[#]] s_min %[[#SXA_SMIN]] %[[#SXB_SMIN]]
; CHECK: OpBitwiseAnd %[[#I8]] %[[#R_SMIN]] %[[#K15]]
define spir_kernel void @smin_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = call i4 @llvm.smin.i4(i4 %x, i4 %y)
  %z = sext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; smax i4: signed maximum.
; CHECK: OpFunction
; CHECK: %[[#X_SMAX:]] = OpFunctionParameter
; CHECK: %[[#Y_SMAX:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLA_SMAX:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SMAX]] %[[#K4]]
; CHECK: %[[#SXA_SMAX:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA_SMAX]] %[[#K4]]
; CHECK: %[[#SHLB_SMAX:]] = OpShiftLeftLogical %[[#I8]] %[[#Y_SMAX]] %[[#K4]]
; CHECK: %[[#SXB_SMAX:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB_SMAX]] %[[#K4]]
; CHECK: %[[#R_SMAX:]] = OpExtInst %[[#I8]] %[[#]] s_max %[[#SXA_SMAX]] %[[#SXB_SMAX]]
; CHECK: OpBitwiseAnd %[[#I8]] %[[#R_SMAX]] %[[#K15]]
define spir_kernel void @smax_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = call i4 @llvm.smax.i4(i4 %x, i4 %y)
  %z = sext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; abs i4: a negative operand is only negated if its sign bit is seen.
; CHECK: OpFunction
; CHECK: %[[#X_ABS:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL_ABS:]] = OpShiftLeftLogical %[[#I8]] %[[#X_ABS]] %[[#K4]]
; CHECK: %[[#SX_ABS:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_ABS]] %[[#K4]]
; CHECK: %[[#R_ABS:]] = OpExtInst %[[#I8]] %[[#]] s_abs %[[#SX_ABS]]
; CHECK: OpBitwiseAnd %[[#I8]] %[[#R_ABS]] %[[#K15]]
define spir_kernel void @abs_i4(i4 %x, ptr addrspace(1) %out) {
  %r = call i4 @llvm.abs.i4(i4 %x, i1 false)
  %z = zext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; scmp i4: signed three-way compare with a legal result type.
; CHECK: OpFunction
; CHECK: %[[#X_SCMP:]] = OpFunctionParameter
; CHECK: %[[#Y_SCMP:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLA_SCMP:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SCMP]] %[[#K4]]
; CHECK: %[[#SXA_SCMP:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA_SCMP]] %[[#K4]]
; CHECK: %[[#SHLB_SCMP:]] = OpShiftLeftLogical %[[#I8]] %[[#Y_SCMP]] %[[#K4]]
; CHECK: %[[#SXB_SCMP:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB_SCMP]] %[[#K4]]
; CHECK: OpSLessThan %[[#]] %[[#SXA_SCMP]] %[[#SXB_SCMP]]
define spir_kernel void @scmp_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = call i8 @llvm.scmp.i8.i4(i4 %x, i4 %y)
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; scmp i32 with an i4 result: only the result is narrow, so it is masked but the
; operands are not sign extended.
; CHECK: OpFunction
; CHECK: %[[#X_SCMP_RES:]] = OpFunctionParameter
; CHECK: %[[#Y_SCMP_RES:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#LT_SCMP_RES:]] = OpSLessThan %[[#]] %[[#X_SCMP_RES]] %[[#Y_SCMP_RES]]
; CHECK: %[[#R_SCMP_RES:]] = OpSelect %[[#I8]] %[[#LT_SCMP_RES]]
; CHECK: OpBitwiseAnd %[[#I8]] %[[#R_SCMP_RES]] %[[#K15]]
define spir_kernel void @scmp_i4_result(i32 %x, i32 %y, ptr addrspace(1) %out) {
  %r = call i4 @llvm.scmp.i4.i32(i32 %x, i32 %y)
  %z = zext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; srem i4: signed remainder.
; CHECK: OpFunction
; CHECK: %[[#X5:]] = OpFunctionParameter
; CHECK: %[[#Y5:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLA5:]] = OpShiftLeftLogical %[[#I8]] %[[#X5]] %[[#K4]]
; CHECK: %[[#SXA5:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA5]] %[[#K4]]
; CHECK: %[[#SHLB5:]] = OpShiftLeftLogical %[[#I8]] %[[#Y5]] %[[#K4]]
; CHECK: %[[#SXB5:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB5]] %[[#K4]]
; CHECK: OpSRem %[[#I8]] %[[#SXA5]] %[[#SXB5]]
define spir_kernel void @srem_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = srem i4 %x, %y
  %z = sext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; A non-pow2 width that widens to a different legal size: i24 -> i32, k = 8.
; CHECK: OpFunction
; CHECK: %[[#X6:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL6:]] = OpShiftLeftLogical %[[#I32]] %[[#X6]] %[[#K8]]
; CHECK: %[[#SX6:]] = OpShiftRightArithmetic %[[#I32]] %[[#SHL6]] %[[#K8]]
; CHECK: OpSLessThan %[[#]] %[[#SX6]] %[[#]]
define spir_kernel void @icmp_slt_i24_zero(i24 %x, ptr addrspace(1) %out) {
  %c = icmp slt i24 %x, 0
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; sext i4 to i8
; CHECK: OpFunction
; CHECK: %[[#X7:]] = OpFunctionParameter
; CHECK: %[[#OUT7:]] = OpFunctionParameter
; CHECK: %[[#SHL7:]] = OpShiftLeftLogical %[[#I8]] %[[#X7]] %[[#K4]]
; CHECK: %[[#SX7:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL7]] %[[#K4]]
; CHECK: OpStore %[[#OUT7]] %[[#SX7]]
define spir_kernel void @sext_i4_to_i8(i4 %x, ptr addrspace(1) %out) {
  %r = sext i4 %x to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; sext i4 to i32
; CHECK: OpFunction
; CHECK: %[[#X8:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL8:]] = OpShiftLeftLogical %[[#I8]] %[[#X8]] %[[#K4]]
; CHECK: %[[#SX8:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL8]] %[[#K4]]
; CHECK: OpSConvert %[[#I32]] %[[#SX8]]
define spir_kernel void @sext_i4_to_i32(i4 %x, ptr addrspace(1) %out) {
  %r = sext i4 %x to i32
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; sext i4 to i6
; CHECK: OpFunction
; CHECK: %[[#X9:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL9:]] = OpShiftLeftLogical %[[#I8]] %[[#X9]] %[[#K4]]
; CHECK: %[[#SX9:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL9]] %[[#K4]]
; CHECK: %[[#AND9:]] = OpBitwiseAnd %[[#I8]] %[[#SX9]] %[[#K63]]
; CHECK: OpUConvert %[[#I32]] %[[#AND9]]
define spir_kernel void @sext_i4_to_i6(i4 %x, ptr addrspace(1) %out) {
  %a = sext i4 %x to i6
  %r = zext i6 %a to i32
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; sext i8 to i12
; CHECK: OpFunction
; CHECK: %[[#X10:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SX10:]] = OpSConvert %[[#I16]] %[[#X10]]
; CHECK: %[[#AND10:]] = OpBitwiseAnd %[[#I16]] %[[#SX10]] %[[#K4095]]
; CHECK: OpUConvert %[[#I32]] %[[#AND10]]
define spir_kernel void @sext_i8_to_i12_zext(i8 %x, ptr addrspace(1) %out) {
  %a = sext i8 %x to i12
  %r = zext i12 %a to i32
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; Same vreg on both operands of one instruction: only one sign-extension pair
; is emitted and both operand slots reference it.
; CHECK: OpFunction
; CHECK: %[[#X_SAME:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL_SAME:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SAME]] %[[#K4]]
; CHECK: %[[#SX_SAME:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_SAME]] %[[#K4]]
; CHECK-NOT: OpShiftRightArithmetic
; CHECK: OpSDiv %[[#I8]] %[[#SX_SAME]] %[[#SX_SAME]]
define spir_kernel void @sdiv_i4_same_operand(i4 %x, ptr addrspace(1) %out) {
  %r = sdiv i4 %x, %x
  %z = sext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; Same vreg feeding two separate sign-sensitive instructions: each instruction
; needs its own sign-extension since G_SEXT_INREG is not hoisted.
; CHECK: OpFunction
; CHECK: %[[#X_SHARED:]] = OpFunctionParameter
; CHECK: %[[#Y_SHARED:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHL_A:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SHARED]] %[[#K4]]
; CHECK: %[[#SXA:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_A]] %[[#K4]]
; CHECK: %[[#SHL_B:]] = OpShiftLeftLogical %[[#I8]] %[[#Y_SHARED]] %[[#K4]]
; CHECK: %[[#SXB:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_B]] %[[#K4]]
; CHECK: OpSDiv %[[#I8]] %[[#SXA]] %[[#SXB]]
; CHECK: %[[#SHL_A2:]] = OpShiftLeftLogical %[[#I8]] %[[#X_SHARED]] %[[#K4]]
; CHECK: %[[#SXA2:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_A2]] %[[#K4]]
; CHECK: %[[#SHL_B2:]] = OpShiftLeftLogical %[[#I8]] %[[#Y_SHARED]] %[[#K4]]
; CHECK: %[[#SXB2:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHL_B2]] %[[#K4]]
; CHECK: OpSRem %[[#I8]] %[[#SXA2]] %[[#SXB2]]
define spir_kernel void @sdiv_and_srem_i4_shared(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %q = sdiv i4 %x, %y
  %r = srem i4 %x, %y
  %s = add i4 %q, %r
  %z = sext i4 %s to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; trunc i64 to i24 feeding icmp slt: the i24 value is widened to i32 and must
; be sign-extended in the widened register before the signed compare.
; CHECK: OpFunction
; CHECK: %[[#A:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#T:]] = OpUConvert %[[#I32]] %[[#]]
; CHECK: %[[#SHL_T:]] = OpShiftLeftLogical %[[#I32]] %[[#T]] %[[#K8]]
; CHECK: %[[#SX_T:]] = OpShiftRightArithmetic %[[#I32]] %[[#SHL_T]] %[[#K8]]
; CHECK: OpSLessThan %[[#]] %[[#SX_T]] %[[#]]
define spir_kernel void @trunc_i24_icmp_slt(i64 %a, ptr addrspace(1) %out) {
  %t = trunc i64 %a to i24
  %c = icmp slt i24 %t, 0
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; trunc i8 to i4 feeding icmp slt: source and destination widen to the same
; legal width (i8), so the G_TRUNC handler replaces the destination with the
; masking G_AND. The sign-sensitive width record must survive that replacement
; so the widened i8 compare still gets its shl/ashr sign extension.
; CHECK: OpFunction
; CHECK: %[[#XT8:]] = OpFunctionParameter
; CHECK: %[[#YT8:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK-DAG: %[[#ANDA_T8:]] = OpBitwiseAnd %[[#I8]] %[[#XT8]] %[[#]]
; CHECK-DAG: %[[#ANDB_T8:]] = OpBitwiseAnd %[[#I8]] %[[#YT8]] %[[#]]
; CHECK: %[[#SHLA_T8:]] = OpShiftLeftLogical %[[#I8]] %[[#ANDA_T8]] %[[#K4]]
; CHECK: %[[#SXA_T8:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLA_T8]] %[[#K4]]
; CHECK: %[[#SHLB_T8:]] = OpShiftLeftLogical %[[#I8]] %[[#ANDB_T8]] %[[#K4]]
; CHECK: %[[#SXB_T8:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLB_T8]] %[[#K4]]
; CHECK: OpSLessThan %[[#]] %[[#SXA_T8]] %[[#SXB_T8]]
define spir_kernel void @trunc_i8_to_i4_icmp_slt(i8 %a, i8 %b, ptr addrspace(1) %out) {
  %at = trunc i8 %a to i4
  %bt = trunc i8 %b to i4
  %c = icmp slt i4 %at, %bt
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; CHECK: OpFunction
; CHECK: %[[#GA:]] = OpLoad %[[#I32]]
; CHECK: %[[#GB:]] = OpLoad %[[#I32]]
; CHECK: %[[#SHLA8:]] = OpShiftLeftLogical %[[#I32]] %[[#GA]] %[[#K8]]
; CHECK: %[[#SXA8:]] = OpShiftRightArithmetic %[[#I32]] %[[#SHLA8]] %[[#K8]]
; CHECK: %[[#SHLB8:]] = OpShiftLeftLogical %[[#I32]] %[[#GB]] %[[#K8]]
; CHECK: %[[#SXB8:]] = OpShiftRightArithmetic %[[#I32]] %[[#SHLB8]] %[[#K8]]
; CHECK: OpSDiv %[[#I32]] %[[#SXA8]] %[[#SXB8]]
@ga = global i24 0
@gb = global i24 0
@out24 = global i24 0
define spir_kernel void @sdiv_i24_from_globals() {
  %a = load i24, ptr @ga
  %b = load i24, ptr @gb
  %r = sdiv i24 %a, %b
  store i24 %r, ptr @out24
  ret void
}

; ----------------------------------------------------------------------------
; sitofp has a single value operand, so the def must not be mistaken for one.
; CHECK: OpFunction
; CHECK: %[[#XF:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK: %[[#SHLF:]] = OpShiftLeftLogical %[[#I8]] %[[#XF]] %[[#K4]]
; CHECK: %[[#SXF:]] = OpShiftRightArithmetic %[[#I8]] %[[#SHLF]] %[[#K4]]
; CHECK: OpConvertSToF %[[#]] %[[#SXF]]
define spir_kernel void @sitofp_i4(i4 %x, ptr addrspace(1) %out) {
  %r = sitofp i4 %x to float
  store float %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; Negative test: uitofp must NOT emit sign-extension shifts.
; CHECK: OpFunction
; CHECK-NOT: OpShiftRightArithmetic
; CHECK: OpConvertUToF
define spir_kernel void @uitofp_i4(i4 %x, ptr addrspace(1) %out) {
  %r = uitofp i4 %x to float
  store float %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; Negative test: unsigned compare must NOT emit sign-extension shifts.
; CHECK: OpFunction
; CHECK: %[[#X7:]] = OpFunctionParameter
; CHECK: OpFunctionParameter
; CHECK-NOT: OpShiftRightArithmetic
; CHECK: OpULessThan %[[#]] %[[#X7]] %[[#]]
define spir_kernel void @icmp_ult_i4_one(i4 %x, ptr addrspace(1) %out) {
  %c = icmp ult i4 %x, 1
  %r = sext i1 %c to i8
  store i8 %r, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; Negative test: logical right shift must NOT emit sign-extension shifts.
; CHECK: OpFunction
; CHECK-NOT: OpShiftRightArithmetic
; CHECK: OpShiftRightLogical
define spir_kernel void @lshr_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = lshr i4 %x, %y
  %z = zext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; ----------------------------------------------------------------------------
; Negative test: unsigned minimum must NOT emit sign-extension shifts.
; CHECK: OpFunction
; CHECK-NOT: OpShiftRightArithmetic
; CHECK: OpExtInst %[[#I8]] %[[#]] u_min
define spir_kernel void @umin_i4(i4 %x, i4 %y, ptr addrspace(1) %out) {
  %r = call i4 @llvm.umin.i4(i4 %x, i4 %y)
  %z = zext i4 %r to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}
