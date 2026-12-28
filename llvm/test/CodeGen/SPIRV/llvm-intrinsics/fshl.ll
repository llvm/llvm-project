; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-SPIRV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-SPIRV-DAG: %[[#TYPE_INT_32:]] = OpTypeInt 32 0
; CHECK-SPIRV-DAG: %[[#TYPE_INT_16:]] = OpTypeInt 16 0
; CHECK-SPIRV-DAG: %[[#TYPE_VEC_INT_16:]] = OpTypeVector %[[#TYPE_INT_16]] 2
; CHECK-SPIRV-DAG: %[[#TYPE_VEC_INT_32:]] = OpTypeVector %[[#TYPE_INT_32]] 8
; CHECK-SPIRV-DAG: %[[#CONST_8_32:]] = OpConstant %[[#TYPE_INT_32]] 8
; CHECK-SPIRV-DAG: %[[#CONST_24_32:]] = OpConstant %[[#TYPE_INT_32]] 24
; CHECK-SPIRV-DAG: %[[#CONST_8_16:]] = OpConstant %[[#TYPE_INT_16]] 8
; CHECK-SPIRV-DAG: %[[#CONST_8_VEC_16:]] = OpConstantComposite %[[#TYPE_VEC_INT_16]] %[[#CONST_8_16]] %[[#CONST_8_16]]

; CHECK-SPIRV: OpFunction %[[#TYPE_INT_32]]
; CHECK-SPIRV: %[[#X:]] = OpFunctionParameter %[[#TYPE_INT_32]]
; CHECK-SPIRV: %[[#Y:]] = OpFunctionParameter %[[#TYPE_INT_32]]
define spir_func i32 @Test_i32(i32 %x, i32 %y) local_unnamed_addr {
entry:
  ; CHECK-SPIRV: %[[#HI_X_Y:]] = OpShiftLeftLogical %[[#TYPE_INT_32]] %[[#X]] %[[#CONST_8_32]]
  ; CHECK-SPIRV: %[[#LO_X_Y:]] = OpShiftRightLogical %[[#TYPE_INT_32]] %[[#Y]] %[[#CONST_24_32]]
  ; CHECK-SPIRV: %[[#RES_X_Y:]] = OpBitwiseOr %[[#TYPE_INT_32]] %[[#HI_X_Y]] %[[#LO_X_Y]]
  %0 = call i32 @llvm.fshl.i32(i32 %x, i32 %y, i32 8)
  ; CHECK-SPIRV: %[[#HI_Y_X:]] = OpShiftLeftLogical %[[#TYPE_INT_32]] %[[#Y]] %[[#CONST_8_32]]
  ; CHECK-SPIRV: %[[#LO_Y_X:]] = OpShiftRightLogical %[[#TYPE_INT_32]] %[[#X]] %[[#CONST_24_32]]
  ; CHECK-SPIRV: %[[#RES_Y_X:]] = OpBitwiseOr %[[#TYPE_INT_32]] %[[#HI_Y_X]] %[[#LO_Y_X]]
  %1 = call i32 @llvm.fshl.i32(i32 %y, i32 %x, i32 8)
  ; CHECK-SPIRV: %[[#ADD_32:]] = OpIAdd %[[#TYPE_INT_32]] %[[#RES_X_Y]] %[[#RES_Y_X]]
  %sum = add i32 %0, %1
  ; CHECK-SPIRV: OpReturnValue %[[#ADD_32]]
  ret i32 %sum
}

; CHECK-SPIRV: OpFunction %[[#TYPE_INT_16]]
; CHECK-SPIRV: %[[#X:]] = OpFunctionParameter %[[#TYPE_INT_16]]
; CHECK-SPIRV: %[[#Y:]] = OpFunctionParameter %[[#TYPE_INT_16]]
define spir_func i16 @Test_i16(i16 %x, i16 %y) local_unnamed_addr {
entry:
  ; CHECK-SPIRV: %[[#HI:]] = OpShiftLeftLogical %[[#TYPE_INT_16]] %[[#X]] %[[#CONST_8_16]]
  ; CHECK-SPIRV: %[[#LO:]] = OpShiftRightLogical %[[#TYPE_INT_16]] %[[#Y]] %[[#CONST_8_16]]
  ; CHECK-SPIRV: %[[#RES:]] = OpBitwiseOr %[[#TYPE_INT_16]] %[[#HI]] %[[#LO]]
  %0 = call i16 @llvm.fshl.i16(i16 %x, i16 %y, i16 8)
  ; CHECK-SPIRV: OpReturnValue %[[#RES]]
  ret i16 %0
}

; CHECK-SPIRV: OpFunction %[[#TYPE_VEC_INT_16]]
; CHECK-SPIRV: %[[#X:]] = OpFunctionParameter %[[#TYPE_VEC_INT_16]]
; CHECK-SPIRV: %[[#Y:]] = OpFunctionParameter %[[#TYPE_VEC_INT_16]]
define spir_func <2 x i16> @Test_v2i16(<2 x i16> %x, <2 x i16> %y) local_unnamed_addr {
entry:
  ; CHECK-SPIRV: %[[#HI:]] = OpShiftLeftLogical %[[#TYPE_VEC_INT_16]] %[[#X]] %[[#CONST_8_VEC_16]]
  ; CHECK-SPIRV: %[[#LO:]] = OpShiftRightLogical %[[#TYPE_VEC_INT_16]] %[[#Y]] %[[#CONST_8_VEC_16]]
  ; CHECK-SPIRV: %[[#RES:]] = OpBitwiseOr %[[#TYPE_VEC_INT_16]] %[[#HI]] %[[#LO]]
  %0 = call <2 x i16> @llvm.fshl.v2i16(<2 x i16> %x, <2 x i16> %y, <2 x i16> <i16 8, i16 8>)
  ; CHECK-SPIRV: OpReturnValue %[[#RES]]
  ret <2 x i16> %0
}

;; The vector length is not valid in SPIR-V and has to be legalized.
define spir_func void @Test_v6i32(ptr addrspace(1) %p, ptr addrspace(1) %q, ptr addrspace(1) %r) {
entry:
  %x = load <6 x i32>, ptr addrspace(1) %p
  %y = load <6 x i32>, ptr addrspace(1) %q
  %z = load <6 x i32>, ptr addrspace(1) %r
  ; CHECK-SPIRV: %[[#AMT:]] = OpBitwiseAnd %[[#TYPE_VEC_INT_32]]
  ; CHECK-SPIRV: %[[#LO:]] = OpShiftRightLogical %[[#TYPE_VEC_INT_32]]
  ; CHECK-SPIRV: %[[#SUB:]] = OpISub %[[#TYPE_VEC_INT_32]] %[[#]] %[[#AMT]]
  ; CHECK-SPIRV: %[[#HI_SHIFT:]] = OpShiftLeftLogical %[[#TYPE_VEC_INT_32]] %[[#]] %[[#AMT]]
  ; CHECK-SPIRV: %[[#LO_SHIFT:]] = OpShiftRightLogical %[[#TYPE_VEC_INT_32]] %[[#LO]] %[[#SUB]]
  ; CHECK-SPIRV: OpBitwiseOr %[[#TYPE_VEC_INT_32]] %[[#HI_SHIFT]] %[[#LO_SHIFT]]
  %0 = call <6 x i32> @llvm.fshl.v6i32(<6 x i32> %x, <6 x i32> %y, <6 x i32> %z)
  store <6 x i32> %0, ptr addrspace(1) %p
  ret void
}

declare i32 @llvm.fshl.i32(i32, i32, i32)

declare i16 @llvm.fshl.i16(i16, i16, i16)

declare <2 x i16> @llvm.fshl.v2i16(<2 x i16>, <2 x i16>, <2 x i16>)

declare <6 x i32> @llvm.fshl.v6i32(<6 x i32>, <6 x i32>, <6 x i32>)
