; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-SPIRV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-SPIRV-DAG: %[[#TypeInt32:]] = OpTypeInt 32 0
; CHECK-SPIRV-DAG: %[[#TypeInt16:]] = OpTypeInt 16 0
; CHECK-SPIRV-DAG: %[[#TypeInt64:]] = OpTypeInt 64 0
; CHECK-SPIRV-DAG: %[[#TypeVec8Int32:]] = OpTypeVector %[[#TypeInt32]] 8

; CHECK-SPIRV: OpFunction %[[#TypeInt32]]
; CHECK-SPIRV: %[[#Val:]] = OpLoad %[[#TypeInt16]]
; CHECK-SPIRV: %[[#Shl:]] = OpShiftLeftLogical %[[#TypeInt16]] %[[#Val]]
; CHECK-SPIRV: %[[#Shr:]] = OpShiftRightLogical %[[#TypeInt16]] %[[#Val]]
; CHECK-SPIRV: %[[#Res:]] = OpBitwiseOr %[[#TypeInt16]] %[[#Shl]] %[[#Shr]]
; CHECK-SPIRV: OpStore %[[#]] %[[#Res]]

; CHECK-SPIRV: %[[#Val:]] = OpLoad %[[#TypeInt32]]
; CHECK-SPIRV-COUNT-2: OpShiftLeftLogical %[[#TypeInt32]] %[[#Val]]
; CHECK-SPIRV-COUNT-2: OpShiftRightLogical %[[#TypeInt32]] %[[#Val]]
; CHECK-SPIRV-COUNT-2: OpBitwiseAnd %[[#TypeInt32]]
; CHECK-SPIRV-COUNT-2: OpBitwiseOr %[[#TypeInt32]]
; CHECK-SPIRV: %[[#Res:]] = OpBitwiseOr %[[#TypeInt32]]
; CHECK-SPIRV: OpStore %[[#]] %[[#Res]]

; CHECK-SPIRV: %[[#Val:]] = OpLoad %[[#TypeInt64]]
; CHECK-SPIRV-COUNT-4: OpShiftLeftLogical %[[#TypeInt64]] %[[#Val]]
; CHECK-SPIRV-COUNT-4: OpShiftRightLogical %[[#TypeInt64]] %[[#Val]]
; CHECK-SPIRV-COUNT-6: OpBitwiseAnd %[[#TypeInt64]]
; CHECK-SPIRV-COUNT-6: OpBitwiseOr %[[#TypeInt64]]
; CHECK-SPIRV: %[[#Res:]] = OpBitwiseOr %[[#TypeInt64]]
; CHECK-SPIRV: OpStore %[[#]] %[[#Res]]
; CHECK-SPIRV: OpFunctionEnd

define dso_local i32 @main() {
entry:
  %retval = alloca i32, align 4
  %a = alloca i16, align 2
  %b = alloca i16, align 2
  %h = alloca i16, align 2
  %i = alloca i16, align 2
  %c = alloca i32, align 4
  %d = alloca i32, align 4
  %e = alloca i64, align 8
  %f = alloca i64, align 8
  store i32 0, ptr %retval, align 4
  store i16 258, ptr %a, align 2
  %0 = load i16, ptr %a, align 2
  %1 = call i16 @llvm.bswap.i16(i16 %0)
  store i16 %1, ptr %b, align 2
  store i16 234, ptr %h, align 2
  %2 = load i16, ptr %h, align 2
  %3 = call i16 @llvm.bswap.i16(i16 %2)
  store i16 %3, ptr %i, align 2
  store i32 566, ptr %c, align 4
  %4 = load i32, ptr %c, align 4
  %5 = call i32 @llvm.bswap.i32(i32 %4)
  store i32 %5, ptr %d, align 4
  store i64 12587, ptr %e, align 8
  %6 = load i64, ptr %e, align 8
  %7 = call i64 @llvm.bswap.i64(i64 %6)
  store i64 %7, ptr %f, align 8
  ret i32 0
}

;; The vector length is not valid in SPIR-V and has to be legalized.
; CHECK-SPIRV: OpFunction
; CHECK-SPIRV-COUNT-2: OpShiftLeftLogical %[[#TypeVec8Int32]]
; CHECK-SPIRV-COUNT-2: OpShiftRightLogical %[[#TypeVec8Int32]]
; CHECK-SPIRV-COUNT-2: OpBitwiseAnd %[[#TypeVec8Int32]]
; CHECK-SPIRV-COUNT-3: OpBitwiseOr %[[#TypeVec8Int32]]
define void @test_v6i32(ptr addrspace(1) %p) {
  %x = load <6 x i32>, ptr addrspace(1) %p
  %r = call <6 x i32> @llvm.bswap.v6i32(<6 x i32> %x)
  store <6 x i32> %r, ptr addrspace(1) %p
  ret void
}

declare i16 @llvm.bswap.i16(i16)

declare i32 @llvm.bswap.i32(i32)

declare i64 @llvm.bswap.i64(i64)

declare <6 x i32> @llvm.bswap.v6i32(<6 x i32>)
