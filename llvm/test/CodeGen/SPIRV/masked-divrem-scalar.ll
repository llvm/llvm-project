; RUN: llc -mtriple=spirv64 -O0 < %s | FileCheck %s
; RUN: %if spirv-tools %{ llc -mtriple=spirv64 -O0 < %s -filetype=obj | spirv-val %}
; RUN: llc -mtriple=spirv64 -O0 --spirv-ext=+SPV_KHR_poison_freeze < %s | FileCheck %s --check-prefix=FREEZE
; RUN: %if spirv-tools %{ llc -mtriple=spirv64 -O0 --spirv-ext=+SPV_KHR_poison_freeze < %s -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#BOOL:]] = OpTypeBool
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#ONE32:]] = OpConstant %[[#I32]] 1
; CHECK-DAG: %[[#FALSE:]] = OpConstantFalse %[[#BOOL]]

; FREEZE-DAG: OpExtension "SPV_KHR_poison_freeze"
; FREEZE-DAG: %[[#FBOOL:]] = OpTypeBool
; FREEZE-DAG: %[[#FI32:]] = OpTypeInt 32 0
; FREEZE-DAG: %[[#FONE32:]] = OpConstant %[[#FI32]] 1

; CHECK:      OpFunction
; CHECK-NEXT: %[[#P32:]] = OpFunctionParameter
; CHECK-NEXT: %[[#A32:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#B32:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#M:]] = OpFunctionParameter %[[#BOOL]]
; CHECK-NEXT: OpLabel
; CHECK-NEXT: %[[#D1:]] = OpSelect %[[#I32]] %[[#M]] %[[#B32]] %[[#ONE32]]
; CHECK-NEXT: %[[#]] = OpUDiv %[[#I32]] %[[#A32]] %[[#D1]]
; CHECK-NEXT: %[[#D2:]] = OpSelect %[[#I32]] %[[#M]] %[[#B32]] %[[#ONE32]]
; CHECK-NEXT: %[[#]] = OpSDiv %[[#I32]] %[[#A32]] %[[#D2]]
; CHECK-NEXT: %[[#D3:]] = OpSelect %[[#I32]] %[[#M]] %[[#B32]] %[[#ONE32]]
; CHECK-NEXT: %[[#]] = OpUMod %[[#I32]] %[[#A32]] %[[#D3]]
; CHECK-NEXT: %[[#D4:]] = OpSelect %[[#I32]] %[[#M]] %[[#B32]] %[[#ONE32]]
; CHECK-NEXT: %[[#]] = OpSRem %[[#I32]] %[[#A32]] %[[#D4]]
; CHECK:      OpFunctionEnd

; FREEZE:      OpFunction
; FREEZE:      %[[#FM:]] = OpFunctionParameter %[[#FBOOL]]
; FREEZE-NEXT: OpLabel
; FREEZE-NEXT: %[[#FRZ:]] = OpFreezeKHR %[[#FBOOL]] %[[#FM]]
; FREEZE-NEXT: %[[#]] = OpSelect %[[#FI32]] %[[#FRZ]]
; FREEZE:      OpFunctionEnd
define void @masked_divrem(ptr %p32, i32 %a32, i32 %b32, i1 %m) {
  %r0 = call i32 @llvm.masked.udiv.i32(i32 %a32, i32 %b32, i1 %m)
  %r1 = call i32 @llvm.masked.sdiv.i32(i32 %a32, i32 %b32, i1 %m)
  %r2 = call i32 @llvm.masked.urem.i32(i32 %a32, i32 %b32, i1 %m)
  %r3 = call i32 @llvm.masked.srem.i32(i32 %a32, i32 %b32, i1 %m)
  store i32 %r0, ptr %p32
  store i32 %r1, ptr %p32
  store i32 %r2, ptr %p32
  store i32 %r3, ptr %p32
  ret void
}

; CHECK:      OpFunction
; CHECK-NEXT: %[[#PB:]] = OpFunctionParameter
; CHECK-NEXT: %[[#A1:]] = OpFunctionParameter %[[#BOOL]]
; CHECK-NEXT: %[[#B1:]] = OpFunctionParameter %[[#BOOL]]
; CHECK-NEXT: %[[#M1:]] = OpFunctionParameter %[[#BOOL]]
; CHECK-NEXT: %[[#AN:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#BN:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: OpLabel
; CHECK-NEXT: OpStore %[[#PB]] %[[#A1]]
; CHECK-NEXT: OpStore %[[#PB]] %[[#FALSE]]
; CHECK-NEXT: %[[#DN:]] = OpSelect %[[#I32]] %[[#M1]] %[[#BN]] %[[#ONE32]]
; CHECK-NEXT: %[[#]] = OpUDiv %[[#I32]] %[[#AN]] %[[#DN]]
; CHECK:      OpFunctionEnd

; FREEZE:     OpFunction
; FREEZE-NOT: OpFreezeKHR
; FREEZE:     OpSelect %[[#FI32]] %[[#]] %[[#]] %[[#FONE32]]
; FREEZE:     OpFunctionEnd
define i32 @masked_i1_and_noundef(ptr %pb, i1 %a1, i1 %b1, i1 noundef %m, i32 %a, i32 %b) {
  %u1 = call i1 @llvm.masked.udiv.i1(i1 %a1, i1 %b1, i1 %m)
  %s1 = call i1 @llvm.masked.sdiv.i1(i1 %a1, i1 %b1, i1 %m)
  store i1 %u1, ptr %pb
  store i1 %s1, ptr %pb
  %r = call i32 @llvm.masked.udiv.i32(i32 %a, i32 %b, i1 %m)
  ret i32 %r
}
