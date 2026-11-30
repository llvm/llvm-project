; RUN: llc -mtriple=spirv64 -O0 < %s | FileCheck %s
; RUN: %if spirv-tools %{ llc -mtriple=spirv64 -O0 < %s -filetype=obj | spirv-val %}
; RUN: llc -mtriple=spirv64 -O0 --spirv-ext=+SPV_KHR_poison_freeze < %s | FileCheck %s --check-prefix=FREEZE
; RUN: %if spirv-tools %{ llc -mtriple=spirv64 -O0 --spirv-ext=+SPV_KHR_poison_freeze < %s -filetype=obj | spirv-val %}

; CHECK-DAG:  %[[#I64:]] = OpTypeInt 64 0
; CHECK-DAG:  %[[#BOOL:]] = OpTypeBool
; CHECK-DAG:  %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG:  %[[#ONE64:]] = OpConstant %[[#I64]] 1
; CHECK-DAG:  %[[#ONE32:]] = OpConstant %[[#I32]] 1
; CHECK-DAG:  %[[#FALSE:]] = OpConstantFalse %[[#BOOL]]
; CHECK-DAG:  %[[#MASKP:]] = OpUndef %[[#BOOL]]

; FREEZE-DAG: OpExtension "SPV_KHR_poison_freeze"
; FREEZE-DAG: %[[#FBOOL:]] = OpTypeBool
; FREEZE-DAG: %[[#FI32:]] = OpTypeInt 32 0
; FREEZE-DAG: %[[#FONE32:]] = OpConstant %[[#FI32]] 1
; FREEZE-DAG: %[[#POISON:]] = OpPoisonKHR %[[#FBOOL]]

; CHECK:      OpFunction
; CHECK-NEXT: %[[#P32:]] = OpFunctionParameter
; CHECK-NEXT: %[[#P64:]] = OpFunctionParameter
; CHECK-NEXT: %[[#A32:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#B32:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#A64:]] = OpFunctionParameter %[[#I64]]
; CHECK-NEXT: %[[#B64:]] = OpFunctionParameter %[[#I64]]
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
; CHECK:      %[[#D5:]] = OpSelect %[[#I64]] %[[#M]] %[[#B64]] %[[#ONE64]]
; CHECK-NEXT: %[[#]] = OpUDiv %[[#I64]] %[[#A64]] %[[#D5]]
; CHECK-NEXT: %[[#D6:]] = OpSelect %[[#I64]] %[[#M]] %[[#B64]] %[[#ONE64]]
; CHECK-NEXT: %[[#]] = OpSDiv %[[#I64]] %[[#A64]] %[[#D6]]
; CHECK-NEXT: %[[#D7:]] = OpSelect %[[#I64]] %[[#M]] %[[#B64]] %[[#ONE64]]
; CHECK-NEXT: %[[#]] = OpUMod %[[#I64]] %[[#A64]] %[[#D7]]
; CHECK-NEXT: %[[#D8:]] = OpSelect %[[#I64]] %[[#M]] %[[#B64]] %[[#ONE64]]
; CHECK-NEXT: %[[#]] = OpSRem %[[#I64]] %[[#A64]] %[[#D8]]
; CHECK:      OpFunctionEnd

; FREEZE:      OpFunction
; FREEZE:      %[[#FM:]] = OpFunctionParameter %[[#FBOOL]]
; FREEZE-NEXT: OpLabel
; FREEZE-NEXT: %[[#FRZ1:]] = OpFreezeKHR %[[#FBOOL]] %[[#FM]]
; FREEZE-NEXT: %[[#]] = OpSelect %[[#FI32]] %[[#FRZ1]]
; FREEZE:      OpFunctionEnd

; Without SPV_KHR_poison_freeze, SPIRVInstructionSelector lowers G_FREEZE to a
; plain copy, turning a constant poison mask into OpUndef. Unlike LLVM poison,
; SPIR-V OpUndef yields an arbitrary boolean bit-pattern rather than poison, so
; its single use in OpSelect chooses either the runtime divisor or 1 without
; introducing division-by-zero UB when the runtime divisor is non-zero.
; CHECK:      OpFunction
; CHECK-NEXT: %[[#PB:]] = OpFunctionParameter
; CHECK-NEXT: %[[#P32B:]] = OpFunctionParameter
; CHECK-NEXT: %[[#A1:]] = OpFunctionParameter %[[#BOOL]]
; CHECK-NEXT: %[[#B1:]] = OpFunctionParameter %[[#BOOL]]
; CHECK-NEXT: %[[#M1:]] = OpFunctionParameter %[[#BOOL]]
; CHECK-NEXT: %[[#A32B:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#B32B:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: OpLabel
; CHECK-NEXT: OpStore %[[#PB]] %[[#A1]]
; CHECK-NEXT: OpStore %[[#PB]] %[[#FALSE]]
; CHECK-NEXT: OpStore %[[#PB]] %[[#FALSE]]
; CHECK-NEXT: OpStore %[[#PB]] %[[#FALSE]]
; CHECK-NEXT: %[[#DP:]] = OpSelect %[[#I32]] %[[#MASKP]] %[[#B32B]] %[[#ONE32]]
; CHECK-NEXT: %[[#RP:]] = OpSDiv %[[#I32]] %[[#A32B]] %[[#DP]]
; CHECK-NEXT: OpStore %[[#P32B]] %[[#RP]]
; CHECK-NEXT: %[[#OVF:]] = OpIAdd %[[#I32]] %[[#A32B]] %[[#ONE32]]
; CHECK-NEXT: %[[#CM:]] = OpSLessThan %[[#BOOL]] %[[#OVF]]
; CHECK-NEXT: %[[#DC:]] = OpSelect %[[#I32]] %[[#CM]] %[[#B32B]] %[[#ONE32]]
; CHECK-NEXT: %[[#RC:]] = OpUDiv %[[#I32]] %[[#A32B]] %[[#DC]]
; CHECK-NEXT: OpStore %[[#P32B]] %[[#RC]]
; CHECK-NEXT: OpReturn
; CHECK-NEXT: OpFunctionEnd

; FREEZE:      OpFunction
; FREEZE:      %[[#FA32:]] = OpFunctionParameter %[[#FI32]]
; FREEZE-NEXT: %[[#FB32:]] = OpFunctionParameter %[[#FI32]]
; FREEZE-NEXT: OpLabel
; FREEZE:      %[[#FRZP:]] = OpFreezeKHR %[[#FBOOL]] %[[#POISON]]
; FREEZE-NEXT: %[[#FSEL:]] = OpSelect %[[#FI32]] %[[#FRZP]] %[[#FB32]] %[[#FONE32]]
; FREEZE-NEXT: %[[#]] = OpSDiv %[[#FI32]] %[[#FA32]] %[[#FSEL]]
; FREEZE:      %[[#FOVF:]] = OpIAdd %[[#FI32]] %[[#FA32]] %[[#FONE32]]
; FREEZE-NEXT: %[[#FCM:]] = OpSLessThan %[[#FBOOL]] %[[#FOVF]]
; FREEZE-NEXT: %[[#FFRZC:]] = OpFreezeKHR %[[#FBOOL]] %[[#FCM]]
; FREEZE-NEXT: %[[#FSELC:]] = OpSelect %[[#FI32]] %[[#FFRZC]] %[[#FB32]] %[[#FONE32]]
; FREEZE-NEXT: %[[#]] = OpUDiv %[[#FI32]] %[[#FA32]] %[[#FSELC]]
; FREEZE:      OpFunctionEnd

; CHECK:      OpFunction
; CHECK:      OpIAddCarry
; CHECK:      %[[#MDEF_SEL:]] = OpSelect %[[#I32]] %[[#]] %[[#]] %[[#ONE32]]
; CHECK-NEXT: %[[#]] = OpUDiv %[[#I32]] %[[#]] %[[#MDEF_SEL]]
; CHECK:      OpFunctionEnd

; FREEZE:      OpFunction
; FREEZE:      OpIAddCarry
; FREEZE:      %[[#FMDEF_FRZ:]] = OpFreezeKHR %[[#FBOOL]]
; FREEZE-NEXT: %[[#FMDEF_SEL:]] = OpSelect %[[#FI32]] %[[#FMDEF_FRZ]] %[[#]] %[[#FONE32]]
; FREEZE-NEXT: %[[#]] = OpUDiv %[[#FI32]] %[[#]] %[[#FMDEF_SEL]]
; FREEZE:      OpFunctionEnd

define void @masked_divrem(ptr %p32, ptr %p64, i32 %a32, i32 %b32, i64 %a64, i64 %b64, i1 %m) {
  %r0 = call i32 @llvm.masked.udiv.i32(i32 %a32, i32 %b32, i1 %m)
  %r1 = call i32 @llvm.masked.sdiv.i32(i32 %a32, i32 %b32, i1 %m)
  %r2 = call i32 @llvm.masked.urem.i32(i32 %a32, i32 %b32, i1 %m)
  %r3 = call i32 @llvm.masked.srem.i32(i32 %a32, i32 %b32, i1 %m)
  store i32 %r0, ptr %p32
  store i32 %r1, ptr %p32
  store i32 %r2, ptr %p32
  store i32 %r3, ptr %p32
  %r4 = call i64 @llvm.masked.udiv.i64(i64 %a64, i64 %b64, i1 %m)
  %r5 = call i64 @llvm.masked.sdiv.i64(i64 %a64, i64 %b64, i1 %m)
  %r6 = call i64 @llvm.masked.urem.i64(i64 %a64, i64 %b64, i1 %m)
  %r7 = call i64 @llvm.masked.srem.i64(i64 %a64, i64 %b64, i1 %m)
  store i64 %r4, ptr %p64
  store i64 %r5, ptr %p64
  store i64 %r6, ptr %p64
  store i64 %r7, ptr %p64
  ret void
}

define void @masked_i1_and_poison(ptr %pb, ptr %p32, i1 %a1, i1 %b1, i1 %m, i32 %a32, i32 %b32) {
  %u1 = call i1 @llvm.masked.udiv.i1(i1 %a1, i1 %b1, i1 %m)
  %ur1 = call i1 @llvm.masked.urem.i1(i1 %a1, i1 %b1, i1 %m)
  %s1 = call i1 @llvm.masked.sdiv.i1(i1 %a1, i1 %b1, i1 %m)
  %sr1 = call i1 @llvm.masked.srem.i1(i1 %a1, i1 %b1, i1 %m)
  store i1 %u1, ptr %pb
  store i1 %ur1, ptr %pb
  store i1 %s1, ptr %pb
  store i1 %sr1, ptr %pb
  %mp = call i32 @llvm.masked.sdiv.i32(i32 %a32, i32 %b32, i1 poison)
  store i32 %mp, ptr %p32
  %ovf = add nsw i32 %a32, 1
  %cm = icmp slt i32 %ovf, 0
  %mc = call i32 @llvm.masked.udiv.i32(i32 %a32, i32 %b32, i1 %cm)
  store i32 %mc, ptr %p32
  ret void
}

define void @masked_multidef_operands(ptr %p32, i32 %a, i32 %x, i32 %y, float %f) {
  %uo = call { i32, i1 } @llvm.uadd.with.overflow.i32(i32 %x, i32 %y)
  %m = extractvalue { i32, i1 } %uo, 1
  %fx = call { float, i32 } @llvm.frexp.f32.i32(float %f)
  %exp = extractvalue { float, i32 } %fx, 1
  %r = call i32 @llvm.masked.udiv.i32(i32 %a, i32 %exp, i1 %m)
  store i32 %r, ptr %p32
  ret void
}
