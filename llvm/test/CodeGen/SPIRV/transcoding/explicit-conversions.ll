; RUN: llc -O0 -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-SPIRV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}

;; The folded same-type conversions below must not leave a decoration behind.
; CHECK-SPIRV-COUNT-3: OpDecorate {{.*}} FPRoundingMode
; CHECK-SPIRV-NOT: FPRoundingMode
; CHECK-SPIRV: OpDecorate %[[#Rte:]] FPRoundingMode RTE
; CHECK-SPIRV-NEXT: OpDecorate %[[#Sat:]] SaturatedConversion
; CHECK-SPIRV-NOT: FPRoundingMode

; CHECK-SPIRV: OpSatConvertSToU

;; kernel void testSToU(global int2 *a, global uchar2 *res) {
;;   res[0] = convert_uchar2_sat(*a);
;; }

define dso_local spir_kernel void @testSToU(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load <2 x i32>, ptr addrspace(1) %a, align 8
  %call = call spir_func <2 x i8> @_Z18convert_uchar2_satDv2_i(<2 x i32> noundef %0)
  store <2 x i8> %call, ptr addrspace(1) %res, align 2
  ret void
}

declare spir_func <2 x i8> @_Z18convert_uchar2_satDv2_i(<2 x i32> noundef) local_unnamed_addr

; CHECK-SPIRV: OpSatConvertUToS

;; kernel void testUToS(global uint2 *a, global char2 *res) {
;;   res[0] = convert_char2_sat(*a);
;; }

define dso_local spir_kernel void @testUToS(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load <2 x i32>, ptr addrspace(1) %a, align 8
  %call = call spir_func <2 x i8> @_Z17convert_char2_satDv2_j(<2 x i32> noundef %0)
  store <2 x i8> %call, ptr addrspace(1) %res, align 2
  ret void
}

declare spir_func <2 x i8> @_Z17convert_char2_satDv2_j(<2 x i32> noundef) local_unnamed_addr

; CHECK-SPIRV: OpConvertUToF

;; kernel void testUToF(global uint2 *a, global float2 *res) {
;;   res[0] = convert_float2_rtz(*a);
;; }

define dso_local spir_kernel void @testUToF(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load <2 x i32>, ptr addrspace(1) %a, align 8
  %call = call spir_func <2 x float> @_Z18convert_float2_rtzDv2_j(<2 x i32> noundef %0)
  store <2 x float> %call, ptr addrspace(1) %res, align 8
  ret void
}

declare spir_func <2 x float> @_Z18convert_float2_rtzDv2_j(<2 x i32> noundef) local_unnamed_addr

; CHECK-SPIRV: OpConvertFToU

;; kernel void testFToUSat(global float2 *a, global uint2 *res) {
;;   res[0] = convert_uint2_sat_rtn(*a);
;; }

define dso_local spir_kernel void @testFToUSat(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load <2 x float>, ptr addrspace(1) %a, align 8
  %call = call spir_func <2 x i32> @_Z21convert_uint2_sat_rtnDv2_f(<2 x float> noundef %0)
  store <2 x i32> %call, ptr addrspace(1) %res, align 8
  ret void
}

declare spir_func <2 x i32> @_Z21convert_uint2_sat_rtnDv2_f(<2 x float> noundef) local_unnamed_addr

; CHECK-SPIRV: OpSatConvertSToU

;; kernel void testUToUSat(global uchar *a, global uint *res) {
;;   res[0] = convert_uint_sat(*a);
;; }

define dso_local spir_kernel void @testUToUSat(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load i8, ptr addrspace(1) %a, align 1
  %call = call spir_func i32 @_Z16convert_uint_sath(i8 noundef zeroext %0)
  store i32 %call, ptr addrspace(1) %res, align 4
  ret void
}

declare spir_func i32 @_Z16convert_uint_sath(i8 noundef zeroext) local_unnamed_addr

; CHECK-SPIRV: OpSatConvertSToU

;; kernel void testUToUSat1(global uint *a, global uchar *res) {
;;   res[0] = convert_uchar_sat(*a);
;; }

define dso_local spir_kernel void @testUToUSat1(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load i32, ptr addrspace(1) %a, align 4
  %call = call spir_func zeroext i8 @_Z17convert_uchar_satj(i32 noundef %0)
  store i8 %call, ptr addrspace(1) %res, align 1
  ret void
}

declare spir_func zeroext i8 @_Z17convert_uchar_satj(i32 noundef) local_unnamed_addr

; CHECK-SPIRV: OpConvertFToU

;; kernel void testFToU(global float3 *a, global uint3 *res) {
;;   res[0] = convert_uint3_rtp(*a);
;; }

define dso_local spir_kernel void @testFToU(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %castToVec4 = bitcast ptr addrspace(1) %a to ptr addrspace(1)
  %loadVec4 = load <4 x float>, ptr addrspace(1) %castToVec4, align 16
  %extractVec = shufflevector <4 x float> %loadVec4, <4 x float> poison, <3 x i32> <i32 0, i32 1, i32 2>
  %call = call spir_func <3 x i32> @_Z17convert_uint3_rtpDv3_f(<3 x float> noundef %extractVec)
  %extractVec1 = shufflevector <3 x i32> %call, <3 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 undef>
  %storetmp = bitcast ptr addrspace(1) %res to ptr addrspace(1)
  store <4 x i32> %extractVec1, ptr addrspace(1) %storetmp, align 16
  ret void
}

declare spir_func <3 x i32> @_Z17convert_uint3_rtpDv3_f(<3 x float> noundef) local_unnamed_addr

; CHECK-SPIRV: OpFunction {{.*}} ; -- Begin function testSToUSameWidth
; CHECK-SPIRV-NEXT: %[[#A:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: %[[#Res:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: OpLabel
; CHECK-SPIRV-NEXT: %[[#Ld:]] = OpLoad %[[#]] %[[#A]]
; CHECK-SPIRV-NEXT: OpStore %[[#Res]] %[[#Ld]]
; CHECK-SPIRV-NEXT: OpReturn
; CHECK-SPIRV-NEXT: OpFunctionEnd

;; kernel void testSToUSameWidth(global int *a, global uint *res) {
;;   res[0] = convert_uint(*a);
;; }

define dso_local spir_kernel void @testSToUSameWidth(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load i32, ptr addrspace(1) %a, align 4
  %call = call spir_func i32 @_Z12convert_uinti(i32 noundef %0)
  store i32 %call, ptr addrspace(1) %res, align 4
  ret void
}

declare spir_func i32 @_Z12convert_uinti(i32 noundef) local_unnamed_addr

; CHECK-SPIRV: OpFunction {{.*}} ; -- Begin function testUToSSameWidth
; CHECK-SPIRV-NEXT: %[[#A:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: %[[#Res:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: OpLabel
; CHECK-SPIRV-NEXT: %[[#Ld:]] = OpLoad %[[#]] %[[#A]]
; CHECK-SPIRV-NEXT: OpStore %[[#Res]] %[[#Ld]]
; CHECK-SPIRV-NEXT: OpReturn
; CHECK-SPIRV-NEXT: OpFunctionEnd

;; kernel void testUToSSameWidth(global uint *a, global int *res) {
;;   res[0] = convert_int(*a);
;; }

define dso_local spir_kernel void @testUToSSameWidth(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load i32, ptr addrspace(1) %a, align 4
  %call = call spir_func i32 @_Z11convert_intj(i32 noundef %0)
  store i32 %call, ptr addrspace(1) %res, align 4
  ret void
}

declare spir_func i32 @_Z11convert_intj(i32 noundef) local_unnamed_addr

; CHECK-SPIRV: OpFunction {{.*}} ; -- Begin function testFToFSameWidth
; CHECK-SPIRV-NEXT: %[[#A:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: %[[#Res:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: OpLabel
; CHECK-SPIRV-NEXT: %[[#Ld:]] = OpLoad %[[#]] %[[#A]]
; CHECK-SPIRV-NEXT: OpStore %[[#Res]] %[[#Ld]]
; CHECK-SPIRV-NEXT: OpReturn
; CHECK-SPIRV-NEXT: OpFunctionEnd

;; kernel void testFToFSameWidth(global float4 *a, global float4 *res) {
;;   res[0] = convert_float4_rtz(*a);
;; }

define dso_local spir_kernel void @testFToFSameWidth(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load <4 x float>, ptr addrspace(1) %a, align 16
  %call = call spir_func <4 x float> @_Z18convert_float4_rtzDv4_f(<4 x float> noundef %0)
  store <4 x float> %call, ptr addrspace(1) %res, align 16
  ret void
}

declare spir_func <4 x float> @_Z18convert_float4_rtzDv4_f(<4 x float> noundef) local_unnamed_addr

;; Saturating conversions are valid at equal width and must not be folded.
; CHECK-SPIRV: OpFunction {{.*}} ; -- Begin function testSToUSatSameWidth
; CHECK-SPIRV-NEXT: %[[#A:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: %[[#Res:]] = OpFunctionParameter
; CHECK-SPIRV-NEXT: OpLabel
; CHECK-SPIRV-NEXT: %[[#Ld:]] = OpLoad %[[#]] %[[#A]]
; CHECK-SPIRV-NEXT: %[[#Cvt:]] = OpSatConvertSToU %[[#]] %[[#Ld]]
; CHECK-SPIRV-NEXT: OpStore %[[#Res]] %[[#Cvt]]
; CHECK-SPIRV-NEXT: OpReturn
; CHECK-SPIRV-NEXT: OpFunctionEnd

;; kernel void testSToUSatSameWidth(global char *a, global uchar *res) {
;;   res[0] = convert_uchar_sat(*a);
;; }

define dso_local spir_kernel void @testSToUSatSameWidth(ptr addrspace(1) nocapture noundef readonly %a, ptr addrspace(1) nocapture noundef writeonly %res) local_unnamed_addr {
entry:
  %0 = load i8, ptr addrspace(1) %a, align 1
  %call = call spir_func i8 @_Z17convert_uchar_satc(i8 noundef %0)
  store i8 %call, ptr addrspace(1) %res, align 1
  ret void
}

declare spir_func i8 @_Z17convert_uchar_satc(i8 noundef) local_unnamed_addr

;; Decorations on a conversion outside the entry block must pass the machine verifier.
; CHECK-SPIRV: OpFunction {{.*}} ; -- Begin function testNonEntryBlock
; CHECK-SPIRV: OpBranchConditional
; CHECK-SPIRV: %[[#Rte]] = OpConvertFToS
; CHECK-SPIRV: %[[#Sat]] = OpConvertFToS

define dso_local spir_kernel void @testNonEntryBlock(ptr addrspace(1) %a, ptr addrspace(1) %res, i1 %c) {
entry:
  br i1 %c, label %bb, label %exit
bb:
  %0 = load float, ptr addrspace(1) %a, align 4
  %rte = call spir_func i32 @_Z15convert_int_rtef(float %0)
  store i32 %rte, ptr addrspace(1) %res, align 4
  %sat = call spir_func i32 @_Z15convert_int_satf(float %0)
  store i32 %sat, ptr addrspace(1) %res, align 4
  br label %exit
exit:
  ret void
}

declare spir_func i32 @_Z15convert_int_satf(float)
declare spir_func i32 @_Z15convert_int_rtef(float)
