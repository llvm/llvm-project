; RUN: llc -O0 --spirv-ext=+SPV_EXT_long_vector -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 --spirv-ext=+SPV_EXT_long_vector -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#BOOL:]] = OpTypeBool
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#FIVE:]] = OpConstant %[[#I32]] 5
; CHECK-DAG: %[[#V5BOOL:]] = OpTypeVectorIdEXT %[[#BOOL]] %[[#FIVE]]
; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#V5I8:]] = OpTypeVectorIdEXT %[[#I8]] %[[#FIVE]]
; CHECK-DAG: %[[#ZERO:]] = OpConstantNull %[[#V5I8]]
; CHECK-DAG: %[[#MINUS1:]] = OpConstant %[[#I8]] 255
; CHECK-DAG: %[[#ONE:]] = OpConstant %[[#I8]] 1
; CHECK-DAG: %[[#V5MINUS1:]] = OpConstantComposite %[[#V5I8]] %[[#MINUS1]] %[[#MINUS1]] %[[#MINUS1]] %[[#MINUS1]] %[[#MINUS1]]
; CHECK-DAG: %[[#V5ONE:]] = OpConstantComposite %[[#V5I8]] %[[#ONE]] %[[#ONE]] %[[#ONE]] %[[#ONE]] %[[#ONE]]

; CHECK: OpFunction %[[#V5I8]]
; CHECK: %[[#SA:]] = OpFunctionParameter %[[#V5BOOL]]
; CHECK: %[[#SB:]] = OpFunctionParameter %[[#V5BOOL]]
; CHECK: %[[#SEXTA:]] = OpSelect %[[#V5I8]] %[[#SA]] %[[#V5MINUS1]] %[[#ZERO]]
; CHECK: %[[#SEXTB:]] = OpSelect %[[#V5I8]] %[[#SB]] %[[#V5MINUS1]] %[[#ZERO]]
; CHECK: %[[#SGT:]] = OpSGreaterThan %[[#V5BOOL]] %[[#SEXTA]] %[[#SEXTB]]
; CHECK: %[[#SLT:]] = OpSLessThan %[[#V5BOOL]] %[[#SEXTA]] %[[#SEXTB]]
; CHECK: %[[#SSEL1:]] = OpSelect %[[#V5I8]] %[[#SGT]] %[[#V5ONE]] %[[#ZERO]]
; CHECK: %[[#SSEL2:]] = OpSelect %[[#V5I8]] %[[#SLT]] %[[#V5MINUS1]] %[[#SSEL1]]
; CHECK: OpReturnValue %[[#SSEL2]]
define <5 x i8> @test_scmp_v5i1(<5 x i1> %a, <5 x i1> %b) {
  %r = call <5 x i8> @llvm.scmp.v5i8.v5i1(<5 x i1> %a, <5 x i1> %b)
  ret <5 x i8> %r
}

; CHECK: OpFunction %[[#V5I8]]
; CHECK: %[[#UA:]] = OpFunctionParameter %[[#V5BOOL]]
; CHECK: %[[#UB:]] = OpFunctionParameter %[[#V5BOOL]]
; CHECK: %[[#ZEXTA:]] = OpSelect %[[#V5I8]] %[[#UA]] %[[#V5ONE]] %[[#ZERO]]
; CHECK: %[[#ZEXTB:]] = OpSelect %[[#V5I8]] %[[#UB]] %[[#V5ONE]] %[[#ZERO]]
; CHECK: %[[#UGT:]] = OpUGreaterThan %[[#V5BOOL]] %[[#ZEXTA]] %[[#ZEXTB]]
; CHECK: %[[#ULT:]] = OpULessThan %[[#V5BOOL]] %[[#ZEXTA]] %[[#ZEXTB]]
; CHECK: %[[#USEL1:]] = OpSelect %[[#V5I8]] %[[#UGT]] %[[#V5ONE]] %[[#ZERO]]
; CHECK: %[[#USEL2:]] = OpSelect %[[#V5I8]] %[[#ULT]] %[[#V5MINUS1]] %[[#USEL1]]
; CHECK: OpReturnValue %[[#USEL2]]
define <5 x i8> @test_ucmp_v5i1(<5 x i1> %a, <5 x i1> %b) {
  %r = call <5 x i8> @llvm.ucmp.v5i8.v5i1(<5 x i1> %a, <5 x i1> %b)
  ret <5 x i8> %r
}
