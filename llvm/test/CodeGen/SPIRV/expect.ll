; RUN: llc -verify-machineinstrs -mtriple=spirv32-unknown-unknown --spirv-ext=+SPV_KHR_expect_assume < %s | FileCheck --check-prefixes=CHECK,EXT %s
; RUN: llc -verify-machineinstrs -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_expect_assume < %s | FileCheck --check-prefixes=CHECK,EXT %s
; RUN: llc -verify-machineinstrs -mtriple=spirv32-unknown-unknown < %s | FileCheck --check-prefixes=CHECK,NOEXT %s
; RUN: llc -verify-machineinstrs -mtriple=spirv64-unknown-unknown < %s | FileCheck --check-prefixes=CHECK,NOEXT %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown --spirv-ext=+SPV_KHR_expect_assume < %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -mtriple=spirv64-unknown-unknown < %s -o - -filetype=obj | spirv-val %}

; EXT:      OpCapability ExpectAssumeKHR
; EXT-NEXT: OpExtension "SPV_KHR_expect_assume"
; NOEXT-NOT:  OpCapability ExpectAssumeKHR
; NOEXT-NOT:  OpExtension "SPV_KHR_expect_assume"

declare i32 @llvm.expect.i32(i32, i32)
declare i32 @getOne()

; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#X:]] = OpFunctionParameter %[[#I32]]
; CHECK-DAG: %[[#MUL:]] = OpIMul %[[#I32]] %[[#X]] %[[#]]
; EXT-DAG:   %[[#]] = OpExpectKHR %[[#I32]] %[[#MUL]] %[[#X]]
; NOEXT-NOT: OpExpectKHR

define i32 @test(i32 %x) {
  %one = call i32 @getOne()
  %val = mul i32 %x, %one
  %v = call i32 @llvm.expect.i32(i32 %val, i32 %x)
  ret i32 %v
}

; CHECK:     OpFunction
; CHECK:     %[[#P:]] = OpFunctionParameter %[[#I32]]
; CHECK:     %[[#V:]] = OpIMul %[[#I32]] %[[#P]] %[[#]]
; EXT:       %[[#]] = OpExpectKHR %[[#I32]] %[[#V]] %[[#P]]
; NOEXT-NOT: OpExpectKHR
; CHECK:     OpReturnValue

define i32 @test_with_probability(i32 %x) {
  %one = call i32 @getOne()
  %val = mul i32 %x, %one
  %v = call i32 @llvm.expect.with.probability.i32(i32 %val, i32 %x, double 0.9)
  ret i32 %v
}

; CHECK:     OpFunction
; CHECK:     %[[#P:]] = OpFunctionParameter %[[#I32]]
; CHECK:     %[[#V:]] = OpIMul %[[#I32]] %[[#P]] %[[#]]
; CHECK-NOT: OpExpectKHR
; CHECK:     OpReturnValue %[[#V]]

define i32 @test_with_low_probability(i32 %x) {
  %one = call i32 @getOne()
  %val = mul i32 %x, %one
  %v = call i32 @llvm.expect.with.probability.i32(i32 %val, i32 %x, double 0.1)
  ret i32 %v
}
