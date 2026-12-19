; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-DEFAULT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers %s -o - -filetype=obj | spirv-val %}

; Without SPV_ALTERA_arbitrary_precision_integers, i128 compares are legalized
; on narrowed i64 halves (split with OpCompositeExtract; eq via xor/or), and no
; OpTypeInt 128 is emitted.
; CHECK-DEFAULT-NOT: OpTypeInt 128
; CHECK-DEFAULT: OpTypeInt 64 0
; CHECK-DEFAULT-NOT: OpTypeInt 128
; CHECK-DEFAULT: OpCompositeExtract
; CHECK-DEFAULT-NOT: OpTypeInt 128
; CHECK-DEFAULT: OpUGreaterThan
; CHECK-DEFAULT-NOT: OpTypeInt 128
; CHECK-DEFAULT: OpBitwiseXor
; CHECK-DEFAULT-NOT: OpTypeInt 128
; CHECK-DEFAULT: OpIEqual
; CHECK-DEFAULT-NOT: OpTypeInt 128

; CHECK: OpCapability ArbitraryPrecisionIntegersALTERA
; CHECK: OpExtension "SPV_ALTERA_arbitrary_precision_integers"
; CHECK-DAG: %[[#BoolTy:]] = OpTypeBool
; CHECK-DAG: %[[#Int128Ty:]] = OpTypeInt 128 0

; CHECK: OpFunction
; CHECK: [[#]] = OpSGreaterThan %[[#BoolTy]]
; CHECK: [[#]] = OpIEqual %[[#BoolTy]]
; CHECK: [[#]] = OpULessThan %[[#BoolTy]]
define spir_func void @test_icmp_i128(i128 %a, i128 %b, ptr %out) {
entry:
  %sgt = icmp sgt i128 %a, %b
  %eq = icmp eq i128 %a, %b
  %ult = icmp ult i128 %a, %b
  %t1 = zext i1 %sgt to i32
  %t2 = zext i1 %eq to i32
  %t3 = zext i1 %ult to i32
  store i32 %t1, ptr %out
  store i32 %t2, ptr %out
  store i32 %t3, ptr %out
  ret void
}
