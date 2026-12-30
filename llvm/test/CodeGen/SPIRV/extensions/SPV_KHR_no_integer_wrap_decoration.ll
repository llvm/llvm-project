; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_poison_freeze %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_poison_freeze %s -o - -filetype=obj | spirv-val --target-env spv1.3 %}

;; Without SPV_KHR_poison_freeze the decorations are dropped.
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration %s -o - | FileCheck %s --check-prefix=NOPOISON
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration %s -o - -filetype=obj | spirv-val --target-env spv1.3 %}

; NOPOISON-NOT: NoSignedWrap
; NOPOISON-NOT: NoUnsignedWrap

; CHECK-DAG: OpCapability PoisonFreezeKHR
; CHECK-DAG: OpExtension "SPV_KHR_no_integer_wrap_decoration"
; CHECK-DAG: OpExtension "SPV_KHR_poison_freeze"

; CHECK-NOT: DAG-FENCE

; CHECK-NOT: DAG-FENCE

; CHECK-DAG: OpDecorate %[[#C:]] NoUnsignedWrap
; CHECK-DAG: OpDecorate %[[#D:]] NoSignedWrap
; CHECK-DAG: OpDecorate %[[#E:]] NoUnsignedWrap
; CHECK-DAG: OpDecorate %[[#E]] NoSignedWrap
; CHECK-DAG: OpDecorate %[[#F:]] NoUnsignedWrap

; CHECK-NOT: DAG-FENCE

; CHECK-DAG: %[[#I32:]] = OpTypeInt 32
; CHECK-DAG: %[[#FN:]] = OpTypeFunction %[[#I32]] %[[#I32]] %[[#I32]]

; CHECK-NOT: DAG-FENCE

define i32 @no_wrap_test(i32 %a, i32 %b) {
    %c = mul nuw i32 %a, %b
    %d = mul nsw i32 %a, %b
    %e = add nuw nsw i32 %c, %d
    %f = shl nuw i32 %e, %b
    ret i32 %f
}

; CHECK:      OpFunction %[[#I32]] None %[[#FN]]
; CHECK-NEXT: %[[#A:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#B:]] = OpFunctionParameter %[[#I32]]
; CHECK:      OpLabel
; CHECK:      %[[#C]] = OpIMul %[[#I32]] %[[#A]] %[[#B]]
; CHECK:      %[[#D]] = OpIMul %[[#I32]] %[[#A]] %[[#B]]
; CHECK:      %[[#E]] = OpIAdd %[[#I32]] %[[#C]] %[[#D]]
; CHECK:      %[[#F]] = OpShiftLeftLogical %[[#I32]] %[[#E]] %[[#B]]
; CHECK:      OpReturnValue %[[#F]]
; CHECK-NEXT: OpFunctionEnd
