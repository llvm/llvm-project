;; Source
;; int square(unsigned short a) {
;;   return a * a;
;; }
;; Command
;; clang -cc1 -triple spir -emit-llvm -O2 -o NoSignedUnsignedWrap.ll test.cl
;;
;; Positive tests:
;;
; RUN: llc -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_poison_freeze %s -o - | FileCheck %s --check-prefixes=CHECK-SPIRV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_poison_freeze %s -o - -filetype=obj | spirv-val --target-env spv1.3 %}
; RUN: llc -O0 -mtriple=spirv32v1.4-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %s -o - | FileCheck %s --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-NOEXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32v1.4-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %s -o - -filetype=obj | spirv-val --target-env spv1.4 %}
;;
;; Negative tests:
;;
; RUN: llc -O0 -mtriple=spirv32v1.3-unknown-unknown %s -o - | FileCheck %s --check-prefixes=CHECK-SPIRV-NEGATIVE
; RUN: llc -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration %s -o - | FileCheck %s --check-prefixes=CHECK-SPIRV-NEGATIVE
; RUN: llc -O0 -mtriple=spirv32v1.4-unknown-unknown %s -o - | FileCheck %s --check-prefixes=CHECK-SPIRV-NEGATIVE
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32v1.3-unknown-unknown --spirv-ext=+SPV_KHR_no_integer_wrap_decoration %s -o - -filetype=obj | spirv-val --target-env spv1.3 %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32v1.3-unknown-unknown %s -o - -filetype=obj | spirv-val --target-env spv1.3 %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32v1.4-unknown-unknown %s -o - -filetype=obj | spirv-val --target-env spv1.4 %}
;; Check that backend is able to skip nsw/nuw attributes if extension is
;; disabled implicitly or explicitly and if max SPIR-V version is lower than 1.4.
;; They are also skipped without SPV_KHR_poison_freeze.

; CHECK-SPIRV-NOEXT-NOT: OpExtension "SPV_KHR_no_integer_wrap_decoration"
; CHECK-SPIRV-DAG: OpCapability PoisonFreezeKHR
; CHECK-SPIRV-DAG: OpDecorate %[[#]] NoSignedWrap
; CHECK-SPIRV-DAG: OpDecorate %[[#]] NoUnsignedWrap
;
; CHECK-SPIRV-NEGATIVE-NOT: OpExtension "SPV_KHR_no_integer_wrap_decoration"
; CHECK-SPIRV-NEGATIVE-NOT: OpDecorate %[[#]] NoSignedWrap
; CHECK-SPIRV-NEGATIVE-NOT: OpDecorate %[[#]] NoUnsignedWrap

define spir_func i32 @square(i16 zeroext %a) local_unnamed_addr {
entry:
  %conv = zext i16 %a to i32
  %mul = mul nuw nsw i32 %conv, %conv
  ret i32 %mul
}
