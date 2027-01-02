; Verify that freezing a bfloat or half loaded from memory does not lower
; through f32 conversion or fail instruction selection on targets that
; soft-promote bfloat/half.

; RUN: %if aarch64-registered-target     %{ llc %s -o - -mtriple=aarch64-unknown-linux-gnu     | FileCheck %s %}
; RUN: %if mips-registered-target        %{ llc %s -o - -mtriple=mips64-unknown-linux-gnu      | FileCheck %s %}
; RUN: %if powerpc-registered-target     %{ llc %s -o - -mtriple=powerpc64le-unknown-linux-gnu | FileCheck %s %}
; RUN: %if sparc-registered-target       %{ llc %s -o - -mtriple=sparcv9-unknown-linux-gnu     | FileCheck %s %}
; RUN: %if systemz-registered-target     %{ llc %s -o - -mtriple=s390x-unknown-linux-gnu       | FileCheck %s %}
; RUN: %if webassembly-registered-target %{ llc %s -o - -mtriple=wasm32-unknown-unknown        | FileCheck %s %}
; RUN: %if x86-registered-target         %{ llc %s -o - -mtriple=x86_64-unknown-linux-gnu      | FileCheck %s %}

define void @freeze_bfloat_copy(ptr %p, ptr %q) nounwind {
; CHECK-LABEL: freeze_bfloat_copy:
; CHECK-NOT: __extend
; CHECK-NOT: __trunc
; CHECK-NOT: __gnu
  %x = load bfloat, ptr %p, align 2
  %y = freeze bfloat %x
  store bfloat %y, ptr %q, align 2
  ret void
}

define void @freeze_half_copy(ptr %p, ptr %q) nounwind {
; CHECK-LABEL: freeze_half_copy:
; CHECK-NOT: __extend
; CHECK-NOT: __trunc
; CHECK-NOT: __gnu
  %x = load half, ptr %p, align 2
  %y = freeze half %x
  store half %y, ptr %q, align 2
  ret void
}
