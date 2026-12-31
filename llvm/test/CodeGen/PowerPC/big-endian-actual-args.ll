; RUN: llc -verify-machineinstrs < %s -mtriple=powerpc-unknown-linux-gnu | FileCheck %s

; CHECK-LABEL: foo:
; CHECK: addc 4, 4, 6
; CHECK: adde 3, 3, 5
define i64 @foo(i64 %x, i64 %y) {
  %z = add i64 %x, %y
  ret i64 %z
}
