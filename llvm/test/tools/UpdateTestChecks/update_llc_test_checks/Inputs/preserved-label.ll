; RUN: llc -mtriple=x86_64-linux-gnu < %s | FileCheck %s --check-prefixes=ASM,COMMON

; COMMON-LABEL: foo:
; ASM: retq
define void @foo() {
  ret void
}

define void @bar() {
  ret void
}
