; REQUIRES: x86

;; Test we don't get "duplicate symbol" error when bitcode/regular object
;; comdats are used together.

; RUN: llvm-as %s -o %t.o
; RUN: llvm-mc -triple=x86_64-pc-linux %p/Inputs/comdat.s -o %t2.o -filetype=obj
; RUN: ld.lld %t.o %t2.o -o %t.so -shared
; RUN: llvm-readobj --symbols %t.so | FileCheck %s
; RUN: ld.lld %t2.o %t.o -o %t2.so -shared
; RUN: llvm-readobj --symbols %t2.so | FileCheck %s --check-prefix=OTHER

;; The diagnostic for a reference to the discarded group names the bitcode file.
; RUN: echo '.section .text.f,"axG",@progbits,c,comdat; .data; .quad .text.f' | \
; RUN:   llvm-mc -filetype=obj -triple=x86_64 - -o %t3.o
; RUN: not ld.lld %t.o %t3.o -shared -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR -DT=%t --implicit-check-not=error:

; ERR:      error: relocation refers to a discarded section: .text.f
; ERR-NEXT: >>> defined in [[T]]3.o
; ERR-NEXT: >>> section group signature: c
; ERR-NEXT: >>> prevailing definition is in [[T]].o
; ERR-NEXT: >>> referenced by [[T]]3.o:(.data+0x0)

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

$c = comdat any

define protected void @foo() comdat($c) {
  ret void
}

; CHECK: Symbol {
; CHECK:   Name: foo
; CHECK-NEXT:   Value:
; CHECK-NEXT:   Size: 1
; CHECK-NEXT:   Binding: Global
; CHECK-NEXT:   Type: Function
; CHECK-NEXT:   Other [
; CHECK-NEXT:     STV_PROTECTED
; CHECK-NEXT:   ]
; CHECK-NEXT:   Section: .text
; CHECK-NEXT: }

; OTHER: Symbol {
; OTHER:   Name: foo
; OTHER-NEXT:   Value:
; OTHER-NEXT:   Size: 0
; OTHER-NEXT:   Binding: Global
; OTHER-NEXT:   Type: None
; OTHER-NEXT:   Other [
; OTHER-NEXT:     STV_PROTECTED
; OTHER-NEXT:   ]
; OTHER-NEXT:   Section: .text
; OTHER-NEXT: }
