; REQUIRES: x86
; RUN: llvm-as %s -o %t.o
; RUN: ld.lld %t.o %t.o -o %t.so -shared
; RUN: llvm-readobj --symbols %t.so | FileCheck %s

;; If the producer differs, LTO frees the rebuilt symbol table that holds the
;; COMDAT names. A symbol sharing a COMDAT name must still resolve afterwards.
; RUN: env LLVM_OVERRIDE_PRODUCER=producer opt %s -o %t1.o
; RUN: echo 'call foo' | llvm-mc -filetype=obj -triple=x86_64 - -o %t2.o
; RUN: ld.lld %t1.o %t2.o -o %t1.so -shared
; RUN: llvm-readobj --symbols %t1.so | FileCheck %s

; CHECK:      Name: foo
; CHECK-NEXT: Value:
; CHECK-NEXT: Size: 1
; CHECK-NEXT: Binding: Global
; CHECK-NEXT: Type: Function
; CHECK-NEXT: Other: 0
; CHECK-NEXT: Section: .text

target triple = "x86_64-unknown-linux-gnu"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

$foo = comdat any
define void @foo() comdat {
  ret void
}

