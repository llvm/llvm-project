; REQUIRES: bpf
;; BPF bitcode can be linked with --lto-emit-llvm.
;; Programs must be exported to survive internalization.

; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llvm-as a.ll -o a.bc
; RUN: llvm-as b.ll -o b.bc
; RUN: llvm-as eb.ll -o eb.bc

; RUN: ld.lld --export-dynamic-symbol=prog --lto-emit-llvm a.bc b.bc -o out.bc
; RUN: llvm-dis out.bc -o - | FileCheck %s --check-prefix=LLVM

; LLVM:     target triple = "bpfel"
; LLVM:     define dso_local i32 @prog(
; LLVM-NOT: @unused

; RUN: ld.lld --export-dynamic-symbol=prog --lto-emit-llvm eb.bc -o eb.out.bc
; RUN: llvm-dis eb.out.bc -o - | FileCheck %s --check-prefix=EB

; EB:       target triple = "bpfeb"

; RUN: not ld.lld a.bc b.bc 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=error:

; ERR: error: BPF input is only supported with --lto-emit-llvm

;--- a.ll
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "bpfel"

declare i32 @helper(i32)

define i32 @prog(i32 %x) {
  %r = call i32 @helper(i32 %x)
  ret i32 %r
}

;--- b.ll
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "bpfel"

define i32 @helper(i32 %x) {
  %r = mul i32 %x, 3
  ret i32 %r
}

define i32 @unused() {
  ret i32 0
}

;--- eb.ll
target datalayout = "E-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "bpfeb"

define i32 @prog() {
  ret i32 0
}
