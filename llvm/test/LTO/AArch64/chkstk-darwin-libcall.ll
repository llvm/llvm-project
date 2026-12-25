;; __chkstk_darwin is a runtime libcall on Darwin AArch64. The backend can
;; introduce calls to it after IR optimization (stack probes), so LTO must not
;; internalize a bitcode definition of it even when nothing in IR uses it.

; RUN: split-file %s %t
; RUN: opt %t/darwin.ll -o %t/darwin.o
; RUN: llvm-lto2 run -o %t/darwin.out -save-temps %t/darwin.o \
; RUN:   -r %t/darwin.o,___chkstk_darwin,p
; RUN: llvm-dis %t/darwin.out.0.2.internalize.bc -o - | FileCheck %s --check-prefix=DARWIN

;; Elsewhere it's an ordinary function and gets internalized.
; RUN: opt %t/linux.ll -o %t/linux.o
; RUN: llvm-lto2 run -o %t/linux.out -save-temps %t/linux.o \
; RUN:   -r %t/linux.o,__chkstk_darwin,p
; RUN: llvm-dis %t/linux.out.0.2.internalize.bc -o - | FileCheck %s --check-prefix=LINUX

; DARWIN: define void @__chkstk_darwin()
; LINUX: define internal void @__chkstk_darwin()

;--- darwin.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx15.0.0"

define void @__chkstk_darwin() {
  ret void
}

;--- linux.ll
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "aarch64-unknown-linux-gnu"

define void @__chkstk_darwin() {
  ret void
}
