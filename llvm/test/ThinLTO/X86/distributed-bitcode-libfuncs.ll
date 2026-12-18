;; Verify that --bitcode-libfuncs is serialized into distributed ThinLTO index
;; files in sorted order, and omitted when empty.
; RUN: opt -thinlto-bc %s -o %t.o

; RUN: llvm-lto2 run -thinlto-distributed-indexes %t.o \
; RUN:   -o %t.with.index -r=%t.o,foo,px \
; RUN:   --bitcode-libfuncs=puts --bitcode-libfuncs=bcmp
; RUN: llvm-dis %t.o.thinlto.bc -o - | FileCheck %s --check-prefix=WITH

; RUN: rm -f %t.o.thinlto.bc
; RUN: llvm-lto2 run -thinlto-distributed-indexes %t.o \
; RUN:   -o %t.without.index -r=%t.o,foo,px
; RUN: llvm-dis %t.o.thinlto.bc -o - | FileCheck %s --check-prefix=WITHOUT

; WITH: bitcodeLibFuncs: ("bcmp", "puts")
; WITHOUT-NOT: bitcodeLibFuncs

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @foo() {
  ret void
}
