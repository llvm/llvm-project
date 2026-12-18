; REQUIRES: x86-registered-target

;; Verify that distributed ThinLTO backends honor bitcodeLibFuncs serialized
;; into the ThinLTO index file and avoid synthesizing calls to unextracted
;; bitcode libfuncs.

; RUN: opt -thinlto-bc -o %t.o %s

;; When bcmp and puts are unextracted bitcode libfuncs, neither memcmp->bcmp
;; nor printf->puts should occur.
; RUN: llvm-lto2 run -thinlto-distributed-indexes %t.o \
; RUN:   -o %t.bitcode.index \
; RUN:   -r=%t.o,test_memcmp,px -r=%t.o,test_printf,px \
; RUN:   -r=%t.o,memcmp,x -r=%t.o,printf,x \
; RUN:   --bitcode-libfuncs=bcmp --bitcode-libfuncs=puts
; RUN: cp %t.o.thinlto.bc %t.bitcode.thinlto.bc
; RUN: %clang_cc1 -triple x86_64-unknown-linux-musl -O2 \
; RUN:   -emit-llvm -fthinlto-index=%t.bitcode.thinlto.bc \
; RUN:   -o - -x ir %t.o | FileCheck %s --check-prefixes=CHECK,BITCODE

;; Without bitcodeLibFuncs (e.g. native libc or extracted bitcode), both
;; transforms are allowed.
; RUN: llvm-lto2 run -thinlto-distributed-indexes %t.o \
; RUN:   -o %t.native.index \
; RUN:   -r=%t.o,test_memcmp,px -r=%t.o,test_printf,px \
; RUN:   -r=%t.o,memcmp,x -r=%t.o,printf,x
; RUN: cp %t.o.thinlto.bc %t.native.thinlto.bc
; RUN: %clang_cc1 -triple x86_64-unknown-linux-musl -O2 \
; RUN:   -emit-llvm -fthinlto-index=%t.native.thinlto.bc \
; RUN:   -o - -x ir %t.o | FileCheck %s --check-prefixes=CHECK,NATIVE

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-musl"

@str = private unnamed_addr constant [5 x i8] c"foo\0A\00"

; CHECK-LABEL: define{{.*}}i1 @test_memcmp
; BITCODE: call i32 @memcmp
; BITCODE-NOT: @bcmp
; NATIVE: call i32 @bcmp
define i1 @test_memcmp(ptr %a, ptr %b, i64 %n) {
  %cmp = call i32 @memcmp(ptr %a, ptr %b, i64 %n)
  %eq = icmp eq i32 %cmp, 0
  ret i1 %eq
}

; CHECK-LABEL: define{{.*}}void @test_printf
; BITCODE: call i32 (ptr, ...) @printf
; BITCODE-NOT: @puts
; NATIVE: call i32 @puts
define void @test_printf() {
  %call = call i32 (ptr, ...) @printf(ptr @str)
  ret void
}

declare i32 @memcmp(ptr, ptr, i64)
declare i32 @printf(ptr, ...)
