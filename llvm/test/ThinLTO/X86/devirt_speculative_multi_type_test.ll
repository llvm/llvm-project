; REQUIRES: x86-registered-target
;
; If a virtual class has multiple type.test calls associated with it, the call
; will belong to 2 vtable slots. In this case, the call could end up with either
; a single-impl or speculative devirt resolution depending on which slot is
; processed first.
;
; Index based WPD
; RUN: opt -passes=assign-guid -thinlto-bc %s -o %t.thin.o
; RUN: llvm-lto2 run -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 \
; RUN:   -o %t.thin %t.thin.o \
; RUN:   -pass-remarks=wholeprogramdevirt \
; RUN:   -r %t.thin.o,_ZN1A3fooEv,px \
; RUN:   -r %t.thin.o,_ZN1B3fooEv,px \
; RUN:   -r %t.thin.o,test,px \
; RUN:   -r %t.thin.o,_ZTV1A,px \
; RUN:   -r %t.thin.o,_ZTV1B,px \
; RUN:   -save-temps 2>&1 | FileCheck %s --implicit-check-not='speculative: devirtualized a call'
;
; Regular LTO WPD
; RUN: opt -passes=assign-guid %s -o %t.regular.o
; RUN: llvm-lto2 run -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 \
; RUN:   -o %t.regular %t.regular.o \
; RUN:   -pass-remarks=wholeprogramdevirt \
; RUN:   -r %t.regular.o,_ZN1A3fooEv,px \
; RUN:   -r %t.regular.o,_ZN1B3fooEv,px \
; RUN:   -r %t.regular.o,test,px \
; RUN:   -r %t.regular.o,_ZTV1A,px \
; RUN:   -r %t.regular.o,_ZTV1B,px \
; RUN:   -save-temps 2>&1 | FileCheck %s --implicit-check-not='speculative: devirtualized a call'

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@_ZTV1A = hidden unnamed_addr constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A3fooEv] }, !type !0, !vcall_visibility !3
@_ZTV1B = hidden unnamed_addr constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1B3fooEv] }, !type !0, !type !1, !vcall_visibility !2

define void @_ZN1A3fooEv(ptr %this) {
  store i8 0, ptr %this
  ret void
}

define void @_ZN1B3fooEv(ptr %this) {
  store i8 0, ptr %this
  ret void
}

declare i1 @llvm.type.test(ptr, metadata)

define void @test(ptr %p) {
entry:
  %vtable = load ptr, ptr %p
  %0 = tail call i1 @llvm.type.test(ptr %vtable, metadata !"_ZTS1B")
  tail call void @llvm.assume(i1 %0)
  %1 = load ptr, ptr %vtable
  %2 = tail call i1 @llvm.type.test(ptr %vtable, metadata !"_ZTS1A")
  tail call void @llvm.assume(i1 %2)
; CHECK: single-impl: devirtualized a call to _ZN1B3fooEv
  tail call void %1(ptr %p)
  ret void
}

!0 = !{i64 16, !"_ZTS1A"}
!1 = !{i64 16, !"_ZTS1B"}
!2 = !{i64 1}
!3 = !{i64 0}
