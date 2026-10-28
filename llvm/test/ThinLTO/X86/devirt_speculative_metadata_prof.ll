; REQUIRES: x86-registered-target

; Check that speculative devirtualization doesn't devirtualize calls which have
; !prof and !callees metadata. These calls are handled by indirect call promotion.

; Index based WPD
; RUN: opt -passes=assign-guid -thinlto-bc -o %t2.o %s
; RUN: llvm-lto2 run %t2.o -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -save-temps -pass-remarks=. \
; RUN:   -o %t3 \
; RUN:   -r=%t2.o,test,px \
; RUN:   -r=%t2.o,_ZN1A1fEv,p \
; RUN:   -r=%t2.o,_ZN1B1fEv,p \
; RUN:   -r=%t2.o,_ZTV1A,px \
; RUN:   -r=%t2.o,_ZTV1B,px 2>&1 | FileCheck %s --check-prefix=REMARK
; RUN: llvm-dis %t3.1.4.opt.bc -o - | FileCheck %s

; Hybrid WPD
; RUN: opt -passes=assign-guid -thinlto-bc -thinlto-split-lto-unit -o %t2.o %s
; RUN: llvm-lto2 run %t2.o -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -save-temps -pass-remarks=. \
; RUN:   -o %t3 \
; RUN:   -r=%t2.o,test,px \
; RUN:   -r=%t2.o,_ZN1A1fEv \
; RUN:   -r=%t2.o,_ZN1B1fEv \
; RUN:   -r=%t2.o,_ZN1A1fEv,p \
; RUN:   -r=%t2.o,_ZN1B1fEv,p \
; RUN:   -r=%t2.o,_ZTV1A \
; RUN:   -r=%t2.o,_ZTV1B \
; RUN:   -r=%t2.o,_ZTV1A,px \
; RUN:   -r=%t2.o,_ZTV1B,px 2>&1 | FileCheck %s --check-prefix=REMARK
; RUN: llvm-dis %t3.1.4.opt.bc -o - | FileCheck %s

; Regular LTO WPD
; RUN: opt -passes=assign-guid -o %t4.o %s
; RUN: llvm-lto2 run %t4.o -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -save-temps -pass-remarks=. \
; RUN:   -o %t5 \
; RUN:   -r=%t4.o,test,px \
; RUN:   -r=%t4.o,_ZN1A1fEv,p \
; RUN:   -r=%t4.o,_ZN1B1fEv,p \
; RUN:   -r=%t4.o,_ZTV1A,px \
; RUN:   -r=%t4.o,_ZTV1B,px 2>&1 | FileCheck %s --check-prefix=REMARK
; RUN: llvm-dis %t5.0.4.opt.bc -o - | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-grtev4-linux-gnu"

; REMARK-NOT: speculative: devirtualized a call

@_ZTV1A = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A1fEv] }, !type !0
@_ZTV1B = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1B1fEv] }, !type !0

define i32 @test(ptr %p) {
; CHECK-NOT: icmp eq ptr %{{.*}}, @_ZN1A1fEv
; CHECK:     icmp eq ptr %{{.*}}, @_ZN1B1fEv
entry:
  %0 = load ptr, ptr %p
  %1 = call i1 @llvm.public.type.test(ptr %0, metadata !"_ZTS1A")
  call void @llvm.assume(i1 %1)
  %2 = load ptr, ptr %0
  %3 = call i32 %2(ptr %p), !prof !1, !callees !2
  ret i32 %3
}

define i32 @_ZN1A1fEv(ptr %this) { ret i32 12 }
define i32 @_ZN1B1fEv(ptr %this) { ret i32 23 }

declare i1 @llvm.public.type.test(ptr, metadata)

!0 = !{i64 16, !"_ZTS1A"}
!1 = !{!"VP", i32 0, i64 100, i64 4591355986379362604, i64 100}
!2 = !{ptr @_ZN1B1fEv}
