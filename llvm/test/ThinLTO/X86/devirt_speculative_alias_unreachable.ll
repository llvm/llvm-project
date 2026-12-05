; REQUIRES: x86-registered-target

; Check that function aliases are handled properly during the profitability
; checks for speculative devirtualization. Since one of the target aliases
; alias an unreachable function here, it shouldn't be considered for speculative
; devirtualization.

; Index based WPD
; RUN: opt -passes=assign-guid -thinlto-bc -o %t2.o %s
; RUN: llvm-lto2 run %t2.o -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -save-temps -pass-remarks=. \
; RUN:   -o %t3 \
; RUN:   -r=%t2.o,test,px \
; RUN:   -r=%t2.o,_ZN1A1fEv,p \
; RUN:   -r=%t2.o,_ZN1B1fEv,p \
; RUN:   -r=%t2.o,_ZN1A1fEv_alias,p \
; RUN:   -r=%t2.o,_ZN1B1fEv_alias,p \
; RUN:   -r=%t2.o,_ZTV1A,px \
; RUN:   -r=%t2.o,_ZTV1B,px 2>&1 | FileCheck %s --check-prefix=REMARK
; RUN: llvm-dis %t3.1.4.opt.bc -o - | FileCheck %s

; Hybrid WPD
; RUN: opt -passes=assign-guid -thinlto-bc -thinlto-split-lto-unit -o %t2.o %s
; RUN: llvm-lto2 run %t2.o -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -save-temps -pass-remarks=. \
; RUN:   -o %t3 \
; RUN:   -r=%t2.o,test,px \
; RUN:   -r=%t2.o,_ZN1A1fEv,p \
; RUN:   -r=%t2.o,_ZN1B1fEv,p \
; RUN:   -r=%t2.o,_ZN1A1fEv_alias \
; RUN:   -r=%t2.o,_ZN1B1fEv_alias \
; RUN:   -r=%t2.o,_ZN1A1fEv_alias,p \
; RUN:   -r=%t2.o,_ZN1B1fEv_alias,p \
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
; RUN:   -r=%t4.o,_ZN1A1fEv_alias,p \
; RUN:   -r=%t4.o,_ZN1B1fEv_alias,p \
; RUN:   -r=%t4.o,_ZTV1A,px \
; RUN:   -r=%t4.o,_ZTV1B,px 2>&1 | FileCheck %s --check-prefix=REMARK
; RUN: llvm-dis %t5.0.4.opt.bc -o - | FileCheck %s --check-prefix=REGULAR-LTO

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-grtev4-linux-gnu"

; REMARK: speculative: devirtualized a call to _ZN1A1fEv{{$}}

@_ZTV1A = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A1fEv_alias] }, !type !0
@_ZTV1B = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1B1fEv_alias] }, !type !0

define i32 @test(ptr %p) {
; CHECK:     icmp eq ptr %{{.*}}, @_ZN1A1fEv
; CHECK-NOT: icmp eq ptr %{{.*}}, @_ZN1B1fEv

; REGULAR-LTO:     icmp eq ptr %{{.*}}, getelementptr {{.*}} (i8, ptr @_ZTV1A, i64 16)
; REGULAR-LTO-NOT: icmp eq ptr %{{.*}}, getelementptr {{.*}} (i8, ptr @_ZTV1B, i64 16)
entry:
  %0 = load ptr, ptr %p
  %1 = call i1 @llvm.public.type.test(ptr %0, metadata !"_ZTS1A")
  call void @llvm.assume(i1 %1)
  %2 = load ptr, ptr %0
  %3 = call i32 %2(ptr %p)
  ret i32 %3
}

define i32 @_ZN1A1fEv(ptr %this) { ret i32 12 }
define i32 @_ZN1B1fEv(ptr %this) { unreachable }

@_ZN1A1fEv_alias = alias i32 (ptr), ptr @_ZN1A1fEv
@_ZN1B1fEv_alias = alias i32 (ptr), ptr @_ZN1B1fEv

declare i1 @llvm.public.type.test(ptr, metadata)

!0 = !{i64 16, !"_ZTS1A"}
