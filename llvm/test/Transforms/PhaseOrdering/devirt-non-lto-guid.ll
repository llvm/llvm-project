; RUN: opt -S -passes='default<O3>' -enable-devirtualize-speculatively \
; RUN:   -wholeprogramdevirt-check=fallback -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

; Check that the non-LTO O3 pipeline assigns GUIDs before WPD uses the value
; profile to compute branch weights for single-implementation fallback checking.

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

; CHECK: devirtualized a call to _ZN1A1fEv

@_ZTV1A = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A1fEv] }, !type !0, !vcall_visibility !1

define i32 @test_branch_weights(ptr %obj) {
; CHECK-LABEL: define i32 @test_branch_weights(
; CHECK:         [[COND:%.*]] = icmp eq ptr {{%.*}}, @_ZN1A1fEv
; CHECK-NEXT:    br i1 [[COND]], label %if.true.direct_targ, label %if.false.orig_indirect, !prof ![[WEIGHTS:[0-9]+]]
  %vptr = load ptr, ptr %obj
  %1 = call i1 @llvm.type.test(ptr %vptr, metadata !"_ZTS1A")
  call void @llvm.assume(i1 %1)
  %fptr = load ptr, ptr %vptr
  %result = call i32 %fptr(ptr %obj), !prof !2
  ret i32 %result
}

define i32 @_ZN1A1fEv(ptr %this) noinline {
  store i32 0, ptr %this
  ret i32 0
}

declare i1 @llvm.type.test(ptr, metadata)
declare void @llvm.assume(i1)

; CHECK: ![[WEIGHTS]] = !{!"branch_weights", i32 40, i32 60}

!0 = !{i64 16, !"_ZTS1A"}
!1 = !{i64 1}
!2 = !{!"VP", i32 0, i64 100, i64 -7957460633321833254, i64 40}
