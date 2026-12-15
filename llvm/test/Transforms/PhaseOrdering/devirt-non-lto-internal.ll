; RUN: opt -S -passes='default<O3>' -enable-devirtualize-speculatively -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

; Check that devirtualizing a call to an internal target will not cause that
; function to be promoted to external or renamed in the non-lto pipeline.

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

; CHECK: devirtualized a call to _ZN1A1fEv

@_ZTV1A = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A1fEv] }, !type !0, !vcall_visibility !1

define i32 @test_internal_vcall(ptr %obj) {
; CHECK-LABEL: define i32 @test_internal_vcall(
; CHECK:         call i32 @_ZN1A1fEv(
  %vptr = load ptr, ptr %obj
  %1 = call i1 @llvm.public.type.test(ptr %vptr, metadata !"_ZTS1A")
  call void @llvm.assume(i1 %1)
  %fptr = load ptr, ptr %vptr
  %result = call i32 %fptr(ptr %obj)
  ret i32 %result
}

; CHECK-LABEL: define internal{{.*}} i32 @_ZN1A1fEv(
define internal i32 @_ZN1A1fEv(ptr %this) noinline {
  store i32 0, ptr %this
  ret i32 0
}

declare i1 @llvm.public.type.test(ptr, metadata)
declare void @llvm.assume(i1)

!0 = !{i64 16, !"_ZTS1A"}
!1 = !{i64 1}
