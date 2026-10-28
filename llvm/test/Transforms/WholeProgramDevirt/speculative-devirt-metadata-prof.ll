; RUN: opt -S -passes=wholeprogramdevirt -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

; Check that speculative devirtualization doesn't devirtualize calls which have
; !prof and !callees metadata.

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

; CHECK-NOT: speculative: devirtualized a call

@_ZTV1A = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A1fEv] }, !type !0
@_ZTV1B = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1B1fEv] }, !type !0

define i32 @test(ptr %p) {
; CHECK-NOT: call i32 @_ZN1A1fEv(
; CHECK-NOT: call i32 @_ZN1B1fEv(
entry:
  %2 = load ptr, ptr %p
  %3 = call i1 @llvm.public.type.test(ptr %2, metadata !"_ZTS1A")
  call void @llvm.assume(i1 %3)
  %4 = load ptr, ptr %2
  %5 = call i32 %4(ptr %p), !prof !1, !callees !2
  ret i32 %5
}

define i32 @_ZN1A1fEv(ptr %this) { ret i32 0 }
define i32 @_ZN1B1fEv(ptr %this) { ret i32 0 }

!0 = !{i64 16, !"_ZTS1A"}
!1 = !{!"VP", i32 0, i64 100, i64 4591355986379362604, i64 100}
!2 = !{ptr @_ZN1B1fEv}
