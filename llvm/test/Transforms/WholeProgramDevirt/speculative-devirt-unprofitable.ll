; RUN: opt -S -passes=wholeprogramdevirt -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

; Check that speculative devirtualization doesn't happen when all of the potential
; targets are ignored because of the profitability checks (as both of them are
; unreachable in this case).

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
  %5 = call i32 %4(ptr %p)
  ret i32 %5
}

define i32 @_ZN1A1fEv(ptr %this) { unreachable }
define i32 @_ZN1B1fEv(ptr %this) { unreachable }

!0 = !{i64 16, !"_ZTS1A"}
