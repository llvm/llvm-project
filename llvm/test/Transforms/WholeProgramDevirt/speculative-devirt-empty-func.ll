; RUN: opt -S -passes=wholeprogramdevirt -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

; Check that empty functions are not considered as part of the set of potential
; virtual call targets during speculative devirtualization.

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

; CHECK: speculative: devirtualized a call to _ZN1A1fEv{{$}}

@_ZTV1A = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A1fEv] }, !type !0
@_ZTV1B = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1B1fEv] }, !type !0

define void @test(ptr %p) {
; CHECK:     call void @_ZN1A1fEv(
; CHECK-NOT: call void @_ZN1B1fEv(
entry:
  %2 = load ptr, ptr %p
  %3 = call i1 @llvm.public.type.test(ptr %2, metadata !"_ZTS1A")
  call void @llvm.assume(i1 %3)
  %4 = load ptr, ptr %2
  call void %4(ptr %p)
  ret void
}

define void @_ZN1A1fEv(ptr %this) { ; non-empty target
  store i32 0, ptr %this
  ret void
}

define void @_ZN1B1fEv(ptr %this) { ; empty target
  ret void
}

!0 = !{i64 16, !"_ZTS1A"}
