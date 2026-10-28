; RUN: opt -S -passes=wholeprogramdevirt -devirtualize-speculatively -wholeprogramdevirt-max-speculative-targets=2 -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

; Check that function aliases are handled properly during the profitability
; checks for speculative devirtualization. Since one of the target aliases
; alias an unreachable function here, it shouldn't be considered for speculative
; devirtualization.

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

; CHECK: speculative: devirtualized a call to _ZN1A1fEv{{$}}

@_ZTV1A = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1A1fEv_alias] }, !type !0
@_ZTV1B = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @_ZN1B1fEv_alias] }, !type !0

define i32 @test(ptr %p) {
; CHECK:     call i32 @_ZN1A1fEv
; CHECK-NOT: call i32 @_ZN1B1fEv
entry:
  %2 = load ptr, ptr %p
  %3 = call i1 @llvm.public.type.test(ptr %2, metadata !"_ZTS1A")
  call void @llvm.assume(i1 %3)
  %4 = load ptr, ptr %2
  %5 = call i32 %4(ptr %p)
  ret i32 %5
}

define i32 @_ZN1A1fEv(ptr %this) { ret i32 0 }
define i32 @_ZN1B1fEv(ptr %this) { unreachable }

@_ZN1A1fEv_alias = alias i32 (ptr), ptr @_ZN1A1fEv
@_ZN1B1fEv_alias = alias i32 (ptr), ptr @_ZN1B1fEv

!0 = !{i64 16, !"_ZTS1A"}
