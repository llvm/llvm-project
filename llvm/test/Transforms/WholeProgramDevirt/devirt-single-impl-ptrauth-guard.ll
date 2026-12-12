; RUN: opt -S -passes='assign-guid,wholeprogramdevirt' -devirtualize-speculatively %s | FileCheck %s --check-prefix=GUARD
; RUN: opt -S -passes='assign-guid,wholeprogramdevirt' -whole-program-visibility -wholeprogramdevirt-check=fallback %s | FileCheck %s --check-prefix=GUARD
; RUN: opt -S -passes='assign-guid,wholeprogramdevirt' -whole-program-visibility %s | FileCheck %s --check-prefix=DIRECT

; When the devirtualized call is guarded, a call with a ptrauth bundle is only
; devirtualized if its discriminator is a constant, so that the guard can
; compare the called value with the signed target. Unguarded devirtualization
; doesn't need the discriminator.

@vt = constant [1 x ptr] [ptr @func1], !type !0

define i32 @func1(ptr %this) {
  ret i32 1
}

; GUARD-LABEL: define i32 @call_constant_disc(
; GUARD: [[COND:%.*]] = icmp eq ptr %fptr, ptrauth (ptr @func1, i32 0, i64 1234)
; GUARD: br i1 [[COND]], label %if.true.direct_targ, label %if.false.orig_indirect
; GUARD: if.true.direct_targ:
; GUARD-NEXT: call i32 @func1(ptr %obj){{$}}
; GUARD: if.false.orig_indirect:
; GUARD-NEXT: call i32 %fptr(ptr %obj) [ "ptrauth"(i32 0, i64 1234) ]
; DIRECT-LABEL: define i32 @call_constant_disc(
; DIRECT: call i32 @func1(ptr %obj){{$}}
define i32 @call_constant_disc(ptr %obj) {
  %vtable = load ptr, ptr %obj
  %p = call i1 @llvm.type.test(ptr %vtable, metadata !"typeid")
  call void @llvm.assume(i1 %p)
  %fptr = load ptr, ptr %vtable
  %result = call i32 %fptr(ptr %obj) [ "ptrauth"(i32 0, i64 1234) ]
  ret i32 %result
}

; The discriminator is blended with the vtable slot address, as for a C++
; virtual call.
; GUARD-LABEL: define i32 @call_blended_disc(
; GUARD-NOT: if.true.direct_targ
; GUARD: call i32 %fptr(ptr %obj) [ "ptrauth"(i32 0, i64 %disc) ]
; GUARD-NEXT: ret i32
; DIRECT-LABEL: define i32 @call_blended_disc(
; DIRECT: call i32 @func1(ptr %obj){{$}}
define i32 @call_blended_disc(ptr %obj) {
  %vtable = load ptr, ptr %obj
  %p = call i1 @llvm.type.test(ptr %vtable, metadata !"typeid")
  call void @llvm.assume(i1 %p)
  %fptr = load ptr, ptr %vtable
  %addr = ptrtoint ptr %vtable to i64
  %disc = call i64 @llvm.ptrauth.blend(i64 %addr, i64 1234)
  %result = call i32 %fptr(ptr %obj) [ "ptrauth"(i32 0, i64 %disc) ]
  ret i32 %result
}

declare i1 @llvm.type.test(ptr, metadata)
declare void @llvm.assume(i1)
declare i64 @llvm.ptrauth.blend(i64, i64)

!0 = !{i32 0, !"typeid"}
