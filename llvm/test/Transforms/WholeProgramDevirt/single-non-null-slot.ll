; RUN: opt -S -passes=wholeprogramdevirt -whole-program-visibility -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

; Calling a NULL function pointer is UB, so a NULL slot is not a call target.
; If all but one candidate are NULL, virtual calls should be devirtualized to the 
; one remaining candidate.

; CHECK: remark: <unknown>:0:0: single-impl: devirtualized a call to vf1
; CHECK: remark: <unknown>:0:0: devirtualized vf1
; CHECK-NOT: devirtualized

@vtable1 = constant <{ [8 x i8] }> zeroinitializer, !type !0
@vtable2 = constant { [1 x ptr] } { [1 x ptr] [ptr @vf1] }, !type !0

; A slot that is neither null nor a function still prevents devirtualization.
@vtable3 = constant { [1 x ptr] } { [1 x ptr] [ptr inttoptr (i64 1 to ptr)] }, !type !1
@vtable4 = constant { [1 x ptr] } { [1 x ptr] [ptr @vf2] }, !type !1

; A null slot is a possible call target when a caller uses null_pointer_is_valid.
@vtable5 = constant <{ [8 x i8] }> zeroinitializer, !type !2
@vtable6 = constant { [1 x ptr] } { [1 x ptr] [ptr @vf1] }, !type !2

; A relative slot of 0 does not hold a null pointer.
@vtable7 = constant { [2 x i32] } zeroinitializer, align 4, !type !3
@vtable8 = constant { [2 x i32] } { [2 x i32] [
  i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @vf1 to i64), i64 ptrtoint (ptr @vtable8 to i64)) to i32),
  i32 0
] }, align 4, !type !3

define internal void @vf1(ptr %this) {
  ret void
}

define internal void @vf2(ptr %this) {
  ret void
}

; CHECK-LABEL: define void @null_slot(
define void @null_slot(ptr %obj) {
  %vtable = load ptr, ptr %obj
  %pair = call { ptr, i1 } @llvm.type.checked.load(ptr %vtable, i32 0, metadata !"typeid1")
  %fptr = extractvalue { ptr, i1 } %pair, 0
  ; This call got devirtualized.
  ; CHECK: call void @vf1(ptr %obj)
  call void %fptr(ptr %obj)
  ret void
}

; CHECK-LABEL: define void @not_a_function(
define void @not_a_function(ptr %obj) {
  %vtable = load ptr, ptr %obj
  %pair = call { ptr, i1 } @llvm.type.checked.load(ptr %vtable, i32 0, metadata !"typeid2")
  %fptr = extractvalue { ptr, i1 } %pair, 0
  ; CHECK: call void %{{.*}}(ptr %obj)
  call void %fptr(ptr %obj)
  ret void
}

; CHECK-LABEL: define void @null_pointer_is_valid(
define void @null_pointer_is_valid(ptr %obj) null_pointer_is_valid {
  %vtable = load ptr, ptr %obj
  %pair = call { ptr, i1 } @llvm.type.checked.load(ptr %vtable, i32 0, metadata !"typeid3")
  %fptr = extractvalue { ptr, i1 } %pair, 0
  ; CHECK: call void %{{.*}}(ptr %obj)
  call void %fptr(ptr %obj)
  ret void
}

; CHECK-LABEL: define void @relative(
define void @relative(ptr %obj) {
  %vtable = load ptr, ptr %obj
  %pair = call { ptr, i1 } @llvm.type.checked.load.relative(ptr %vtable, i32 0, metadata !"typeid4")
  %fptr = extractvalue { ptr, i1 } %pair, 0
  ; CHECK: call void %{{.*}}(ptr %obj)
  call void %fptr(ptr %obj)
  ret void
}

!0 = !{i64 0, !"typeid1"}
!1 = !{i64 0, !"typeid2"}
!2 = !{i64 0, !"typeid3"}
!3 = !{i64 0, !"typeid4"}
