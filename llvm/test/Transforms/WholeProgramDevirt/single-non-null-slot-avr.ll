; RUN: opt -S -passes=wholeprogramdevirt -whole-program-visibility -pass-remarks=wholeprogramdevirt %s 2>&1 | FileCheck %s

target datalayout = "e-P1-p:16:8-i8:8-i16:8-i32:8-i64:8-f32:8-f64:8-n8:16-a:8"
target triple = "avr"

; On AVR the program address space is 1, and address 0 in it is a valid function address.

; CHECK: remark: <unknown>:0:0: single-impl: devirtualized a call to vf2
; CHECK: remark: <unknown>:0:0: devirtualized vf2
; CHECK-NOT: devirtualized

@vtable1 = constant { [1 x ptr addrspace(1)] } zeroinitializer, !type !0
@vtable2 = constant { [1 x ptr addrspace(1)] } { [1 x ptr addrspace(1)] [ptr addrspace(1) @vf1] }, !type !0

; Without a null slot the call is devirtualized.
@vtable3 = constant { [1 x ptr addrspace(1)] } { [1 x ptr addrspace(1)] [ptr addrspace(1) @vf2] }, !type !1

define internal void @vf1(ptr %this) addrspace(1) {
  ret void
}

define internal void @vf2(ptr %this) addrspace(1) {
  ret void
}

; CHECK-LABEL: define void @null_slot(
define void @null_slot(ptr %obj) addrspace(1) {
  %vtable = load ptr, ptr %obj
  %p = call i1 @llvm.type.test(ptr %vtable, metadata !"typeid1")
  call void @llvm.assume(i1 %p)
  %fptr = load ptr addrspace(1), ptr %vtable
  ; CHECK: call addrspace(1) void %fptr(ptr %obj)
  call addrspace(1) void %fptr(ptr %obj)
  ret void
}

; CHECK-LABEL: define void @no_null_slot(
define void @no_null_slot(ptr %obj) addrspace(1) {
  %vtable = load ptr, ptr %obj
  %p = call i1 @llvm.type.test(ptr %vtable, metadata !"typeid2")
  call void @llvm.assume(i1 %p)
  %fptr = load ptr addrspace(1), ptr %vtable
  ; CHECK: call addrspace(1) void @vf2(ptr %obj)
  call addrspace(1) void %fptr(ptr %obj)
  ret void
}

!0 = !{i64 0, !"typeid1"}
!1 = !{i64 0, !"typeid2"}
