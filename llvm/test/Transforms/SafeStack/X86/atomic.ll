; RUN: opt -safe-stack -S -mtriple=x86_64-pc-linux-gnu < %s -o - | FileCheck %s
; RUN: opt -passes='require<libcall-lowering-info>,safe-stack' -S -mtriple=x86_64-pc-linux-gnu < %s -o - | FileCheck %s

; The address of the alloca is stored by an atomic exchange.
define void @xchg_address(ptr %p) safestack {
; CHECK-LABEL: define void @xchg_address(
; CHECK: __safestack_unsafe_stack_ptr
  %buf = alloca [4 x i32], align 4
  %old = atomicrmw xchg ptr %p, ptr %buf seq_cst
  ret void
}

define void @cmpxchg_address(ptr %p) safestack {
; CHECK-LABEL: define void @cmpxchg_address(
; CHECK: __safestack_unsafe_stack_ptr
  %buf = alloca [4 x i32], align 4
  %old = cmpxchg ptr %p, ptr null, ptr %buf seq_cst seq_cst
  ret void
}

; The index is not known to be inside of the alloca.
define void @atomicrmw_unknown_index(i64 %idx) safestack {
; CHECK-LABEL: define void @atomicrmw_unknown_index(
; CHECK: __safestack_unsafe_stack_ptr
  %buf = alloca [4 x i32], align 4
  %gep = getelementptr inbounds [4 x i32], ptr %buf, i64 0, i64 %idx
  %old = atomicrmw add ptr %gep, i32 1 seq_cst
  ret void
}

define void @cmpxchg_unknown_index(i64 %idx) safestack {
; CHECK-LABEL: define void @cmpxchg_unknown_index(
; CHECK: __safestack_unsafe_stack_ptr
  %buf = alloca [4 x i32], align 4
  %gep = getelementptr inbounds [4 x i32], ptr %buf, i64 0, i64 %idx
  %old = cmpxchg ptr %gep, i32 0, i32 1 seq_cst seq_cst
  ret void
}

; The access is larger than the alloca.
define void @atomicrmw_too_large() safestack {
; CHECK-LABEL: define void @atomicrmw_too_large(
; CHECK: __safestack_unsafe_stack_ptr
  %x = alloca i32, align 8
  %old = atomicrmw add ptr %x, i64 1 seq_cst
  ret void
}

; Accesses inside of the alloca do not need the unsafe stack.
define i32 @safe() safestack {
; CHECK-LABEL: define i32 @safe(
; CHECK-NOT: __safestack_unsafe_stack_ptr
; CHECK: ret i32
  %buf = alloca [4 x i32], align 4
  %gep = getelementptr inbounds [4 x i32], ptr %buf, i64 0, i64 3
  %old = atomicrmw add ptr %gep, i32 1 seq_cst
  %pair = cmpxchg ptr %buf, i32 0, i32 1 seq_cst seq_cst
  %val = extractvalue { i32, i1 } %pair, 0
  ret i32 %val
}
