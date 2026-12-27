; RUN: opt < %s -passes=tsan -S | FileCheck %s
; RUN: opt < %s -passes=tsan -tsan-omit-covered-reads=0 -S | FileCheck %s --check-prefix=OFF
; RUN: opt < %s -passes=tsan -tsan-distinguish-volatile -S | FileCheck %s --check-prefix=OFF
; RUN: opt < %s -passes=tsan -tsan-compound-read-before-write -S | FileCheck %s --check-prefix=OFF

; A read needs no check when an earlier access in the same basic block, with
; no call or atomic access between them, checks the same address and covers
; all of its bytes within one shadow cell. The rule is off with
; -tsan-distinguish-volatile and -tsan-compound-read-before-write, whose entry
; points only KCSAN implements.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v64:64:64-v128:128:128-a0:0:64-s0:64:64-f80:128:128-n8:16:32:64-S128"

declare void @foo()

define i32 @read_after_write(ptr %p) nounwind uwtable sanitize_thread {
  store i32 1, ptr %p, align 4
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; CHECK-LABEL: define i32 @read_after_write(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK-NOT:   call void @__tsan_read4
; CHECK:       ret i32
; OFF-LABEL:   define i32 @read_after_write(
; OFF:         call void @__tsan_write4(ptr %p)
; OFF:         call void @__tsan_read4(ptr %p)

define i32 @read_after_read(ptr %p) nounwind uwtable sanitize_thread {
  %a = load i32, ptr %p, align 4
  %b = load i32, ptr %p, align 4
  %r = add i32 %a, %b
  ret i32 %r
}
; CHECK-LABEL: define i32 @read_after_read(
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK-NOT:   call void @__tsan_read4
; CHECK:       ret i32
; OFF-LABEL:   define i32 @read_after_read(
; OFF:         call void @__tsan_read4(ptr %p)
; OFF:         call void @__tsan_read4(ptr %p)

; A store through another pointer keeps the second load alive after
; optimization, but it does not synchronize.
define i32 @store_between(ptr %p, ptr %q) nounwind uwtable sanitize_thread {
  %a = load i32, ptr %p, align 4
  store i32 1, ptr %q, align 4
  %b = load i32, ptr %p, align 4
  %r = add i32 %a, %b
  ret i32 %r
}
; CHECK-LABEL: define i32 @store_between(
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK:       call void @__tsan_write4(ptr %q)
; CHECK-NOT:   call void @__tsan_read4
; CHECK:       ret i32
; OFF-LABEL:   define i32 @store_between(
; OFF:         call void @__tsan_read4(ptr %p)
; OFF:         call void @__tsan_write4(ptr %q)
; OFF:         call void @__tsan_read4(ptr %p)

define i32 @wider_covers_narrower(ptr %p) nounwind uwtable sanitize_thread {
  %a = load i64, ptr %p, align 8
  %b = load i32, ptr %p, align 8
  %t = trunc i64 %a to i32
  %r = add i32 %t, %b
  ret i32 %r
}
; CHECK-LABEL: define i32 @wider_covers_narrower(
; CHECK:       call void @__tsan_read8(ptr %p)
; CHECK-NOT:   call void @__tsan_read4
; CHECK:       ret i32
; OFF-LABEL:   define i32 @wider_covers_narrower(
; OFF:         call void @__tsan_read8(ptr %p)
; OFF:         call void @__tsan_read4(ptr %p)

define i32 @vector_covers_scalar(ptr %p) nounwind uwtable sanitize_thread {
  %a = load <2 x i32>, ptr %p, align 8
  %b = load i32, ptr %p, align 8
  %e = extractelement <2 x i32> %a, i32 1
  %r = add i32 %e, %b
  ret i32 %r
}
; CHECK-LABEL: define i32 @vector_covers_scalar(
; CHECK:       call void @__tsan_read8(ptr %p)
; CHECK-NOT:   call void @__tsan_read4
; CHECK:       ret i32
; OFF-LABEL:   define i32 @vector_covers_scalar(
; OFF:         call void @__tsan_read8(ptr %p)
; OFF:         call void @__tsan_read4(ptr %p)

define i1 @bool_after_bool(ptr %p) nounwind uwtable sanitize_thread {
  %a = load i1, ptr %p, align 1
  %b = load i1, ptr %p, align 1
  %r = and i1 %a, %b
  ret i1 %r
}
; CHECK-LABEL: define i1 @bool_after_bool(
; CHECK:       call void @__tsan_read1(ptr %p)
; CHECK-NOT:   call void @__tsan_read1
; CHECK:       ret i1
; OFF-LABEL:   define i1 @bool_after_bool(
; OFF:         call void @__tsan_read1(ptr %p)
; OFF:         call void @__tsan_read1(ptr %p)

; Writes are never omitted.
define void @write_after_write(ptr %p) nounwind uwtable sanitize_thread {
  store i32 1, ptr %p, align 4
  store i32 2, ptr %p, align 4
  ret void
}
; CHECK-LABEL: define void @write_after_write(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       ret void

; The window is one iteration of a single-block loop.
define i32 @single_block_loop(ptr %p, i32 %n) nounwind uwtable sanitize_thread {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi i32 [ 0, %entry ], [ %s.next, %loop ]
  %a = load i32, ptr %p, align 4
  %b = load i32, ptr %p, align 4
  %ab = add i32 %a, %b
  %s.next = add i32 %s, %ab
  %i.next = add i32 %i, 1
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i32 %s.next
}
; CHECK-LABEL: define i32 @single_block_loop(
; CHECK:       loop:
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK-NOT:   call void @__tsan_read4
; CHECK:       exit:

; Without -tsan-distinguish-volatile a volatile access is checked as a plain one.
define i32 @volatile_after_volatile(ptr %p) nounwind uwtable sanitize_thread {
  %a = load volatile i32, ptr %p, align 4
  %b = load volatile i32, ptr %p, align 4
  %r = add i32 %a, %b
  ret i32 %r
}
; CHECK-LABEL: define i32 @volatile_after_volatile(
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK-NOT:   call void @__tsan_read4
; CHECK:       ret i32
; OFF-LABEL:   define i32 @volatile_after_volatile(
; OFF:         call void @__tsan_{{(volatile_)?}}read4(ptr %p)
; OFF:         call void @__tsan_{{(volatile_)?}}read4(ptr %p)

; A later read stays covered when an access between them has another size.
define i32 @chain(ptr %p) nounwind uwtable sanitize_thread {
  %a = load i64, ptr %p, align 8
  %b = load i32, ptr %p, align 8
  %c = load i16, ptr %p, align 8
  %t = trunc i64 %a to i32
  %e = zext i16 %c to i32
  %s = add i32 %t, %b
  %r = add i32 %s, %e
  ret i32 %r
}
; CHECK-LABEL: define i32 @chain(
; CHECK:       call void @__tsan_read8(ptr %p)
; CHECK-NOT:   call void @__tsan_read{{[0-9]+}}(
; CHECK:       ret i32
; OFF-LABEL:   define i32 @chain(
; OFF:         call void @__tsan_read8(ptr %p)
; OFF:         call void @__tsan_read4(ptr %p)
; OFF:         call void @__tsan_read2(ptr %p)

; Negative cases: the read keeps its check.

define i32 @narrower_does_not_cover(ptr %p) nounwind uwtable sanitize_thread {
  store i8 1, ptr %p, align 4
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; CHECK-LABEL: define i32 @narrower_does_not_cover(
; CHECK:       call void @__tsan_write1(ptr %p)
; CHECK:       call void @__tsan_read4(ptr %p)

define i32 @call_between(ptr %p) nounwind uwtable sanitize_thread {
  store i32 1, ptr %p, align 4
  call void @foo()
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; CHECK-LABEL: define i32 @call_between(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @foo()
; CHECK:       call void @__tsan_read4(ptr %p)

define i32 @atomic_between(ptr %p, ptr %flag) nounwind uwtable sanitize_thread {
  store i32 1, ptr %p, align 4
  %f = load atomic i32, ptr %flag acquire, align 4
  %v = load i32, ptr %p, align 4
  %r = add i32 %v, %f
  ret i32 %r
}
; CHECK-LABEL: define i32 @atomic_between(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call i32 @__tsan_atomic32_load(ptr %flag, i32 2)
; CHECK:       call void @__tsan_read4(ptr %p)

define i32 @fence_between(ptr %p) nounwind uwtable sanitize_thread {
  store i32 1, ptr %p, align 4
  fence acquire
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; CHECK-LABEL: define i32 @fence_between(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_atomic_thread_fence(i32 2)
; CHECK:       call void @__tsan_read4(ptr %p)

; Only the same pointer value counts as the same address.
define i32 @other_pointer_value(ptr %p) nounwind uwtable sanitize_thread {
  %q = getelementptr i8, ptr %p, i64 0
  store i32 1, ptr %p, align 4
  %v = load i32, ptr %q, align 4
  ret i32 %v
}
; CHECK-LABEL: define i32 @other_pointer_value(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_read4(ptr %q)

; An access that may span two shadow cells covers nothing.
define i32 @unaligned_does_not_cover(ptr %p) nounwind uwtable sanitize_thread {
  store i32 1, ptr %p, align 1
  %v = load i32, ptr %p, align 1
  ret i32 %v
}
; CHECK-LABEL: define i32 @unaligned_does_not_cover(
; CHECK:       call void @__tsan_unaligned_write4(ptr %p)
; CHECK:       call void @__tsan_unaligned_read4(ptr %p)

define i32 @other_block(ptr %p) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr %p, align 4
  br label %next
next:
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; CHECK-LABEL: define i32 @other_block(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       next:
; CHECK:       call void @__tsan_read4(ptr %p)

; A vtable pointer load is covered only by another one, so that a race keeps
; its kind in the report. A vtable pointer store covers nothing:
; __tsan_vptr_update leaves the shadow alone when the value does not change.
define ptr @vptr_load_vptr_load(ptr %this) nounwind uwtable sanitize_thread {
  %a = load ptr, ptr %this, align 8, !tbaa !0
  %b = load ptr, ptr %this, align 8, !tbaa !0
  ret ptr %b
}
; CHECK-LABEL: define ptr @vptr_load_vptr_load(
; CHECK:       call void @__tsan_vptr_read(ptr %this)
; CHECK-NOT:   call void @__tsan_vptr_read
; CHECK:       ret ptr
; OFF-LABEL:   define ptr @vptr_load_vptr_load(
; OFF:         call void @__tsan_vptr_read(ptr %this)
; OFF:         call void @__tsan_vptr_read(ptr %this)

define ptr @vptr_load_plain_read(ptr %this) nounwind uwtable sanitize_thread {
  %a = load ptr, ptr %this, align 8, !tbaa !0
  %b = load ptr, ptr %this, align 8
  ret ptr %b
}
; CHECK-LABEL: define ptr @vptr_load_plain_read(
; CHECK:       call void @__tsan_vptr_read(ptr %this)
; CHECK:       call void @__tsan_read8(ptr %this)

define ptr @plain_read_vptr_load(ptr %this) nounwind uwtable sanitize_thread {
  %a = load ptr, ptr %this, align 8
  %b = load ptr, ptr %this, align 8, !tbaa !0
  ret ptr %b
}
; CHECK-LABEL: define ptr @plain_read_vptr_load(
; CHECK:       call void @__tsan_read8(ptr %this)
; CHECK:       call void @__tsan_vptr_read(ptr %this)

define ptr @vptr_store_vptr_load(ptr %this, ptr %v) nounwind uwtable sanitize_thread {
  store ptr %v, ptr %this, align 8, !tbaa !0
  %b = load ptr, ptr %this, align 8, !tbaa !0
  ret ptr %b
}
; CHECK-LABEL: define ptr @vptr_store_vptr_load(
; CHECK:       call void @__tsan_vptr_update(ptr %this, ptr %v)
; CHECK:       call void @__tsan_vptr_read(ptr %this)

!0 = !{!2, !2, i64 0}
!1 = !{!"Simple C/C++ TBAA"}
!2 = !{!"vtable pointer", !1}
