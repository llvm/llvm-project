; RUN: opt < %s -passes=sroa -S | FileCheck %s

; Tests for SROA's propagation of stored values to the loads of an alloca that
; escapes read-only. The lifetime markers of the alloca have to kill the
; propagated values, as they do in mem2reg.

declare void @llvm.lifetime.start.p0(ptr captures(none))
declare void @llvm.lifetime.end.p0(ptr captures(none))

; Reads the pointer, does not write or capture it. The alloca stays in memory,
; but SROA may still propagate the stored values to its loads.
declare void @readOnlyUse(ptr readonly captures(none))

declare i32 @produce()
declare i1 @cond()
declare void @sink(i32)

; The alloca is only initialized on one path through the loop body. Without the
; lifetime markers, SROA propagates the value of the previous iteration into
; the load, through a phi in the loop header. The memory is dead after the
; lifetime.end, so the loop header must not need a phi for it.
define void @lifetime_end_kills_loop_carried_value(i32 %n) {
; CHECK-LABEL: @lifetime_end_kills_loop_carried_value(
; CHECK:       loop:
; CHECK-NEXT:    [[I:%.*]] = phi i32
; CHECK-NEXT:    call void @llvm.lifetime.start.p0(
; CHECK-NOT:     load
; CHECK:         ret void
;
entry:
  %p = alloca i32, align 4
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %use ]
  call void @llvm.lifetime.start.p0(ptr %p)
  %c = call i1 @cond()
  br i1 %c, label %init, label %use

init:
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  br label %use

use:
  %x = load i32, ptr %p, align 4
  call void @readOnlyUse(ptr %p)
  call void @sink(i32 %x)
  call void @llvm.lifetime.end.p0(ptr %p)
  %i.next = add i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Inside the lifetime, the stored value is still propagated to the load. The
; undef definitions that model the lifetime markers must not remain.
define i32 @forwards_value_inside_lifetime() {
; CHECK-LABEL: @forwards_value_inside_lifetime(
; CHECK-NOT:     load
; CHECK-NOT:     undef
; CHECK:         ret i32 [[V:%.*]]
;
entry:
  %p = alloca i32, align 4
  call void @llvm.lifetime.start.p0(ptr %p)
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  call void @readOnlyUse(ptr %p)
  %x = load i32, ptr %p, align 4
  call void @llvm.lifetime.end.p0(ptr %p)
  ret i32 %x
}

; After lifetime.end the memory is undefined, so the load gets undef and not
; the stored value.
define i32 @load_after_lifetime_end_is_undef() {
; CHECK-LABEL: @load_after_lifetime_end_is_undef(
; CHECK-NOT:     load
; CHECK:         ret i32 undef
;
entry:
  %p = alloca i32, align 4
  call void @llvm.lifetime.start.p0(ptr %p)
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  call void @readOnlyUse(ptr %p)
  call void @llvm.lifetime.end.p0(ptr %p)
  %x = load i32, ptr %p, align 4
  ret i32 %x
}

; Without lifetime markers the value of the previous iteration is legitimately
; carried around the loop, so the propagation must keep doing that.
define void @no_markers_keeps_loop_carried_value(i32 %n) {
; CHECK-LABEL: @no_markers_keeps_loop_carried_value(
; CHECK:       loop:
; CHECK-NEXT:    [[CARRIED:%.*]] = phi i32 [ 0, %entry ], [ [[MERGED:%.*]], %use ]
; CHECK-NEXT:    [[I:%.*]] = phi i32
; CHECK:       use:
; CHECK-NEXT:    [[MERGED]] = phi i32 [ %v, %init ], [ [[CARRIED]], %loop ]
; CHECK-NOT:     load
;
entry:
  %p = alloca i32, align 4
  store i32 0, ptr %p, align 4
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %use ]
  %c = call i1 @cond()
  br i1 %c, label %init, label %use

init:
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  br label %use

use:
  %x = load i32, ptr %p, align 4
  call void @readOnlyUse(ptr %p)
  call void @sink(i32 %x)
  %i.next = add i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Before the first store of the lifetime the memory is undefined.
define i32 @load_before_first_store_is_undef() {
; CHECK-LABEL: @load_before_first_store_is_undef(
; CHECK-NOT:     load
; CHECK:         ret i32 undef
;
entry:
  %p = alloca i32, align 4
  call void @llvm.lifetime.start.p0(ptr %p)
  %x = load i32, ptr %p, align 4
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  call void @readOnlyUse(ptr %p)
  call void @llvm.lifetime.end.p0(ptr %p)
  ret i32 %x
}

; Every partition of the alloca is killed by the markers: the load inside the
; lifetime sees the stored value, the one after lifetime.end sees undef.
define i32 @markers_apply_to_every_partition() {
; CHECK-LABEL: @markers_apply_to_every_partition(
; CHECK-NOT:     load
; CHECK:         [[S:%.*]] = add i32 [[V:%.*]], undef
; CHECK-NEXT:    ret i32 [[S]]
;
entry:
  %p = alloca { i32, i32 }, align 4
  %p1 = getelementptr inbounds i8, ptr %p, i64 4
  call void @llvm.lifetime.start.p0(ptr %p)
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  store i32 %v, ptr %p1, align 4
  call void @readOnlyUse(ptr %p)
  %a = load i32, ptr %p, align 4
  call void @llvm.lifetime.end.p0(ptr %p)
  %b = load i32, ptr %p1, align 4
  %s = add i32 %a, %b
  ret i32 %s
}

; The lifetime ends on one path only: the stored value survives on the other.
define i32 @lifetime_end_on_one_path(i1 %c) {
; CHECK-LABEL: @lifetime_end_on_one_path(
; CHECK:       join:
; CHECK-NEXT:    [[X:%.*]] = phi i32 [ [[V:%.*]], %live ], [ undef, %dead ]
; CHECK-NEXT:    ret i32 [[X]]
;
entry:
  %p = alloca i32, align 4
  call void @llvm.lifetime.start.p0(ptr %p)
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  call void @readOnlyUse(ptr %p)
  br i1 %c, label %dead, label %live

dead:
  call void @llvm.lifetime.end.p0(ptr %p)
  br label %join

live:
  br label %join

join:
  %x = load i32, ptr %p, align 4
  ret i32 %x
}

; Accesses of different types are not propagated, with or without markers.
define float @mismatched_types_are_left_alone() {
; CHECK-LABEL: @mismatched_types_are_left_alone(
; CHECK:         [[X:%.*]] = load float, ptr %p, align 4
; CHECK:         ret float [[X]]
;
entry:
  %p = alloca i32, align 4
  call void @llvm.lifetime.start.p0(ptr %p)
  %v = call i32 @produce()
  store i32 %v, ptr %p, align 4
  call void @readOnlyUse(ptr %p)
  %x = load float, ptr %p, align 4
  call void @llvm.lifetime.end.p0(ptr %p)
  ret float %x
}
