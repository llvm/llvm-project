; Test branch weights and block frequencies after complete unrolling, for edges
; that lead to the exit that the trip count decides.  Complete unrolling clones
; the loop body, with its branch weights, into every iteration.  Once the final
; iteration reaches the exit that the trip count decides (at the latch or the
; header), it always takes it, so the weights of edges leading there must
; reflect how often that exit was taken, not how often the loop continued.

; RUN: opt < %s -S -passes='loop(loop-unroll-full)' | FileCheck %s
; RUN: opt < %s -disable-output -passes='function(loop(loop-unroll-full),print<block-freq>)' 2>&1 | FileCheck %s --check-prefix=BFI
; RUN: opt < %s -disable-output -passes='function(loop(loop-unroll-full),simplifycfg,print<block-freq>)' 2>&1 | FileCheck %s --check-prefix=BFI-CFG

declare void @abort() noreturn nounwind
declare void @do_job(i64)

; A search over two slots, inside a loop that never returns. The search never
; ran out of slots, so the final iteration must not branch to the abort, and
; the frequencies of the enclosing loop must survive the unroll.
define void @latch_exit_never_taken(ptr %slots, ptr %flag) !prof !0 {
; CHECK-LABEL: @latch_exit_never_taken(
; CHECK:         br i1 %busy, label %latch, label %found, !prof [[ANY_SLOT:![0-9]+]]
; CHECK:         br i1 %busy.1, label %latch.1, label %found, !prof [[LAST_SLOT:![0-9]+]]
;
entry:
  br label %outer

outer:
  %v = load volatile i8, ptr %flag, align 1
  %has_work = icmp ne i8 %v, 0
  br i1 %has_work, label %search, label %outer, !prof !1

search:
  br label %inner

inner:
  %i = phi i64 [ 0, %search ], [ %i.next, %latch ]
  %p = getelementptr inbounds i8, ptr %slots, i64 %i
  %b = load i8, ptr %p, align 1
  %busy = icmp ne i8 %b, 0
  br i1 %busy, label %latch, label %found, !prof !2

latch:
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 2
  br i1 %more, label %inner, label %none, !prof !3

found:
  store i8 1, ptr %p, align 1
  call void @do_job(i64 %i)
  br label %outer

none:
  call void @abort()
  unreachable
}

; BFI-LABEL: block-frequency-info: latch_exit_never_taken
; BFI:         - found: {{.*}} count = {{[0-9]{10,}$}}
; BFI-LABEL: block-frequency-info: consistent_weights

; Weights that agree with the recorded latch exits, as when each slot is busy
; with the same probability: every iteration keeps them.
define void @consistent_weights(ptr %slots) {
; CHECK-LABEL: @consistent_weights(
; CHECK:         br i1 %busy, label %latch, label %found, !prof [[PER_SLOT:![0-9]+]]
; CHECK:         br i1 %busy.1, label %latch.1, label %found, !prof [[PER_SLOT]]
; CHECK:         br i1 %busy.2, label %latch.2, label %found, !prof [[PER_SLOT]]
; CHECK:         br i1 %busy.3, label %latch.3, label %found, !prof [[PER_SLOT]]
;
entry:
  br label %inner

inner:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %p = getelementptr inbounds i8, ptr %slots, i64 %i
  %b = load i8, ptr %p, align 1
  %busy = icmp ne i8 %b, 0
  br i1 %busy, label %latch, label %found, !prof !4

latch:
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 4
  br i1 %more, label %inner, label %none, !prof !5

found:
  call void @do_job(i64 %i)
  ret void

none:
  ret void
}

; The latch exited in 1000 of 730084 visits (both slots busy). The final
; iteration's latch edge keeps that share of its visits instead of the 22.9% of
; the copied weights.
define void @latch_exit_rarely_taken(ptr %slots) {
; CHECK-LABEL: @latch_exit_rarely_taken(
; CHECK:         br i1 %busy, label %latch, label %found, !prof [[ANY_SLOT]]
; CHECK:         br i1 %busy.1, label %latch.1, label %found, !prof [[RARE_LAST_SLOT:![0-9]+]]
;
entry:
  br label %inner

inner:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %p = getelementptr inbounds i8, ptr %slots, i64 %i
  %b = load i8, ptr %p, align 1
  %busy = icmp ne i8 %b, 0
  br i1 %busy, label %latch, label %found, !prof !2

latch:
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 2
  br i1 %more, label %inner, label %none, !prof !6

found:
  call void @do_job(i64 %i)
  ret void

none:
  call void @abort()
  unreachable
}

; A latch exit that was never taken stays never taken, even if another branch
; in the loop has no weights.
define void @latch_exit_never_taken_partial_weights(ptr %slots, i1 %c) {
; CHECK-LABEL: @latch_exit_never_taken_partial_weights(
; CHECK:         br i1 %busy, label %latch, label %found, !prof [[ANY_SLOT]]
; CHECK:         br i1 %busy.1, label %latch.1, label %found, !prof [[LAST_SLOT]]
;
entry:
  br label %inner

inner:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  br i1 %c, label %left, label %right

left:
  call void @do_job(i64 0)
  br label %check

right:
  call void @do_job(i64 1)
  br label %check

check:
  %p = getelementptr inbounds i8, ptr %slots, i64 %i
  %b = load i8, ptr %p, align 1
  %busy = icmp ne i8 %b, 0
  br i1 %busy, label %latch, label %found, !prof !2

latch:
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 2
  br i1 %more, label %inner, label %none, !prof !3

found:
  call void @do_job(i64 %i)
  ret void

none:
  call void @abort()
  unreachable
}

; The same search with the trip count decided by the header and a latch that
; does not exit, as `while let Some(x) = iter.next()` is before rotation. The
; second slot's busy edge leads to the final header, which always exits.
define void @header_exit_never_taken(ptr %slots) {
; CHECK-LABEL: @header_exit_never_taken(
; CHECK:         br i1 %busy, label %{{.*}}, label %found, !prof [[ANY_SLOT]]
; CHECK:         br i1 %busy.1, label %{{.*}}, label %found, !prof [[LAST_SLOT]]
;
entry:
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %done = icmp eq i64 %i, 2
  br i1 %done, label %none, label %body, !prof !7

body:
  %p = getelementptr inbounds i8, ptr %slots, i64 %i
  %b = load i8, ptr %p, align 1
  %busy = icmp ne i8 %b, 0
  br i1 %busy, label %latch, label %found, !prof !2

latch:
  %i.next = add nuw nsw i64 %i, 1
  br label %header

found:
  call void @do_job(i64 %i)
  ret void

none:
  call void @abort()
  unreachable
}

; The shape `iter().all()` and `iter().find()` have when unrolled: the header
; decides the trip count, and the latch takes the early exit.  The second
; slot's busy edge leads to the final header, which always exits, so it is
; never taken.  The first latch then gets the probability that keeps the
; original total frequency of the loop body: 729084 / 2457600, the probability
; that the first slot is busy.  (Without the final exit's weights, both latches
; would get the same probability, about 24%.)
define void @header_exit_exiting_latch(ptr %slots) {
; CHECK-LABEL: @header_exit_exiting_latch(
; CHECK:         br i1 %busy, label %header.1, label %found, !prof [[FIRST_OF_TWO:![0-9]+]]
; CHECK:         br i1 %busy.1, label %header.2, label %found, !prof [[NEVER:![0-9]+]]
;
entry:
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %done = icmp eq i64 %i, 2
  br i1 %done, label %none, label %latch, !prof !7

latch:
  %p = getelementptr inbounds i8, ptr %slots, i64 %i
  %b = load i8, ptr %p, align 1
  %i.next = add nuw nsw i64 %i, 1
  %busy = icmp ne i8 %b, 0
  br i1 %busy, label %header, label %found, !prof !2

found:
  call void @do_job(i64 %i)
  ret void

none:
  call void @abort()
  unreachable
}

; The same search in a loop that never returns, aborting when no slot is free.
; BlockFrequencyInfo derives the outer loop's trip count from the probability of
; reaching the abort, so the job path's frequency must stay high.
define void @poll_header_exit_exiting_latch(ptr %slots, ptr %flag) !prof !0 {
entry:
  br label %outer

outer:
  %v = load volatile i8, ptr %flag, align 1
  %has_work = icmp ne i8 %v, 0
  br i1 %has_work, label %search, label %outer, !prof !1

search:
  br label %header

header:
  %i = phi i64 [ 0, %search ], [ %i.next, %latch ]
  %done = icmp eq i64 %i, 2
  br i1 %done, label %none, label %latch, !prof !7

latch:
  %p = getelementptr inbounds i8, ptr %slots, i64 %i
  %b = load i8, ptr %p, align 1
  %i.next = add nuw nsw i64 %i, 1
  %busy = icmp ne i8 %b, 0
  br i1 %busy, label %header, label %found, !prof !2

found:
  store i8 1, ptr %p, align 1
  call void @do_job(i64 %i)
  br label %outer

none:
  call void @abort()
  unreachable
}

; BFI-CFG-LABEL: block-frequency-info: poll_header_exit_exiting_latch
; BFI-CFG:         - found: {{.*}} count = {{[0-9]{10,}$}}

; CHECK: [[ANY_SLOT]] = !{!"branch_weights", i32 729084, i32 2457600}
; CHECK: [[LAST_SLOT]] = !{!"branch_weights", i32 0, i32 2457600}
; CHECK: [[PER_SLOT]] = !{!"branch_weights", i32 30951, i32 3439}
; CHECK: [[RARE_LAST_SLOT]] = !{!"branch_weights", i32 3375, i32 2457600}
; CHECK: [[FIRST_OF_TWO]] = !{!"branch_weights", i32 637083320, i32 1510400328}
; CHECK: [[NEVER]] = !{!"branch_weights", i32 0, i32 -2147483648}

!0 = !{!"function_entry_count", i64 1}
!1 = !{!"branch_weights", i32 2457600, i32 300000000}
!2 = !{!"branch_weights", i32 729084, i32 2457600}
!3 = !{!"branch_weights", i32 729084, i32 0}
!4 = !{!"branch_weights", i32 30951, i32 3439}
!5 = !{!"branch_weights", i32 24390, i32 6561}
!6 = !{!"branch_weights", i32 729084, i32 1000}
!7 = !{!"branch_weights", i32 0, i32 3186684}
