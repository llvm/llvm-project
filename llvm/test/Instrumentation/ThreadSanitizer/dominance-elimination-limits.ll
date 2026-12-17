; RUN: opt < %s -passes=tsan -S | FileCheck %s --check-prefixes=DEFAULT,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-function-step-limit=0 -S | FileCheck %s --check-prefixes=BUDGET0,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-function-step-limit=1 -S | FileCheck %s --check-prefixes=BUDGET1,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-access-step-limit=1 -S | FileCheck %s --check-prefixes=ACCESS1,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-access-step-limit=2 -S | FileCheck %s --check-prefixes=ACCESS2,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-function-step-limit=5 -S | FileCheck %s --check-prefixes=WALK5,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-function-step-limit=6 -S | FileCheck %s --check-prefixes=WALK6,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-function-step-limit=7 -S | FileCheck %s --check-prefixes=WALK7,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-function-step-limit=2 -S | FileCheck %s --check-prefixes=LIMIT2,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-function-step-limit=3 -S | FileCheck %s --check-prefixes=LIMIT3,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-alias-query-limit=0 -S | FileCheck %s --check-prefixes=AQ0,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-alias-query-limit=1 -S | FileCheck %s --check-prefixes=AQ1,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance-alias-query-limit=2 -S | FileCheck %s --check-prefixes=AQ2,FN

; Step limits of TSan dominance-based redundant instrumentation elimination.
;
; Check prefixes:
;   DEFAULT - default limits; every pair here is eliminated
;   BUDGET0 - -tsan-omit-by-dominance-function-step-limit=0; no step is left
;             for the first candidate, so every access stays instrumented
;   BUDGET1 - -tsan-omit-by-dominance-function-step-limit=1; one candidate and
;             no block traversal is enough for an intra-block pair, and an
;             access without candidates costs nothing
;   ACCESS1, ACCESS2 - -tsan-omit-by-dominance-access-step-limit=1 and =2: the
;             search for one access gives up after that many steps
;   WALK5, WALK6, WALK7 - -tsan-omit-by-dominance-function-step-limit=5, =6
;             and =7, around the cost of one inter-block pair
;   LIMIT2, LIMIT3 - -tsan-omit-by-dominance-function-step-limit=2 and =3,
;             around the cost of a few intra-block candidates
;   AQ0, AQ1, AQ2 - -tsan-omit-by-dominance-alias-query-limit=0, =1 and =2:
;             at most that many alias queries for one access

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v64:64:64-v128:128:128-a0:0:64-s0:64:64-f80:128:128-n8:16:32:64-S128"

@g1 = global i32 0, align 4
@g2 = global i32 0, align 4
@arr = global [5 x i32] zeroinitializer, align 4

declare void @ext_call()
declare void @llvm.donothing()

; An intra-block pair costs one step: the candidate.
define void @intra_pair() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %ld1 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @intra_pair(
; DEFAULT:       call void @__tsan_write4(ptr @g1)
; DEFAULT-NOT:   call void @__tsan_read4(ptr @g1)
; DEFAULT:       ret void
;
; BUDGET0:       call void @__tsan_write4(ptr @g1)
; BUDGET0:       call void @__tsan_read4(ptr @g1)
; BUDGET0:       ret void
;
; BUDGET1:       call void @__tsan_write4(ptr @g1)
; BUDGET1-NOT:   call void @__tsan_read4(ptr @g1)
; BUDGET1:       ret void

; ===========================================================================
; Step limits
;
; Steps: one per strictly dominating block visited, per candidate tried, and
; per block and per CFG edge visited by the reachability and path searches.
; The walk up the dominator tree ends without a step once no coverer with the
; access's key is left, and does not leave the access's block when an
; instruction before the access there may synchronize. A write is never
; omitted, so it is not searched and costs no step.
; ===========================================================================

; Inter-block pair: 1 step for the entry block, 1 for the candidate, 3 for
; the reachability search (blocks %next and %entry, edge %entry -> %next), 1
; for the path search (edge %entry -> %next). With 5 steps the search gives up
; and the access is kept; with 6 it is removed.
define void @limit_in_block_walk() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br label %next
next:
  %ld2 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @limit_in_block_walk(
; WALK5:       call void @__tsan_write4(ptr @g1)
; WALK5:       call void @__tsan_read4(ptr @g1)
; WALK5:       ret void
;
; WALK6:       call void @__tsan_write4(ptr @g1)
; WALK6-NOT:   call void @__tsan_read4(ptr @g1)
; WALK6:       ret void

; With one step for the function, only one pair is decided. The accesses of a
; call-free stretch of a block are visited in reverse program order, so that
; is the @g2 pair, and the @g1 pair keeps both checks.
define void @limit_partial() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %ld3 = load i32, ptr @g1, align 4
  %ld4 = load i32, ptr @g2, align 4
  %ld5 = load i32, ptr @g2, align 4
  ret void
}
; FN-LABEL:   define void @limit_partial(
; DEFAULT:       call void @__tsan_write4(ptr @g1)
; DEFAULT-NOT:   call void @__tsan_read4(ptr @g1)
; DEFAULT:       call void @__tsan_read4(ptr @g2)
; DEFAULT-NOT:   call void @__tsan_read4(ptr @g2)
; DEFAULT:       ret void
;
; BUDGET1:       call void @__tsan_write4(ptr @g1)
; BUDGET1:       call void @__tsan_read4(ptr @g1)
; BUDGET1:       call void @__tsan_read4(ptr @g2)
; BUDGET1-NOT:   call void @__tsan_read4(ptr @g2)
; BUDGET1:       ret void

; The final load's candidates are the two earlier accesses to @arr, tried
; nearest first; the nearest (to @arr[1]) does not alias. One step per access
; is not enough to reach the other; two are.
define void @limit_per_access() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @arr, align 4
  %ld6 = load i32, ptr getelementptr inbounds ([5 x i32], ptr @arr, i64 0, i64 1), align 4
  %ld7 = load i32, ptr @arr, align 4
  ret void
}
; FN-LABEL:   define void @limit_per_access(
; ACCESS1:       call void @__tsan_write4(ptr @arr)
; ACCESS1:       call void @__tsan_read4(ptr getelementptr inbounds
; ACCESS1:       call void @__tsan_read4(ptr @arr)
; ACCESS1:       ret void
;
; ACCESS2:       call void @__tsan_write4(ptr @arr)
; ACCESS2:       call void @__tsan_read4(ptr getelementptr inbounds
; ACCESS2-NOT:   call void @__tsan_read4(ptr @arr)
; ACCESS2:       ret void

; The load of @g1 at the end has two candidates, the store and, farther, the
; load at the start. The call between the store and the load may synchronize,
; so the store does not cover the load, and neither can the farther load:
; the search stops after one step. Steps: none for the store (a write is not
; searched), 1 for the final load, 1 for the @g2 pair. With 2 steps the @g2
; pair is eliminated; with 1 it is not.
define i32 @stop_at_unclear_path() nounwind uwtable sanitize_thread {
entry:
  %a = load i32, ptr @g1, align 4
  call void @llvm.donothing()
  store i32 1, ptr @g1, align 4
  call void @ext_call()
  %b = load i32, ptr @g1, align 4
  call void @llvm.donothing()
  %ld9 = load i32, ptr @g2, align 4
  %ld10 = load i32, ptr @g2, align 4
  %r = add i32 %a, %b
  ret i32 %r
}
; FN-LABEL:   define i32 @stop_at_unclear_path(
; BUDGET1:       call void @__tsan_read4(ptr @g1)
; BUDGET1:       call void @__tsan_write4(ptr @g1)
; BUDGET1:       call void @__tsan_read4(ptr @g1)
; BUDGET1:       call void @__tsan_read4(ptr @g2)
; BUDGET1:       call void @__tsan_read4(ptr @g2)
; BUDGET1:       ret i32
;
; LIMIT2:       call void @__tsan_read4(ptr @g1)
; LIMIT2:       call void @__tsan_write4(ptr @g1)
; LIMIT2:       call void @__tsan_read4(ptr @g1)
; LIMIT2:       call void @__tsan_read4(ptr @g2)
; LIMIT2-NOT:   call void @__tsan_read4(ptr @g2)
; LIMIT2:       ret i32

; The load of @g1 is the only access to @g1, so the walk up the dominator
; tree stops at its own block and costs no step; the one step left removes
; the second load of @g2.
define void @walk_without_candidate() nounwind uwtable sanitize_thread {
entry:
  br label %b1
b1:
  br label %b2
b2:
  %ld10 = load i32, ptr @g1, align 4
  call void @llvm.donothing()
  %ld11 = load i32, ptr @g2, align 4
  %ld12 = load i32, ptr @g2, align 4
  ret void
}
; FN-LABEL:   define void @walk_without_candidate(
; BUDGET1:       call void @__tsan_read4(ptr @g1)
; BUDGET1:       call void @__tsan_read4(ptr @g2)
; BUDGET1-NOT:   call void @__tsan_read4(ptr @g2)
; BUDGET1:       ret void

; A candidate already eliminated still costs its step. The first load is
; eliminated by the store (1 step); the second load tries the first (1 step)
; and then the store (1 step). With 3 steps the second load is eliminated;
; with 2 it is not.
define void @removed_candidate_step() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void @llvm.donothing()
  %ld13 = load i32, ptr @g1, align 4
  call void @llvm.donothing()
  %ld14 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @removed_candidate_step(
; LIMIT2:       call void @__tsan_write4(ptr @g1)
; LIMIT2-NOT:   call void @__tsan_read4(ptr @g1)
; LIMIT2:       call void @llvm.donothing()
; LIMIT2:       call void @llvm.donothing()
; LIMIT2-NEXT:  call void @__tsan_read4(ptr @g1)
; LIMIT2:       ret void
;
; LIMIT3:       call void @__tsan_write4(ptr @g1)
; LIMIT3-NOT:   call void @__tsan_read4(ptr @g1)
; LIMIT3:       ret void

; As @limit_in_block_walk, but the block of the load has a successor, and the
; back-edge check visits its edge (1 step): with 6 steps the search gives up;
; with 7 the load is removed.
define void @limit_back_edge_check() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br label %next
next:
  %ld15 = load i32, ptr @g1, align 4
  br label %exit
exit:
  ret void
}
; FN-LABEL:   define void @limit_back_edge_check(
; WALK6:       call void @__tsan_write4(ptr @g1)
; WALK6:       call void @__tsan_read4(ptr @g1)
; WALK6:       ret void
;
; WALK7:       call void @__tsan_write4(ptr @g1)
; WALK7-NOT:   call void @__tsan_read4(ptr @g1)
; WALK7:       ret void

; The load of @g1 follows a call that may synchronize in its block, so no
; candidate in another block can have a clear path, and the walk does not
; leave the block: no step. The one step left removes the second load of @g2.
define void @prefix_not_clear() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br label %next
next:
  call void @ext_call()
  %ld16 = load i32, ptr @g1, align 4
  call void @llvm.donothing()
  %ld17 = load i32, ptr @g2, align 4
  %ld18 = load i32, ptr @g2, align 4
  ret void
}
; FN-LABEL:   define void @prefix_not_clear(
; BUDGET1:       call void @__tsan_write4(ptr @g1)
; BUDGET1:       call void @ext_call()
; BUDGET1-NEXT:  call void @__tsan_read4(ptr @g1)
; BUDGET1:       call void @__tsan_read4(ptr @g2)
; BUDGET1-NOT:   call void @__tsan_read4(ptr @g2)
; BUDGET1:       ret void

; The call after the store may synchronize, so the store's path to the load
; of @g1 is not clear, which is found before the reachability search:
; 1 step for the entry block and 1 for the candidate. With 3 steps the @g2
; pair is still eliminated.
define void @dom_suffix_not_clear() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void @ext_call()
  br label %next
next:
  %ld19 = load i32, ptr @g1, align 4
  call void @llvm.donothing()
  %ld20 = load i32, ptr @g2, align 4
  %ld21 = load i32, ptr @g2, align 4
  ret void
}
; FN-LABEL:   define void @dom_suffix_not_clear(
; LIMIT3:       call void @__tsan_write4(ptr @g1)
; LIMIT3:       call void @ext_call()
; LIMIT3:       call void @__tsan_read4(ptr @g1)
; LIMIT3:       call void @__tsan_read4(ptr @g2)
; LIMIT3-NOT:   call void @__tsan_read4(ptr @g2)
; LIMIT3:       ret void

; ===========================================================================
; Address keys and alias queries
;
; A candidate whose address has the same root pointer and the same scaled
; variable GEP indices as the access is decided without an alias query: the
; same location if and only if the constant offsets agree. Any other
; candidate takes an alias query, at most
; -tsan-omit-by-dominance-alias-query-limit (default 4) per access.
; ===========================================================================

; Two GEP instructions with the same pointer and the same variable index: the
; address key decides, so the read is removed even with no alias query.
define i32 @key_same_address(ptr %a, i64 %i) nounwind uwtable sanitize_thread {
entry:
  %p1 = getelementptr inbounds [4 x i32], ptr %a, i64 %i, i64 2
  store i32 1, ptr %p1, align 4
  %p2 = getelementptr inbounds [4 x i32], ptr %a, i64 %i, i64 2
  %v = load i32, ptr %p2, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @key_same_address(
; DEFAULT:       call void @__tsan_write4(ptr %p1)
; DEFAULT-NOT:   call void @__tsan_read4(ptr %p2)
; DEFAULT:       ret i32
;
; AQ0:           call void @__tsan_write4(ptr %p1)
; AQ0-NOT:       call void @__tsan_read4(ptr %p2)
; AQ0:           ret i32

; The same root and variable index at a different constant offset: not the
; same location, decided without a query.
define i32 @key_other_offset(ptr %a, i64 %i) nounwind uwtable sanitize_thread {
entry:
  %p1 = getelementptr inbounds [4 x i32], ptr %a, i64 %i, i64 1
  store i32 1, ptr %p1, align 4
  %p2 = getelementptr inbounds [4 x i32], ptr %a, i64 %i, i64 2
  %v = load i32, ptr %p2, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @key_other_offset(
; DEFAULT:       call void @__tsan_write4(ptr %p1)
; DEFAULT:       call void @__tsan_read4(ptr %p2)
; DEFAULT:       ret i32

; Different roots with the same variable index: the key cannot decide, so
; the elimination asks AA, which finds the same location. With no alias
; query allowed, the read keeps its check.
define i32 @key_falls_back_to_aa(ptr %a, i64 %i, i1 %c) nounwind uwtable sanitize_thread {
entry:
  %p1 = getelementptr inbounds i32, ptr %a, i64 %i
  store i32 1, ptr %p1, align 4
  %s = select i1 %c, ptr %a, ptr %a
  %p2 = getelementptr inbounds i32, ptr %s, i64 %i
  %v = load i32, ptr %p2, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @key_falls_back_to_aa(
; DEFAULT:       call void @__tsan_write4(ptr %p1)
; DEFAULT-NOT:   call void @__tsan_read4(ptr %p2)
; DEFAULT:       ret i32
;
; AQ0:           call void @__tsan_write4(ptr %p1)
; AQ0:           call void @__tsan_read4(ptr %p2)
; AQ0:           ret i32

; A loop-carried index: A and B use the same phi %i in one iteration. The
; phi's definition dominates A, and running it again would give a path to B
; that avoids A, so %i holds the same value at A and at B. The key decides
; without an alias query, so the read is omitted even with no query allowed.
define i32 @key_loop_phi(ptr %a, i64 %n) nounwind uwtable sanitize_thread {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %acc = phi i32 [ 0, %entry ], [ %sum, %latch ]
  %p1 = getelementptr inbounds i32, ptr %a, i64 %i
  %v1 = load i32, ptr %p1, align 4
  br label %latch

latch:
  %p2 = getelementptr inbounds i32, ptr %a, i64 %i
  %v2 = load i32, ptr %p2, align 4
  %s = add i32 %v1, %v2
  %sum = add i32 %acc, %s
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %sum
}
; FN-LABEL:   define i32 @key_loop_phi(
; DEFAULT:       call void @__tsan_read4(ptr %p1)
; DEFAULT-NOT:   call void @__tsan_read4(ptr %p2)
; DEFAULT:       ret i32
;
; AQ0:           call void @__tsan_read4(ptr %p1)
; AQ0-NOT:       call void @__tsan_read4(ptr %p2)
; AQ0:           ret i32

; The next iteration's index %i.next is a different Value: the key cannot
; decide, and AA finds a different location (%a[%i] and %a[%i + 1]), so the
; read keeps its check.
define i32 @key_loop_phi_next(ptr %a, i64 %n) nounwind uwtable sanitize_thread {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %acc = phi i32 [ 0, %entry ], [ %sum, %latch ]
  %p1 = getelementptr inbounds i32, ptr %a, i64 %i
  %v1 = load i32, ptr %p1, align 4
  br label %latch

latch:
  %i.next = add nuw nsw i64 %i, 1
  %p2 = getelementptr inbounds i32, ptr %a, i64 %i.next
  %v2 = load i32, ptr %p2, align 4
  %s = add i32 %v1, %v2
  %sum = add i32 %acc, %s
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %sum
}
; FN-LABEL:   define i32 @key_loop_phi_next(
; DEFAULT:       call void @__tsan_read4(ptr %p1)
; DEFAULT:       call void @__tsan_read4(ptr %p2)
; DEFAULT:       ret i32
;
; AQ0:           call void @__tsan_read4(ptr %p1)
; AQ0:           call void @__tsan_read4(ptr %p2)
; AQ0:           ret i32

; The scale is part of the key: %a + 4 * %i and %a + 2 * %i are different
; addresses, so the 2-byte read is not covered by the 4-byte write.
define i16 @key_scale(ptr %a, i64 %i) nounwind uwtable sanitize_thread {
entry:
  %p1 = getelementptr inbounds i32, ptr %a, i64 %i
  store i32 1, ptr %p1, align 4
  %p2 = getelementptr inbounds i16, ptr %a, i64 %i
  %v = load i16, ptr %p2, align 2
  ret i16 %v
}
; FN-LABEL:   define i16 @key_scale(
; DEFAULT:       call void @__tsan_write4(ptr %p1)
; DEFAULT:       call void @__tsan_read2(ptr %p2)
; DEFAULT:       ret i16
;
; AQ0:           call void @__tsan_write4(ptr %p1)
; AQ0:           call void @__tsan_read2(ptr %p2)
; AQ0:           ret i16

; The limit stops the queries. The final load's candidates, nearest first,
; are the load of %a[%j], which needs a query and is not the same location,
; and the first load, which needs a query and is. One query is not enough;
; two are.
define i32 @alias_query_limit(ptr %a, i64 %j, i1 %c) nounwind uwtable sanitize_thread {
entry:
  %v1 = load i32, ptr %a, align 4
  %pj = getelementptr inbounds i32, ptr %a, i64 %j
  %v2 = load i32, ptr %pj, align 4
  %s = select i1 %c, ptr %a, ptr %a
  %v3 = load i32, ptr %s, align 4
  %r1 = add i32 %v1, %v2
  %r = add i32 %r1, %v3
  ret i32 %r
}
; FN-LABEL:   define i32 @alias_query_limit(
; AQ1:           call void @__tsan_read4(ptr %a)
; AQ1:           call void @__tsan_read4(ptr %pj)
; AQ1:           call void @__tsan_read4(ptr %s)
; AQ1:           ret i32
;
; AQ2:           call void @__tsan_read4(ptr %a)
; AQ2:           call void @__tsan_read4(ptr %pj)
; AQ2-NOT:       call void @__tsan_read4(ptr %s)
; AQ2:           ret i32

; A chain of more than 8 GEPs gets no address key, so the pair is left to AA,
; which finds the same location; with no alias query the read keeps its check.
define i32 @key_long_chain(ptr %a, i64 %i) nounwind uwtable sanitize_thread {
entry:
  %g1 = getelementptr inbounds i8, ptr %a, i64 %i
  %g2 = getelementptr inbounds i8, ptr %g1, i64 4
  %g3 = getelementptr inbounds i8, ptr %g2, i64 4
  %g4 = getelementptr inbounds i8, ptr %g3, i64 4
  %g5 = getelementptr inbounds i8, ptr %g4, i64 4
  %g6 = getelementptr inbounds i8, ptr %g5, i64 4
  %g7 = getelementptr inbounds i8, ptr %g6, i64 4
  %g8 = getelementptr inbounds i8, ptr %g7, i64 4
  %g9 = getelementptr inbounds i8, ptr %g8, i64 4
  store i32 1, ptr %g9, align 4
  %v = load i32, ptr %g9, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @key_long_chain(
; DEFAULT:       call void @__tsan_write4(ptr %g9)
; DEFAULT-NOT:   call void @__tsan_read4(ptr %g9)
; DEFAULT:       ret i32
;
; AQ0:           call void @__tsan_write4(ptr %g9)
; AQ0:           call void @__tsan_read4(ptr %g9)
; AQ0:           ret i32
