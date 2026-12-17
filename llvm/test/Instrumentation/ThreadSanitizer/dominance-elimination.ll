; RUN: opt < %s -passes=tsan -S | FileCheck %s --check-prefixes=CHECK,FN
; RUN: opt < %s -passes=tsan -tsan-omit-by-dominance=false -S | FileCheck %s --check-prefixes=NODOM,FN
; RUN: opt < %s -passes=tsan -tsan-distinguish-volatile -S | FileCheck %s --check-prefixes=VOLATILE,FN
; RUN: opt < %s -passes=tsan -tsan-instrument-read-before-write -S | FileCheck %s --check-prefixes=RBW,FN
; RUN: opt < %s -passes=tsan -tsan-compound-read-before-write -S | FileCheck %s --check-prefixes=COMPOUND,FN

; Tests for TSan dominance-based redundant instrumentation elimination.
; A read's instrumentation is removed when an access to the same location
; dominates it with no synchronization on any path between them. A write is
; never removed (see @intra_block_write_write and the section "A write is never
; omitted"), so the tests of the path, loop, size, alias and coverer conditions
; use a dominated read: removing it is what each condition allows or blocks.
;
; Check prefixes:
;   CHECK   - default run (optimization enabled)
;   NODOM   - optimization disabled; all accesses must remain instrumented
;   VOLATILE - -tsan-distinguish-volatile, which only a runtime other than
;              compiler-rt's implements (KCSAN): the elimination does not run
;   RBW     - -tsan-instrument-read-before-write; read-then-write pairs reach
;             DominanceBasedElimination instead of being pruned first
;   COMPOUND - -tsan-compound-read-before-write, which KCSAN passes: the
;             elimination does not run

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v64:64:64-v128:128:128-a0:0:64-s0:64:64-f80:128:128-n8:16:32:64-S128"

@g1 = global i32 0, align 4
@g2 = global i32 0, align 4
@arr = global [5 x i32] zeroinitializer, align 4

; Unsafe call (no nosync): blocks dominance-based elimination.
declare void @ext_call()
; A nosync call still blocks it: the callee may be intercepted by the runtime,
; which delivers pending signals on the way out.
declare void @nosync_func() #0
; A nosync intrinsic that stays an intrinsic: safe to cross.
declare void @llvm.donothing()
; A library function that LLVM marks nosync but the runtime intercepts.
declare i64 @strlen(ptr) #1
; Unsafe function returning i32, used in loop tests.
declare i32 @ext_check(...)

; ===========================================================================
; Intra-block dominance
; ===========================================================================

; A write dominated by a write to the same location keeps its check: if the
; first write's check reports a race, the runtime stores no record of it, and
; only the second write's check would store the record that a later race with
; a third thread's write needs. See also the section "A write is never omitted".
define void @intra_block_write_write() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  store i32 2, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @intra_block_write_write(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       ret void
;
; NODOM:       call void @__tsan_write4(ptr @g1)
; NODOM:       call void @__tsan_write4(ptr @g1)
; NODOM:       ret void
;
; COMPOUND:       call void @__tsan_write4(ptr @g1)
; COMPOUND:       call void @__tsan_write4(ptr @g1)
; COMPOUND:       ret void
;
; VOLATILE:       call void @__tsan_write4(ptr @g1)
; VOLATILE:       call void @__tsan_write4(ptr @g1)
; VOLATILE:       ret void

; Write dominates following read: write covers read, so read is removed.
define void @intra_block_write_read() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %val = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @intra_block_write_read(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; First read dominates second read to the same location.
define void @intra_block_read_read() nounwind uwtable sanitize_thread {
entry:
  %v1 = load i32, ptr @g1, align 4
  %v2 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @intra_block_read_read(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A dominating read does NOT cover a subsequent write. With default flags the
; pre-existing read-before-write elimination in chooseInstructionsToInstrument
; drops the read before DominanceBasedElimination runs, so only the write is
; emitted. Under RBW (-tsan-instrument-read-before-write) the pair reaches
; DominanceBasedElimination, which must keep both accesses. Inter-block
; counterpart: @dom_read_does_not_cover_write.
define void @intra_block_read_write() nounwind uwtable sanitize_thread {
entry:
  %v = load i32, ptr @g1, align 4
  store i32 1, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @intra_block_read_write(
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       ret void
; RBW:       call void @__tsan_read4(ptr @g1)
; RBW:       call void @__tsan_write4(ptr @g1)
; RBW:       ret void

; A dominating read does NOT cover a write in a dominated block. Inter-block
; because an intra-block pair is pruned by the read-before-write elimination
; before DominanceBasedElimination runs (see @intra_block_read_write, RBW).
define void @dom_read_does_not_cover_write(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  %v = load i32, ptr @g1, align 4
  br i1 %cond, label %write.path, label %skip
write.path:
  store i32 1, ptr @g1, align 4
  br label %end
skip:
  br label %end
end:
  ret void
}
; FN-LABEL:   define void @dom_read_does_not_cover_write(
; The read dominates the write, but a read cannot cover write-write races.
; Both must remain instrumented.
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       write.path:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Path safety
; ===========================================================================

; An inter-thread atomic on the path is a synchronization point: no elimination.
; (isTsanAtomic returns true for cross-thread scope.)
define void @path_dirty_atomic_interthread(ptr %p, ptr %flag) nounwind sanitize_thread {
entry:
  store i32 1, ptr %p, align 4
  %v = load atomic i32, ptr %flag acquire, align 4
  %ld1 = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @path_dirty_atomic_interthread(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK:       ret void

; A singlethread-scoped atomic on the path does NOT block elimination.
; isTsanAtomic returns false for singlethread scope on load/store, so
; it is treated as a plain access with no inter-thread synchronization.
define void @path_clear_atomic_singlethread(ptr %p, ptr %q) nounwind sanitize_thread {
entry:
  store i32 1, ptr %p, align 4
  store atomic i32 0, ptr %q syncscope("singlethread") seq_cst, align 4
  %ld2 = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @path_clear_atomic_singlethread(
; NODOM:       call void @__tsan_read4(ptr %p)
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK-NOT:   call void @__tsan_read4(ptr %p)
; CHECK:       ret void

; A singlethread fence IS treated as unsafe (conservative: isTsanAtomic
; returns true for any non-load/store instruction with a sync scope,
; regardless of whether the scope is singlethread or system). The read
; remains instrumented.
define void @path_dirty_fence_singlethread(ptr %p) nounwind sanitize_thread {
entry:
  store i32 1, ptr %p, align 4
  fence syncscope("singlethread") seq_cst
  %ld3 = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @path_dirty_fence_singlethread(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK:       ret void

; An unsafe call between two accesses makes the path dirty: no elimination.
define void @path_dirty_call() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void @ext_call()
  %ld4 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @path_dirty_call(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A nosync call blocks dominance elimination: the callee may be intercepted,
; and an interceptor delivers pending signals, whose handler may synchronize.
define void @path_dirty_nosync_call() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void @nosync_func()
  %ld5 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @path_dirty_nosync_call(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @nosync_func()
; CHECK-NEXT:  call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; The same with an intercepted library call that LLVM marks nosync: the
; second read keeps its check.
define i64 @path_dirty_strlen(ptr %s) nounwind uwtable sanitize_thread {
entry:
  %v1 = load i32, ptr @g1, align 4
  %n = call i64 @strlen(ptr %s)
  %v2 = load i32, ptr @g1, align 4
  ret i64 %n
}
; FN-LABEL:   define i64 @path_dirty_strlen(
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       call i64 @strlen(ptr %s)
; CHECK-NEXT:  call void @__tsan_read4(ptr @g1)
; CHECK:       ret i64

; An indirect call with nosync at the call site blocks elimination too.
define void @path_dirty_indirect_nosync_callsite(ptr %fn) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void %fn() #0
  %ld6 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @path_dirty_indirect_nosync_callsite(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void %fn()
; CHECK-NEXT:  call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A nosync intrinsic that stays an intrinsic does not block elimination.
define void @path_clear_intrinsic() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void @llvm.donothing()
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @path_clear_intrinsic(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; llvm.fmuladd is a multiply and an add, fused or not, never a call: safe.
define float @path_clear_fmuladd(float %x) nounwind uwtable sanitize_thread {
entry:
  %v1 = load float, ptr @g1, align 4
  %m = call float @llvm.fmuladd.f32(float %v1, float %x, float %x)
  %v2 = load float, ptr @g1, align 4
  %r = fadd float %m, %v2
  ret float %r
}
; FN-LABEL:   define float @path_clear_fmuladd(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       call float @llvm.fmuladd.f32(
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret float

; llvm.modf is nosync, but on x86-64 it becomes a call of modf, which the
; runtime intercepts: it blocks elimination like any intrinsic outside the
; short list in isInstrSafe.
define double @path_dirty_modf(double %x) nounwind uwtable sanitize_thread {
entry:
  %v1 = load i32, ptr @g1, align 4
  %m = call { double, double } @llvm.modf.f64(double %x)
  %v2 = load i32, ptr @g1, align 4
  %f = extractvalue { double, double } %m, 0
  ret double %f
}
; FN-LABEL:   define double @path_dirty_modf(
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       call { double, double } @llvm.modf.f64(
; CHECK-NEXT:  call void @__tsan_read4(ptr @g1)
; CHECK:       ret double

; A memory intrinsic becomes a call into the runtime, so it blocks elimination.
define void @path_dirty_memset(ptr %p) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 16, i1 false)
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @path_dirty_memset(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call ptr @__tsan_memset(
; CHECK-NEXT:  call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Inter-block dominance
; ===========================================================================

; A write in the entry block dominates reads in both branches of a diamond.
define void @inter_block_dom(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br i1 %cond, label %if.then, label %if.else
if.then:
  %ld7 = load i32, ptr @g1, align 4
  br label %if.end
if.else:
  %ld8 = load i32, ptr @g1, align 4
  br label %if.end
if.end:
  ret void
}
; FN-LABEL:   define void @inter_block_dom(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       if.then:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       if.else:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void
;
; NODOM:       call void @__tsan_write4(ptr @g1)
; NODOM:       call void @__tsan_read4(ptr @g1)
; NODOM:       call void @__tsan_read4(ptr @g1)
; NODOM:       ret void

; ===========================================================================
; Diamonds: an access at the merge point has no dominating same-location access
;
; Only dominance is exploited here, so an access whose only "relative" is in a
; sibling branch or at the merge point (which post-dominates, but does not
; dominate, the branch accesses) is never eliminated. These confirm the pass
; does not over-eliminate in such shapes.
; ===========================================================================

; Writes in both branches and a read at the merge: neither write dominates the
; read, since the entry block has no access to @g1. All three remain.
define void @diamond_branch_writes_merge_read(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  br i1 %cond, label %if.then, label %if.else
if.then:
  store i32 2, ptr @g1, align 4
  br label %if.end
if.else:
  store i32 3, ptr @g1, align 4
  br label %if.end
if.end:
  %ld10 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @diamond_branch_writes_merge_read(
; CHECK:       if.then:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       if.else:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       if.end:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void
;
; NODOM:       call void @__tsan_write4(ptr @g1)
; NODOM:       call void @__tsan_write4(ptr @g1)
; NODOM:       call void @__tsan_read4(ptr @g1)
; NODOM:       ret void

; A write at the merge does not dominate the branch reads (entry has no access),
; so the reads are not eliminated. All three accesses remain.
define void @diamond_merge_write_branch_reads(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  br i1 %cond, label %if.then, label %if.else
if.then:
  %v1 = load i32, ptr @g1, align 4
  br label %if.end
if.else:
  %v2 = load i32, ptr @g1, align 4
  br label %if.end
if.end:
  store i32 1, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @diamond_merge_write_branch_reads(
; CHECK:       if.then:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       if.else:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       if.end:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       ret void

; A read at the merge does not dominate the branch reads. All three remain.
define void @diamond_merge_read_branch_reads(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  br i1 %cond, label %if.then, label %if.else
if.then:
  %v1 = load i32, ptr @g1, align 4
  br label %if.end
if.else:
  %v2 = load i32, ptr @g1, align 4
  br label %if.end
if.end:
  %v3 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @diamond_merge_read_branch_reads(
; CHECK:       if.then:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       if.else:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       if.end:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; Writes in both branches with a read at the merge: the merge read does not
; dominate the branch writes, and a write is never omitted anyway. Both writes
; remain instrumented.
define void @diamond_merge_read_branch_writes(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  br i1 %cond, label %if.then, label %if.else
if.then:
  store i32 1, ptr @g1, align 4
  br label %if.end
if.else:
  store i32 2, ptr @g1, align 4
  br label %if.end
if.end:
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @diamond_merge_read_branch_writes(
; CHECK:       if.then:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       if.else:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       if.end:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Multi-path: dirty vs clean
; ===========================================================================

; One branch carries an unsafe call: the read at the merge is not eliminated.
define void @multi_path_dirty(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br i1 %cond, label %then, label %else
then:
  call void @ext_call()
  br label %merge
else:
  call void @llvm.donothing()
  br label %merge
merge:
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @multi_path_dirty(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       merge:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; Both branches carry only nosync intrinsics: the read at the merge is eliminated.
define void @multi_path_clean(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br i1 %cond, label %then, label %else
then:
  call void @llvm.donothing()
  br label %merge
else:
  call void @llvm.donothing()
  br label %merge
merge:
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @multi_path_clean(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       merge:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A read right after the store in the same block is eliminated; a dirty path to
; the merge block keeps the read there instrumented.
define void @mixed_intra_inter(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %ld13 = load i32, ptr @g1, align 4
  br i1 %cond, label %dirty, label %clean
dirty:
  call void @ext_call()
  br label %merge
clean:
  call void @llvm.donothing()
  br label %merge
merge:
  %ld14 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @mixed_intra_inter(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       merge:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Path safety: dirty suffix / prefix / unrelated path
; ===========================================================================

; Unsafe call in the suffix of the dominating block (Region 1) blocks
; elimination of the dominated read at the merge.
define void @dom_dirty_dom_suffix(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  call void @ext_call()
  br i1 %cond, label %path.then, label %path.else
path.then:
  br label %merge
path.else:
  br label %merge
merge:
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @dom_dirty_dom_suffix(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       merge:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; Unsafe call in the prefix of the dominated block (Region 2) blocks
; elimination.
define void @dom_dirty_curr_prefix() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br label %end
end:
  call void @ext_call()
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @dom_dirty_curr_prefix(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A dirty intermediate path that does not reach the dominated block must not
; block elimination (Region 3 restricts the scan to the reverse-reachable cone).
define void @dom_dirty_unrelated_path(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br i1 %cond, label %to.end, label %to.dead
to.end:
  br label %end
to.dead:
  call void @ext_call()
  br label %dead
dead:
  ret void
end:
  %v = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @dom_dirty_unrelated_path(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       end:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Loops: a store in the body and a read after the loop, with no dominance
;
; The loop may execute zero times (entry -> cond -> end), so the body store does
; not dominate the read after the loop, and both remain.
; ===========================================================================

; The loop condition also contains an unsafe call.
define void @loop_body_and_exit_writes_unsafe_cond() nounwind uwtable sanitize_thread {
entry:
  br label %while.cond
while.cond:
  %v = call i32 (...) @ext_check()
  %tobool = icmp ne i32 %v, 0
  br i1 %tobool, label %while.body, label %while.end
while.body:
  store i32 1, ptr @g1, align 4
  br label %while.cond
while.end:
  %ld15 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @loop_body_and_exit_writes_unsafe_cond(
; CHECK:       while.body:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       while.end:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; Pure loop (only branch instructions, no calls or atomics).
define void @loop_body_and_exit_writes_pure(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  br label %while.cond
while.cond:
  br i1 %cond, label %while.body, label %while.end
while.body:
  store i32 1, ptr @g1, align 4
  br label %while.cond
while.end:
  %ld16 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @loop_body_and_exit_writes_pure(
; CHECK:       while.body:
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       while.end:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Loops: a dominator OUTSIDE the loop covering an access INSIDE the loop
;
; When the dominating access A is outside the loop, it executes only once, so
; it can only cover the loop access B if the back-edge path B -> ... -> B is
; also synchronization-free.  A synchronization on that back-edge path means
; later iterations of B are no longer covered by A and must stay instrumented.
; ===========================================================================

; Clean loop body: A in the entry block dominates B in the loop, and the whole
; loop (including the back-edge) is sync-free, so B is eliminated.
define void @loop_dom_clean(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %loop
loop:
  %ld17 = load i32, ptr @g1, align 4          ; B
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_clean(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       loop:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A nosync intrinsic on the back-edge is still safe: B is eliminated.  This
; confirms the loop handling does not over-conservatively reject sync-free loops.
define void @loop_dom_clean_intrinsic(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %loop
loop:
  %ld18 = load i32, ptr @g1, align 4          ; B
  call void @llvm.donothing()
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_clean_intrinsic(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       loop:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; An inter-thread acquire AFTER B in the loop block sits on the back-edge path
; between consecutive executions of B.  A (entry) cannot cover those later
; executions: both accesses must remain instrumented.
define void @loop_dom_dirty_atomic_tail(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %loop
loop:
  %ld19 = load i32, ptr @g1, align 4          ; B
  %v = load atomic i32, ptr @g2 acquire, align 4
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_dirty_atomic_tail(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       loop:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; Same hazard, but the synchronization is in a separate latch (back-edge) block
; rather than in B's own block.  Both accesses must remain instrumented.
define void @loop_dom_dirty_atomic_latch(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %header
header:
  %ld20 = load i32, ptr @g1, align 4          ; B
  br label %latch
latch:
  %v = load atomic i32, ptr @g2 acquire, align 4
  br i1 %c, label %header, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_dirty_atomic_latch(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       header:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; An unsafe (non-nosync) call on the back-edge also blocks elimination.
define void @loop_dom_dirty_call_tail(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %loop
loop:
  %ld21 = load i32, ptr @g1, align 4          ; B
  call void @ext_call()
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_dirty_call_tail(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       loop:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; Nested loops with the synchronization in the OUTER latch: B in the inner loop
; re-executes across outer iterations with the sync in between, and the
; back-edge scan must reach the outer latch through the cone. Both accesses remain.
define void @loop_dom_nested_outer_sync(i1 %c1, i1 %c2) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %outer
outer:
  br label %inner
inner:
  %ld22 = load i32, ptr @g1, align 4          ; B
  br i1 %c2, label %inner, label %outer.latch
outer.latch:
  %v = load atomic i32, ptr @g2 acquire, align 4
  br i1 %c1, label %outer, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_nested_outer_sync(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       inner:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A diamond on the back-edge path with synchronization on one of its branches:
; the back-edge cone scan must visit both branches. Both accesses remain.
define void @loop_dom_diamond_backedge_sync(i1 %c, i1 %d) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %loop
loop:
  %ld23 = load i32, ptr @g1, align 4          ; B
  br i1 %d, label %ba, label %bb
ba:
  %v = load atomic i32, ptr @g2 acquire, align 4
  br label %latch
bb:
  br label %latch
latch:
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_diamond_backedge_sync(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       loop:
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; Nested loops, fully sync-free: B is still eliminated (precision preserved
; through the back-edge cone scan).
define void @loop_dom_nested_clean(i1 %c1, i1 %c2) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4          ; A
  br label %outer
outer:
  br label %inner
inner:
  %ld24 = load i32, ptr @g1, align 4          ; B
  br i1 %c2, label %inner, label %outer.latch
outer.latch:
  br i1 %c1, label %outer, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_dom_nested_clean(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       inner:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Synchronization barriers
; ===========================================================================

; An atomic RMW operation is a synchronization point: no elimination.
define void @atomic_blocks_dom_elim() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %old = atomicrmw add ptr @g1, i32 1 seq_cst
  %ld25 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @atomic_blocks_dom_elim(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A seq_cst fence is a synchronization point: no elimination.
define void @fence_blocks_dom_elim() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  fence seq_cst
  %ld26 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @fence_blocks_dom_elim(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; ===========================================================================
; Access size compatibility
; ===========================================================================

; A dominating write of smaller size must NOT eliminate a larger read: the
; 4-byte instrumentation does not cover bytes 4-7 of the 8-byte access.
define void @size_mismatch_small_dom(ptr %p) nounwind sanitize_thread {
entry:
  store i32 1, ptr %p, align 4
  %ld27 = load i64, ptr %p, align 8
  ret void
}
; FN-LABEL:   define void @size_mismatch_small_dom(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_read8(ptr %p)
; CHECK:       ret void

; A dominating write of larger size CAN eliminate a smaller read: write8
; covers the full [p, p+4) range that read4 would instrument.
define void @size_mismatch_large_dom(ptr %p) nounwind sanitize_thread {
entry:
  store i64 1, ptr %p, align 8
  %ld28 = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @size_mismatch_large_dom(
; NODOM:       call void @__tsan_read4(ptr %p)
; CHECK:       call void @__tsan_write8(ptr %p)
; CHECK-NOT:   call void @__tsan_read4(ptr %p)
; CHECK:       ret void

; ===========================================================================
; Alias analysis
; ===========================================================================

; Accesses to distinct globals are NoAlias: no elimination.
define void @no_alias() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %ld29 = load i32, ptr @g2, align 4
  ret void
}
; FN-LABEL:   define void @no_alias(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr @g2)
; CHECK:       ret void

; Zero-index GEP is MustAlias with the base: elimination fires.
define void @mustalias_gep0() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %p = getelementptr i32, ptr @g1, i64 0
  %v = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @mustalias_gep0(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(
; CHECK:       ret void

; Different GEP offsets into the same array are NoAlias: no elimination.
define void @noalias_different_offsets() nounwind uwtable sanitize_thread {
entry:
  %p0 = getelementptr [5 x i32], ptr @arr, i64 0, i64 0
  %p1 = getelementptr [5 x i32], ptr @arr, i64 0, i64 1
  store i32 1, ptr %p0, align 4
  %ld30 = load i32, ptr %p1, align 4
  ret void
}
; FN-LABEL:   define void @noalias_different_offsets(
; CHECK:       call void @__tsan_write4(
; CHECK:       call void @__tsan_read4(
; CHECK:       ret void

; Identical GEP offsets into the same array are MustAlias: elimination fires.
define void @mustalias_same_offsets() nounwind uwtable sanitize_thread {
entry:
  %p0 = getelementptr [5 x i32], ptr @arr, i64 0, i64 1
  %p1 = getelementptr [5 x i32], ptr @arr, i64 0, i64 1
  store i32 1, ptr %p0, align 4
  %ld31 = load i32, ptr %p1, align 4
  ret void
}
; FN-LABEL:   define void @mustalias_same_offsets(
; CHECK:       call void @__tsan_write4(
; CHECK-NOT:   call void @__tsan_read4(
; CHECK:       ret void

; phi selecting between two globals is MayAlias: no elimination.
define void @mayalias_phi(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br i1 %c, label %A, label %B
A:
  br label %join
B:
  br label %join
join:
  %p = phi ptr [ @g1, %A ], [ @g2, %B ]
  %v = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @mayalias_phi(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(
; CHECK:       ret void

; ptrtoint/inttoptr round-trip breaks MustAlias: no elimination.
define void @noalias_ptr_roundtrip() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %i  = ptrtoint ptr @g1 to i64
  %p2 = inttoptr i64 %i to ptr
  %v  = load i32, ptr %p2, align 4
  ret void
}
; FN-LABEL:   define void @noalias_ptr_roundtrip(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(
; CHECK:       ret void

; select with identical arms is MustAlias: elimination fires.
define void @mustalias_select_same_ptr(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %p = select i1 %c, ptr @g1, ptr @g1
  %v = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @mustalias_select_same_ptr(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(
; CHECK:       ret void

; A phi whose 8 incoming values are all @g1 is MustAlias with @g1, and its
; candidates are found by looking through the phi: elimination fires.
define i32 @mustalias_phi_8_incoming(i32 %x) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  switch i32 %x, label %b0 [
    i32 1, label %b1
    i32 2, label %b2
    i32 3, label %b3
    i32 4, label %b4
    i32 5, label %b5
    i32 6, label %b6
    i32 7, label %b7
  ]
b0:
  br label %join
b1:
  br label %join
b2:
  br label %join
b3:
  br label %join
b4:
  br label %join
b5:
  br label %join
b6:
  br label %join
b7:
  br label %join
join:
  %p = phi ptr [ @g1, %b0 ], [ @g1, %b1 ], [ @g1, %b2 ], [ @g1, %b3 ], [ @g1, %b4 ], [ @g1, %b5 ], [ @g1, %b6 ], [ @g1, %b7 ]
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @mustalias_phi_8_incoming(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(
; CHECK:       ret i32

; Twin with 9 incoming values: still MustAlias, but the search for the
; underlying object stops at 8 values, so the store is not found as a
; candidate and the load keeps its check (a missed elimination, not a lost
; race).
define i32 @mustalias_phi_9_incoming(i32 %x) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  switch i32 %x, label %b0 [
    i32 1, label %b1
    i32 2, label %b2
    i32 3, label %b3
    i32 4, label %b4
    i32 5, label %b5
    i32 6, label %b6
    i32 7, label %b7
    i32 8, label %b8
  ]
b0:
  br label %join
b1:
  br label %join
b2:
  br label %join
b3:
  br label %join
b4:
  br label %join
b5:
  br label %join
b6:
  br label %join
b7:
  br label %join
b8:
  br label %join
join:
  %p = phi ptr [ @g1, %b0 ], [ @g1, %b1 ], [ @g1, %b2 ], [ @g1, %b3 ], [ @g1, %b4 ], [ @g1, %b5 ], [ @g1, %b6 ], [ @g1, %b7 ], [ @g1, %b8 ]
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @mustalias_phi_9_incoming(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK:       ret i32

; The accesses after the current one in its block are not candidates. The
; store does not dominate the load before it, so the load keeps its check.
define i32 @later_coverer_in_block() nounwind uwtable sanitize_thread {
entry:
  %v = load i32, ptr @g1, align 4
  call void @llvm.donothing()
  store i32 1, ptr @g1, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @later_coverer_in_block(
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       ret i32

; ===========================================================================
; A write is never omitted
;
; Each function below has a write that the elimination keeps, next to a read
; of the same shape that it removes, so a test fails if either half changes.
; ===========================================================================

; A write in a dominated block, with a clean path: kept. The read beside it is
; removed.
define void @write_dominated_by_write_kept(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br i1 %cond, label %then, label %end
then:
  store i32 2, ptr @g1, align 4
  %r = load i32, ptr @g1, align 4
  br label %end
end:
  ret void
}
; FN-LABEL:   define void @write_dominated_by_write_kept(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       then:
; CHECK-NEXT:  call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A smaller write under a larger dominating write: kept. The read is removed.
define void @write4_dominated_by_write8_kept(ptr %p) nounwind sanitize_thread {
entry:
  store i64 1, ptr %p, align 8
  store i32 2, ptr %p, align 4
  %r = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @write4_dominated_by_write8_kept(
; NODOM:       call void @__tsan_read4(ptr %p)
; CHECK:       call void @__tsan_write8(ptr %p)
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK-NOT:   call void @__tsan_read4(ptr %p)
; CHECK:       ret void

; A write in a synchronization-free loop, dominated by a write before the
; loop: kept. The read beside it is removed.
define void @loop_write_dominated_by_write_kept(i1 %c) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br label %loop
loop:
  store i32 2, ptr @g1, align 4
  %r = load i32, ptr @g1, align 4
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
; FN-LABEL:   define void @loop_write_dominated_by_write_kept(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       loop:
; CHECK-NEXT:  call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void

; A read-modify-write in a dominated block. By default the read-before-write
; rule leaves only the write, which is kept. Under RBW both reach the
; elimination: the read is removed and the write kept.
define void @rmw_dominated_by_write(i1 %cond) nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  br i1 %cond, label %then, label %end
then:
  %v = load i32, ptr @g1, align 4
  %inc = add i32 %v, 1
  store i32 %inc, ptr @g1, align 4
  br label %end
end:
  ret void
}
; FN-LABEL:   define void @rmw_dominated_by_write(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       then:
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       ret void
;
; RBW:         call void @__tsan_write4(ptr @g1)
; RBW:         then:
; RBW-NOT:     call void @__tsan_read4(ptr @g1)
; RBW:         call void @__tsan_write4(ptr @g1)
; RBW:         ret void
;
; COMPOUND:    call void @__tsan_write4(ptr @g1)
; COMPOUND:    then:
; COMPOUND:    call void @__tsan_read_write4(ptr @g1)
; COMPOUND:    ret void

; ===========================================================================
; Volatile
;
; Without -tsan-distinguish-volatile, a volatile access gets the same TSan call
; as a plain one, and the two are merged in either order. With it (VOLATILE),
; the elimination does not run and both checks are kept.
; ===========================================================================

; Non-volatile write followed by a volatile read.
define void @write_then_volatile_read() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  %ld32 = load volatile i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @write_then_volatile_read(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void
;
; VOLATILE:       call void @__tsan_write4(ptr @g1)
; VOLATILE:       call void @__tsan_volatile_read4(ptr @g1)
; VOLATILE:       ret void

; Volatile write followed by a non-volatile read.
define void @volatile_write_then_read() nounwind uwtable sanitize_thread {
entry:
  store volatile i32 1, ptr @g1, align 4
  %ld33 = load i32, ptr @g1, align 4
  ret void
}
; FN-LABEL:   define void @volatile_write_then_read(
; NODOM:       call void @__tsan_read4(ptr @g1)
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK-NOT:   call void @__tsan_read4(ptr @g1)
; CHECK:       ret void
;
; VOLATILE:       call void @__tsan_volatile_write4(ptr @g1)
; VOLATILE:       call void @__tsan_read4(ptr @g1)
; VOLATILE:       ret void

; ===========================================================================
; The covering access must itself be checked against shadow memory
;
; An access that instrumentLoadOrStore does not turn into a plain access call
; cannot cover a later one: an unsupported size gets no call at all, and a
; vtable pointer store becomes __tsan_vptr_update, which does not touch shadow
; when the stored value is unchanged. Each case is paired with a twin that
; differs only in that respect and is eliminated.
; ===========================================================================

; 32-byte store: no instrumentation, so the 8-byte read must keep its own.
define void @cover_unsupported_size(ptr %p, i64 %v) nounwind uwtable sanitize_thread {
entry:
  store <4 x i64> zeroinitializer, ptr %p, align 32
  %ld34 = load i64, ptr %p, align 8
  ret void
}
; FN-LABEL:   define void @cover_unsupported_size(
; CHECK-NOT:   call void @__tsan_write{{.*}}(ptr %p)
; CHECK:       store <4 x i64>
; CHECK:       call void @__tsan_read8(ptr %p)
; CHECK:       ret void

; A 16-byte store is checked in two shadow cells, and the runtime stops at the
; first cell that reports a race. A coverer must lie within one cell, a
; conservative rule, so the store does not cover.
define void @cover_two_cells(ptr %p, i64 %v) nounwind uwtable sanitize_thread {
entry:
  store <2 x i64> zeroinitializer, ptr %p, align 16
  %ld35 = load i64, ptr %p, align 8
  ret void
}
; FN-LABEL:   define void @cover_two_cells(
; CHECK:       call void @__tsan_write16(ptr %p)
; CHECK:       call void @__tsan_read8(ptr %p)
; CHECK:       ret void

; An 8-byte store aligned to less than 8 bytes may cross a cell boundary. A
; coverer must lie within one cell, a conservative rule, so the store does not
; cover.
define void @cover_underaligned(ptr %p, i64 %v) nounwind uwtable sanitize_thread {
entry:
  store i64 0, ptr %p, align 4
  %ld36 = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @cover_underaligned(
; CHECK:       call void @__tsan_unaligned_write8(ptr %p)
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK:       ret void

; The covered access must claim one cell too: a misaligned A that over-claims
; its alignment is checked by the runtime as aligned, within one cell, while
; an under-aligned B may reach the next cell.
define i32 @covered_underaligned(ptr %p) nounwind uwtable sanitize_thread {
entry:
  store i32 0, ptr %p, align 4
  %v = load i32, ptr %p, align 1
  ret i32 %v
}
; FN-LABEL:   define i32 @covered_underaligned(
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_unaligned_read4(ptr %p)
; CHECK:       ret i32

; Twin: the same read aligned to its size is covered.
define i32 @covered_aligned(ptr %p) nounwind uwtable sanitize_thread {
entry:
  store i32 0, ptr %p, align 4
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
; FN-LABEL:   define i32 @covered_aligned(
; NODOM:       call void @__tsan_read4(ptr %p)
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK-NOT:   call void @__tsan_read4(ptr %p)
; CHECK:       ret i32

; Twin of the coverer cases above: an aligned 8-byte store lies in one cell
; and covers.
define void @cover_one_cell(ptr %p, i64 %v) nounwind uwtable sanitize_thread {
entry:
  store i64 0, ptr %p, align 8
  %ld37 = load i32, ptr %p, align 4
  ret void
}
; FN-LABEL:   define void @cover_one_cell(
; NODOM:       call void @__tsan_read4(ptr %p)
; CHECK:       call void @__tsan_write8(ptr %p)
; CHECK-NOT:   call void @__tsan_read4(ptr %p)
; CHECK:       ret void

; Vtable pointer store: __tsan_vptr_update cannot cover the plain read.
define void @cover_vptr_store(ptr %this, ptr %v) nounwind uwtable sanitize_thread {
entry:
  store ptr %v, ptr %this, align 8, !tbaa !0
  %ld38 = load ptr, ptr %this, align 8
  ret void
}
; FN-LABEL:   define void @cover_vptr_store(
; CHECK:       call void @__tsan_vptr_update(ptr %this, ptr %v)
; CHECK:       call void @__tsan_read8(ptr %this)
; CHECK:       ret void

; Twin: the same store without vtable TBAA covers the read.
define void @cover_plain_ptr_store(ptr %this, ptr %v) nounwind uwtable sanitize_thread {
entry:
  store ptr %v, ptr %this, align 8
  %ld39 = load ptr, ptr %this, align 8
  ret void
}
; FN-LABEL:   define void @cover_plain_ptr_store(
; NODOM:       call void @__tsan_read8(ptr %this)
; CHECK:       call void @__tsan_write8(ptr %this)
; CHECK-NOT:   call void @__tsan_read8(ptr %this)
; CHECK:       ret void

; ===========================================================================
; Exceptional edges
;
; An invoke's unwind edge is an ordinary CFG edge for the path check: the
; invoke itself is on every path from A to an access in the landing pad. An
; invoke calls a function, not an intrinsic, so it blocks elimination on both
; edges, whatever the callee's attributes.
; ===========================================================================

declare i32 @__gxx_personality_v0(...)
declare void @nosync_nounwind_func() #1

; The invoked callee may synchronize, so the access in the landing pad keeps
; its check.
define void @invoke_unwind_unsafe() uwtable sanitize_thread personality ptr @__gxx_personality_v0 {
entry:
  store i32 1, ptr @g1, align 4
  invoke void @ext_call() to label %cont unwind label %lpad
cont:
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  %ld40 = load i32, ptr @g1, align 4
  resume { ptr, i32 } %lp
}
; FN-LABEL:   define void @invoke_unwind_unsafe(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       invoke void @ext_call()
; CHECK:       landingpad
; CHECK:       call void @__tsan_read4(ptr @g1)

; A nosync callee may still unwind, and the unwinder may take locks that the
; runtime intercepts, so the access in the landing pad keeps its check.
define void @invoke_unwind_nosync() uwtable sanitize_thread personality ptr @__gxx_personality_v0 {
entry:
  store i32 1, ptr @g1, align 4
  invoke void @nosync_func() to label %cont unwind label %lpad
cont:
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  %ld41 = load i32, ptr @g1, align 4
  resume { ptr, i32 } %lp
}
; FN-LABEL:   define void @invoke_unwind_nosync(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       invoke void @nosync_func()
; CHECK:       landingpad
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       resume

; The same with a callee that is nosync and nounwind: the callee may still be
; intercepted, so the landing-pad access keeps its check.
define void @invoke_unwind_nosync_nounwind() uwtable sanitize_thread personality ptr @__gxx_personality_v0 {
entry:
  store i32 1, ptr @g1, align 4
  invoke void @nosync_nounwind_func() to label %cont unwind label %lpad
cont:
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  %ld42 = load i32, ptr @g1, align 4
  resume { ptr, i32 } %lp
}
; FN-LABEL:   define void @invoke_unwind_nosync_nounwind(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       invoke void @nosync_nounwind_func()
; CHECK:       landingpad
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       resume

; An invoke counts as synchronization on its normal edge too, so an access in
; the normal destination keeps its check.
define void @invoke_normal_nosync() uwtable sanitize_thread personality ptr @__gxx_personality_v0 {
entry:
  store i32 1, ptr @g1, align 4
  invoke void @nosync_func() to label %cont unwind label %lpad
cont:
  %ld43 = load i32, ptr @g1, align 4
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}
; FN-LABEL:   define void @invoke_normal_nosync(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       invoke void @nosync_func()
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       landingpad

; The same with a nosync nounwind callee: the access in the normal
; destination keeps its check.
define void @invoke_nosync_nounwind() uwtable sanitize_thread personality ptr @__gxx_personality_v0 {
entry:
  store i32 1, ptr @g1, align 4
  invoke void @nosync_nounwind_func() to label %cont unwind label %lpad
cont:
  %ld44 = load i32, ptr @g1, align 4
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}
; FN-LABEL:   define void @invoke_nosync_nounwind(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       invoke void @nosync_nounwind_func()
; CHECK:       call void @__tsan_read4(ptr @g1)
; CHECK:       landingpad

; ===========================================================================
; Unreachable code
; ===========================================================================

; A read in a block with no predecessors has no node in the dominator tree:
; it keeps its check, although the write in its block comes before it.
define void @unreachable_block() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  ret void
dead:
  store i32 2, ptr @g2, align 4
  %v = load i32, ptr @g2, align 4
  ret void
}
; FN-LABEL:   define void @unreachable_block(
; CHECK:       call void @__tsan_write4(ptr @g1)
; CHECK:       dead:
; CHECK:       call void @__tsan_write4(ptr @g2)
; CHECK:       call void @__tsan_read4(ptr @g2)
; CHECK:       ret void

; Unreachable code may hold a GEP that uses itself, or two GEPs that use each
; other. The pass must still terminate, and the accesses keep their checks.
define void @unreachable_gep_cycles() nounwind uwtable sanitize_thread {
entry:
  store i32 1, ptr @g1, align 4
  ret void
dead:
  %p = getelementptr i8, ptr %p, i64 1
  store i32 2, ptr %p, align 4
  %v1 = load i32, ptr %p, align 4
  %q = getelementptr i8, ptr %r, i64 1
  %r = getelementptr i8, ptr %q, i64 1
  store i32 3, ptr %q, align 4
  %v2 = load i32, ptr %r, align 4
  ret void
}
; FN-LABEL:   define void @unreachable_gep_cycles(
; CHECK:       dead:
; CHECK:       call void @__tsan_write4(ptr %p)
; CHECK:       call void @__tsan_read4(ptr %p)
; CHECK:       call void @__tsan_write4(ptr %q)
; CHECK:       call void @__tsan_read4(ptr %r)
; CHECK:       ret void

; ===========================================================================
; Other coverers
; ===========================================================================

; A vtable pointer load is checked as an ordinary 8-byte read
; (__tsan_vptr_read), so it covers a later vtable pointer load of the same slot.
define ptr @cover_vptr_load(ptr %this) nounwind uwtable sanitize_thread {
entry:
  %v1 = load ptr, ptr %this, align 8, !tbaa !0
  %v2 = load ptr, ptr %this, align 8, !tbaa !0
  ret ptr %v2
}
; FN-LABEL:   define ptr @cover_vptr_load(
; NODOM:       call void @__tsan_vptr_read(ptr %this)
; NODOM:       call void @__tsan_vptr_read(ptr %this)
; CHECK:       call void @__tsan_vptr_read(ptr %this)
; CHECK-NOT:   call void @__tsan_vptr_read(ptr %this)
; CHECK:       ret ptr

; A vtable pointer load and a plain read do not cover each other, so that a
; race is reported with the kind of the access that has it.
define ptr @vptr_load_plain_read(ptr %this) nounwind uwtable sanitize_thread {
entry:
  %v1 = load ptr, ptr %this, align 8, !tbaa !0
  %v2 = load ptr, ptr %this, align 8
  ret ptr %v2
}
; FN-LABEL:   define ptr @vptr_load_plain_read(
; CHECK:       call void @__tsan_vptr_read(ptr %this)
; CHECK:       call void @__tsan_read8(ptr %this)
; CHECK:       ret ptr

define ptr @plain_read_vptr_load(ptr %this) nounwind uwtable sanitize_thread {
entry:
  %v1 = load ptr, ptr %this, align 8
  %v2 = load ptr, ptr %this, align 8, !tbaa !0
  ret ptr %v2
}
; FN-LABEL:   define ptr @plain_read_vptr_load(
; CHECK:       call void @__tsan_read8(ptr %this)
; CHECK:       call void @__tsan_vptr_read(ptr %this)
; CHECK:       ret ptr

; Two uses of undef or poison may have different values, so a read through
; such an address is not covered.
define i32 @undef_index(ptr %p, ptr %q) nounwind uwtable sanitize_thread {
entry:
  %a = getelementptr i32, ptr %p, i64 undef
  store i32 1, ptr %a, align 4
  %b = getelementptr i32, ptr %p, i64 undef
  %v = load i32, ptr %b, align 4
  %c = getelementptr i32, ptr %q, i64 poison
  store i32 1, ptr %c, align 4
  %d = getelementptr i32, ptr %q, i64 poison
  %w = load i32, ptr %d, align 4
  %r = add i32 %v, %w
  ret i32 %r
}
; FN-LABEL:   define i32 @undef_index(
; CHECK:       call void @__tsan_write4(ptr %a)
; CHECK:       call void @__tsan_read4(ptr %b)
; CHECK:       call void @__tsan_write4(ptr %c)
; CHECK:       call void @__tsan_read4(ptr %d)
; CHECK:       ret i32

; A swifterror slot is never instrumented, as a coverer or otherwise.
define void @swifterror_slot(ptr swifterror %err) nounwind uwtable sanitize_thread {
entry:
  store ptr null, ptr %err, align 8
  %e = load ptr, ptr %err, align 8
  ret void
}
; FN-LABEL:   define void @swifterror_slot(
; CHECK-NOT:   call void @__tsan_{{read|write}}
; CHECK:       ret void

attributes #0 = { nosync }
attributes #1 = { nosync nounwind }

!0 = !{!2, !2, i64 0}
!1 = !{!"Simple C/C++ TBAA"}
!2 = !{!"vtable pointer", !1}
