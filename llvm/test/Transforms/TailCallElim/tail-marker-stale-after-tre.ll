; RUN: opt < %s -passes=tailcallelim -S | FileCheck %s

; markTails() runs before the recursion is eliminated.  At that moment the
; only pointers that can reach @llvm.memcpy in %if.then come from our caller
; -- %agg.result and %b are both parameters -- so marking it `tail` is true,
; and markTails does mark it.
;
; Eliminating the recursion then makes the argument PHI for %b carry
; %byval-temp, an alloca of THIS frame.  The `tail` marker is now false: the
; memcpy does read our own frame.  Left in place, alias analysis believes it
; and reports that the memcpy cannot read %byval-temp, so DSE deletes every
; store feeding it and the computation disappears.

%struct.Big = type { [5 x i64] }

; The PHI reaching %b in %if.then can be %byval-temp, an alloca of this
; frame, so no call in this function may keep a `tail` marker that claims
; otherwise.
; CHECK-LABEL: define internal void @big_step(
; CHECK-NOT:   tail call
define internal void @big_step(ptr sret(%struct.Big) align 8 %agg.result, i64 %n, ptr readonly align 8 dead_on_return %b) {
entry:
  %byval-temp = alloca %struct.Big, align 8
  %cmp = icmp eq i64 %n, 0
  br i1 %cmp, label %if.then, label %if.end

if.then:
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %agg.result, ptr align 8 %b, i64 40, i1 false)
  ret void

if.end:
  %sub = add nsw i64 %n, -1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %byval-temp, ptr align 8 %b, i64 40, i1 false)
  musttail call void @big_step(ptr sret(%struct.Big) align 8 %agg.result, i64 %sub, ptr align 8 dead_on_return %byval-temp)
  ret void
}

; Same shape with no alloca in play: the marker markTails adds stays valid.
; Nothing here can carry an alloca, so the marker markTails adds is still
; true and must be kept -- the fix has to be a scalpel, not a hammer.
; CHECK-LABEL: define internal void @no_alloca(
; CHECK:       tail call void @llvm.memcpy
define internal void @no_alloca(ptr sret(%struct.Big) align 8 %agg.result, i64 %n, ptr readonly align 8 dead_on_return %b) {
entry:
  %cmp = icmp eq i64 %n, 0
  br i1 %cmp, label %if.then, label %if.end

if.then:
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %agg.result, ptr align 8 %b, i64 40, i1 false)
  ret void

if.end:
  %sub = add nsw i64 %n, -1
  musttail call void @no_alloca(ptr sret(%struct.Big) align 8 %agg.result, i64 %sub, ptr align 8 dead_on_return %b)
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
