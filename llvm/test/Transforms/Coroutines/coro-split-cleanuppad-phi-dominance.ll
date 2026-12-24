; Tests that rewritePHIsForCleanupPad preserves SSA dominance when incoming PHI
; values in a cleanuppad do not dominate the inserted .corodispatch block, both
; when the value does not cross a suspend point (threaded through a dispatcher
; PHI) and when it crosses a suspend point (reloaded in the dedicated case
; block without hitting multi-edge PHI assertions or poison corruption).
; RUN: opt < %s -passes='cgscc(coro-split),verify' -S | FileCheck %s

declare i32 @__CxxFrameHandler3(...)
declare ptr @get_ptr()
declare i32 @get_i32()
declare void @use_ptr(ptr)
declare void @use_i32(i32)
declare i32 @llvm.smax.i32(i32, i32)
declare token @llvm.coro.id(i32, ptr readnone, ptr readonly captures(none), ptr)
declare ptr @llvm.coro.begin(token, ptr writeonly)
declare i8 @llvm.coro.suspend(token, i1)
declare void @llvm.coro.end(ptr, i1, token)

; Case 1: Incoming value is a PHI defined in a catchswitch predecessor
; (does not dominate outer.cleanup.corodispatch, does not cross a suspend).
define void @non_dom_catchswitch_phi() presplitcoroutine personality ptr @__CxxFrameHandler3 {
; CHECK-LABEL: define void @non_dom_catchswitch_phi()
; CHECK: outer.cleanup.corodispatch:
; CHECK-DAG: %val.corodispatch = phi ptr [ %val, %dispatch ], [ poison, %PostSpill ]
; CHECK: outer.cleanup.from.dispatch:
; CHECK: %val.outer.cleanup = phi ptr [ %val.corodispatch, %outer.cleanup.corodispatch ]
; CHECK: outer.cleanup:
; CHECK: call void @use_ptr(ptr %val2)
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr null, ptr null)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  %a = invoke ptr @get_ptr()
          to label %cont unwind label %outer.cleanup

cont:
  %b = invoke ptr @get_ptr()
          to label %cont2 unwind label %cleanup1

cont2:
  %c = invoke ptr @get_ptr()
          to label %ret unwind label %cleanup2

ret:
  ret void

cleanup1:
  %cp1 = cleanuppad within none []
  cleanupret from %cp1 unwind label %dispatch

cleanup2:
  %cp2 = cleanuppad within none []
  cleanupret from %cp2 unwind label %dispatch

dispatch:
  %val = phi ptr [ %a, %cleanup1 ], [ %b, %cleanup2 ]
  %cs = catchswitch within none [label %catch] unwind label %outer.cleanup

catch:
  %catchpad = catchpad within %cs [ptr null, i32 64, ptr null]
  ret void

outer.cleanup:
  %val2 = phi ptr [ null, %entry ], [ %val, %dispatch ]
  %cp3 = cleanuppad within none []
  call void @use_ptr(ptr %val2) [ "funclet"(token %cp3) ]
  ret void
}

; Case 2: Incoming value is a non-PHI instruction (llvm.smax.i32) computed in a
; branch before an inner catchswitch (does not dominate outer.cleanup).
define void @non_dom_branch_def(i1 %cond) presplitcoroutine personality ptr @__CxxFrameHandler3 {
; CHECK-LABEL: define void @non_dom_branch_def(i1 %cond)
; CHECK: outer.cleanup.corodispatch:
; CHECK-DAG: %clamped.corodispatch = phi i32
; CHECK: outer.cleanup:
; CHECK: call void @use_i32(i32 %res)
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr null, ptr null)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  br i1 %cond, label %branch, label %other

branch:
  %raw = invoke i32 @get_i32()
          to label %branch.cont unwind label %outer.cleanup

branch.cont:
  %clamped = call i32 @llvm.smax.i32(i32 %raw, i32 0)
  %next = invoke i32 @get_i32()
          to label %ret unwind label %inner.dispatch

other:
  %o = invoke i32 @get_i32()
          to label %ret unwind label %outer.cleanup

ret:
  ret void

inner.dispatch:
  %cs = catchswitch within none [label %inner.catch] unwind label %outer.cleanup

inner.catch:
  %cp = catchpad within %cs [ptr null, i32 64, ptr null]
  catchret from %cp to label %ret

outer.cleanup:
  %res = phi i32 [ 0, %branch ], [ 0, %other ], [ %clamped, %inner.dispatch ]
  %ocp = cleanuppad within none []
  call void @use_i32(i32 %res) [ "funclet"(token %ocp) ]
  ret void
}

; Case 3: Non-dominating incoming values (both an opaque call and a
; materializable add) live across a suspend point into a cleanuppad with a
; catchswitch predecessor. Must spill and reload inside the dedicated case
; block (never asserting on multi-edge PHIs or reading poison).
define ptr @non_dom_across_suspend(i1 %cond) presplitcoroutine personality ptr @__CxxFrameHandler3 {
; CHECK-LABEL: define ptr @non_dom_across_suspend(i1 %cond)
; CHECK: store i32 %opaque, ptr %opaque.spill.addr, align 4
; CHECK: %mat = add i32 %opaque, 7
; CHECK: store i32 %mat, ptr %mat.spill.addr, align 4
; CHECK: outer.cleanup.corodispatch:
; CHECK-NOT: .corodispatch = phi
; CHECK: %ocp = cleanuppad within none []
; CHECK: outer.cleanup.from.inner.dispatch:
; CHECK-DAG: %opaque.reload = load i32, ptr %opaque.reload.addr, align 4
; CHECK-DAG: %mat.reload = load i32, ptr %mat.reload.addr, align 4
;
; CHECK-LABEL: define internal void @non_dom_across_suspend.resume(
; CHECK: outer.cleanup.corodispatch:
; CHECK-NOT: .corodispatch = phi
; CHECK: %ocp = cleanuppad within none []
; CHECK: outer.cleanup.from.inner.dispatch:
; CHECK-DAG: %opaque.reload = load i32, ptr %opaque.reload.addr, align 4
; CHECK-DAG: %mat.reload = load i32, ptr %mat.reload.addr, align 4
; CHECK: outer.cleanup:
; CHECK: %res1 = phi i32 [ %.outer.cleanup3, %outer.cleanup.from.branch ], [ %.outer.cleanup, %outer.cleanup.from.other ], [ %opaque.reload, %outer.cleanup.from.inner.dispatch ]
; CHECK: %res2 = phi i32 [ %.outer.cleanup4, %outer.cleanup.from.branch ], [ %.outer.cleanup2, %outer.cleanup.from.other ], [ %mat.reload, %outer.cleanup.from.inner.dispatch ]
; CHECK: call void @use_i32(i32 %res1)
; CHECK: call void @use_i32(i32 %res2)
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr @non_dom_across_suspend, ptr null)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  br i1 %cond, label %branch, label %other

branch:
  %opaque = invoke i32 @get_i32()
          to label %branch.mat unwind label %outer.cleanup

branch.mat:
  %mat = add i32 %opaque, 7
  %s = call i8 @llvm.coro.suspend(token none, i1 false)
  switch i8 %s, label %suspend [
    i8 0, label %after.suspend
    i8 1, label %suspend
  ]

after.suspend:
  %after = invoke i32 @get_i32()
          to label %suspend unwind label %inner.dispatch

other:
  %o = invoke i32 @get_i32()
          to label %suspend unwind label %outer.cleanup

inner.dispatch:
  %cs = catchswitch within none [label %inner.catch] unwind label %outer.cleanup

inner.catch:
  %cp = catchpad within %cs [ptr null, i32 64, ptr null]
  catchret from %cp to label %suspend

outer.cleanup:
  %res1 = phi i32 [ 0, %branch ], [ 0, %other ], [ %opaque, %inner.dispatch ]
  %res2 = phi i32 [ 0, %branch ], [ 0, %other ], [ %mat, %inner.dispatch ]
  %ocp = cleanuppad within none []
  call void @use_i32(i32 %res1) [ "funclet"(token %ocp) ]
  call void @use_i32(i32 %res2) [ "funclet"(token %ocp) ]
  cleanupret from %ocp unwind to caller

suspend:
  call void @llvm.coro.end(ptr %hdl, i1 false, token none)
  ret ptr %hdl
}
