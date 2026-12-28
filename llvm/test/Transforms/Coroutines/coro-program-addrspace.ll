; Verify that Switch-ABI coroutine passes (coro-early, coro-split, coro-cleanup)
; use DataLayout::getProgramAddressSpace() for resume/destroy function pointers
; in the coroutine frame, coro.done, coro.promise, and coro.noop without
; introducing addrspacecasts.
; RUN: rm -rf %t && split-file %s %t
; RUN: opt < %t/early-cleanup.ll -passes='module(coro-early),module(coro-cleanup)' -S | FileCheck %s --check-prefix=EARLY-CLEANUP
; RUN: opt < %t/split.ll -passes='cgscc(coro-split)' -S | FileCheck %s --check-prefix=SPLIT

;--- early-cleanup.ll
target datalayout = "e-p:64:64-p200:32:32-P200"

; EARLY-CLEANUP: %NoopCoro.Frame = type { ptr addrspace(200), ptr addrspace(200) }
; EARLY-CLEANUP: @NoopCoro.Frame.Const = private constant %NoopCoro.Frame { ptr addrspace(200) @__NoopCoro_ResumeDestroy, ptr addrspace(200) @__NoopCoro_ResumeDestroy }
; EARLY-CLEANUP-NOT: @NoopCoro.Frame.Const.1

; EARLY-CLEANUP-LABEL: define i1 @check_done(ptr %hdl) addrspace(200)
; EARLY-CLEANUP-NOT: addrspacecast
; EARLY-CLEANUP: %[[FN:.+]] = load ptr addrspace(200), ptr %hdl, align 4
; EARLY-CLEANUP-NEXT: %[[DONE:.+]] = icmp eq ptr addrspace(200) %[[FN]], null
; EARLY-CLEANUP-NEXT: ret i1 %[[DONE]]
define i1 @check_done(ptr %hdl) addrspace(200) {
entry:
  %done = call i1 @llvm.coro.done(ptr %hdl)
  ret i1 %done
}

; With 32-bit program pointers in AS 200, the two resume/destroy function
; pointers occupy 8 bytes (2 * 4B) rather than 16 bytes (2 * 8B).
; EARLY-CLEANUP-LABEL: define ptr @get_promise(ptr %hdl) addrspace(200)
; EARLY-CLEANUP-NOT: addrspacecast
; EARLY-CLEANUP: %[[P:.+]] = getelementptr inbounds i8, ptr %hdl, i64 8
; EARLY-CLEANUP-NEXT: ret ptr %[[P]]
define ptr @get_promise(ptr %hdl) addrspace(200) {
entry:
  %p = call ptr @llvm.coro.promise(ptr %hdl, i32 4, i1 false)
  ret ptr %p
}

; EARLY-CLEANUP-LABEL: define ptr @get_noop_1() addrspace(200)
; EARLY-CLEANUP: ret ptr @NoopCoro.Frame.Const
define ptr @get_noop_1() addrspace(200) {
entry:
  %n = call ptr @llvm.coro.noop()
  ret ptr %n
}

; EARLY-CLEANUP-LABEL: define ptr @get_noop_2() addrspace(200)
; EARLY-CLEANUP: ret ptr @NoopCoro.Frame.Const
define ptr @get_noop_2() addrspace(200) {
entry:
  %n = call ptr @llvm.coro.noop()
  ret ptr %n
}

; EARLY-CLEANUP-LABEL: define internal void @__NoopCoro_ResumeDestroy(ptr %0) addrspace(200)

declare i1 @llvm.coro.done(ptr)
declare ptr @llvm.coro.promise(ptr, i32, i1)
declare ptr @llvm.coro.noop()

;--- split.ll
target datalayout = "e-p:64:64-p200:32:32-P200"

; SPLIT: @f.resumers = private constant [3 x ptr addrspace(200)] [ptr addrspace(200) @f.resume, ptr addrspace(200) @f.destroy, ptr addrspace(200) @f.cleanup]
; SPLIT-LABEL: define ptr @f() addrspace(200)
; SPLIT: store ptr addrspace(200) @f.resume, ptr %hdl
; SPLIT: store ptr addrspace(200) @f.destroy, ptr %destroy.addr
; SPLIT-LABEL: define internal void @f.resume(ptr noundef nonnull align 4 dereferenceable(12) %hdl) addrspace(200)
; SPLIT-NOT: addrspacecast
define ptr @f() addrspace(200) presplitcoroutine {
entry:
  %f1 = addrspacecast ptr addrspace(200) @f to ptr
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr %f1, ptr null)
  %size = call i32 @llvm.coro.size.i32()
  %alloc = call addrspace(200) ptr @malloc(i32 %size)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr %alloc)
  %0 = call i8 @llvm.coro.suspend(token none, i1 false)
  switch i8 %0, label %suspend [i8 0, label %resume
                                i8 1, label %cleanup]
resume:
  br label %cleanup

cleanup:
  %mem = call ptr @llvm.coro.free(token %id, ptr %hdl)
  call addrspace(200) void @free(ptr %mem)
  br label %suspend

suspend:
  call void @llvm.coro.end(ptr %hdl, i1 false, token none)
  ret ptr %hdl
}

declare token @llvm.coro.id(i32, ptr, ptr, ptr)
declare i32 @llvm.coro.size.i32()
declare ptr @llvm.coro.begin(token, ptr)
declare i8 @llvm.coro.suspend(token, i1)
declare ptr @llvm.coro.free(token, ptr)
declare void @llvm.coro.end(ptr, i1, token)

declare noalias ptr @malloc(i32) addrspace(200)
declare void @free(ptr) addrspace(200)
