; Coroutine calls marked with `coro_elide_safe` that carry operand bundles
; should be elided without crashing, and the bundles should be kept on the
; replacement call.
;
; RUN: opt < %s -S -passes='cgscc(coro-annotation-elide)' | FileCheck %s

%struct.Task = type { ptr }

declare void @print(i32) nounwind

define fastcc void @callee.resume(ptr dereferenceable(1)) {
  tail call void @print(i32 0)
  ret void
}

define fastcc void @callee.destroy(ptr) {
  tail call void @print(i32 1)
  ret void
}

define fastcc void @callee.cleanup(ptr) {
  tail call void @print(i32 2)
  ret void
}

@callee.resumers = internal constant [3 x ptr] [
  ptr @callee.resume, ptr @callee.destroy, ptr @callee.cleanup]

define ptr @callee(i8 %arg) {
entry:
  %task = alloca %struct.Task, align 8
  %id = call token @llvm.coro.id(i32 0, ptr null,
                          ptr @callee,
                          ptr @callee.resumers)
  %alloc = call i1 @llvm.coro.alloc(token %id)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  store ptr %hdl, ptr %task
  ret ptr %task
}

define ptr @callee.noalloc(i8 %arg, ptr dereferenceable(32) align(8) %frame) {
 entry:
  %task = alloca %struct.Task, align 8
  %id = call token @llvm.coro.id(i32 0, ptr null,
                          ptr @callee,
                          ptr @callee.resumers)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  store ptr %hdl, ptr %task
  ret ptr %task
}

; CHECK-LABEL: define ptr @caller_call()
; CHECK: alloca [32 x i8], align 8
; CHECK-NOT: call ptr @callee
; CHECK: call token @llvm.coro.id(i32 0, ptr null, ptr @callee, ptr @callee.resumers)
define ptr @caller_call() #0 {
entry:
  %task = call ptr @callee(i8 0) coro_elide_safe [ "kcfi"(i32 1234) ]
  ret ptr %task
}

; CHECK-LABEL: define ptr @caller_invoke()
; CHECK: alloca [32 x i8], align 8
; CHECK-NOT: invoke ptr @callee
; CHECK: call token @llvm.coro.id(i32 0, ptr null, ptr @callee, ptr @callee.resumers)
define ptr @caller_invoke() #0 personality ptr @__gxx_personality_v0 {
entry:
  %task = invoke ptr @callee(i8 0) coro_elide_safe [ "kcfi"(i32 1234) ]
          to label %cont unwind label %lpad

cont:
  ret ptr %task

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  resume { ptr, i32 } %lp
}

; The inliner rejects calls with unknown bundles. The bundle must be visible on
; the replacement call, so the elision is rolled back and the original call is
; kept.
; CHECK-LABEL: define ptr @caller_unknown_bundle()
; CHECK: call ptr @callee(i8 0) #{{[0-9]+}} [ "unknown"(i32 1234) ]
; CHECK-NOT: call token @llvm.coro.id
define ptr @caller_unknown_bundle() #0 {
entry:
  %task = call ptr @callee(i8 0) coro_elide_safe [ "unknown"(i32 1234) ]
  ret ptr %task
}

declare i32 @__gxx_personality_v0(...)
declare token @llvm.coro.id(i32, ptr, ptr, ptr)
declare ptr @llvm.coro.begin(token, ptr)
declare i1 @llvm.coro.alloc(token)

attributes #0 = { presplitcoroutine }
