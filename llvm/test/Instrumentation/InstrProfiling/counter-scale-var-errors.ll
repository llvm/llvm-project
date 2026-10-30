; Test that -instrprof-counter-scale-var rejects a name that isn't a
; non-constant integer variable.

; RUN: not opt < %s -S -passes=instrprof -instrprof-counter-scale-var=func 2>&1 | FileCheck %s -DNAME=func
; RUN: not opt < %s -S -passes=instrprof -instrprof-counter-scale-var=const_scale 2>&1 | FileCheck %s -DNAME=const_scale
; RUN: not opt < %s -S -passes=instrprof -instrprof-counter-scale-var=ptr_scale 2>&1 | FileCheck %s -DNAME=ptr_scale

; CHECK: error: -instrprof-counter-scale-var: '[[NAME]]' must be a non-constant integer variable

target triple = "arm64-apple-macosx14.0.0"

@const_scale = thread_local constant i64 1
@ptr_scale = thread_local global ptr null
declare void @func()

@__profn_foo = private constant [3 x i8] c"foo"

define void @foo() {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 1, i32 0)
  ret void
}

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)
