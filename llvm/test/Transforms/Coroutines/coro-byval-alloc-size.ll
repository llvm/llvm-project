; LangRef specifies the byval copy as a memcpy of the allocation size; Test that x86_fp80 byval spill includes tail padding.
; RUN: opt < %s -passes='cgscc(coro-split),simplifycfg,early-cse' -S | FileCheck %s

target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"

@result = global i8 0

define ptr @f(ptr byval(x86_fp80) align 16 %arg) presplitcoroutine {
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr @f, ptr null)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  %s = call i8 @llvm.coro.suspend(token none, i1 false)
  switch i8 %s, label %suspend [i8 0, label %resume
                                i8 1, label %suspend]
resume:
  %p = getelementptr i8, ptr %arg, i64 10
  %b = load i8, ptr %p, align 1
  store i8 %b, ptr @result, align 1
  br label %suspend
suspend:
  call void @llvm.coro.end(ptr %hdl, i1 false, token none)
  ret ptr %hdl
}

; CHECK: call void @llvm.memcpy.p0.p0.i64({{.*}}i64 16,

declare token @llvm.coro.id(i32, ptr, ptr, ptr)
declare ptr @llvm.coro.begin(token, ptr)
declare i8 @llvm.coro.suspend(token, i1)
declare void @llvm.coro.end(ptr, i1, token)
