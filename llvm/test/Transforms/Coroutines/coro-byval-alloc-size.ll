; Spilling a byval argument must copy the alloc size of the byval type, not its
; store size: x86_fp80 has a store size of 10 bytes but an alloc size of 16.
; RUN: opt < %s -mtriple=x86_64-unknown-linux-gnu -passes='module(coro-early),cgscc(coro-split)' -S | FileCheck %s

@result = global i8 0

; CHECK-LABEL: define ptr @f(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 16 %{{.*}}, ptr align 16 %arg, i64 16, i1 false)
define ptr @f(ptr byval(x86_fp80) %arg) presplitcoroutine {
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr null, ptr null)
  %size = call i32 @llvm.coro.size.i32()
  %mem = call ptr @malloc(i32 %size)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr %mem)
  %s = call i8 @llvm.coro.suspend(token none, i1 false)
  switch i8 %s, label %suspend [i8 0, label %resume
                                i8 1, label %suspend]
resume:
  %byte.addr = getelementptr i8, ptr %arg, i64 10
  %byte = load i8, ptr %byte.addr, align 1
  store i8 %byte, ptr @result, align 1
  br label %suspend
suspend:
  call void @llvm.coro.end(ptr %hdl, i1 false, token none)
  ret ptr %hdl
}

declare token @llvm.coro.id(i32, ptr, ptr, ptr)
declare i32 @llvm.coro.size.i32()
declare ptr @llvm.coro.begin(token, ptr)
declare i8 @llvm.coro.suspend(token, i1)
declare void @llvm.coro.end(ptr, i1, token)
declare noalias ptr @malloc(i32)
