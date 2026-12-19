; Verify that coro-elide emits an addrspacecast when the target's alloca address
; space (A5) differs from the coroutine frame pointer's address space (AS 0).
; RUN: opt < %s -passes='coro-elide' -S | FileCheck %s

target datalayout = "e-p:64:64-A5"

%"bar.Frame" = type { ptr, ptr, i32, i1 }
@"bar.resumers" = private constant [3 x ptr] [ptr @"bar.resume", ptr @"bar.destroy", ptr @"bar.cleanup"]

declare void @"bar"()
declare fastcc void @"bar.resume"(ptr align 8 dereferenceable(24))
declare fastcc void @"bar.destroy"(ptr align 8 dereferenceable(24))
declare fastcc void @"bar.cleanup"(ptr align 8 dereferenceable(24))

; CHECK-LABEL: define void @caller()
; CHECK-NEXT:  entry:
; CHECK-NEXT:    [[FRAME:%.*]] = alloca [24 x i8], align 8, addrspace(5)
; CHECK-NEXT:    [[VFRAME:%.*]] = addrspacecast ptr addrspace(5) [[FRAME]] to ptr
; CHECK-NEXT:    [[ID:%.*]] = call token @llvm.coro.id.p0(i32 16, ptr null, ptr @bar, ptr @bar.resumers)
; CHECK-NEXT:    call fastcc void @bar.resume(ptr [[VFRAME]])
; CHECK-NEXT:    call fastcc void @bar.cleanup(ptr [[VFRAME]])
; CHECK-NEXT:    ret void
define void @caller() {
entry:
  %id = call token @llvm.coro.id(i32 16, ptr null, ptr @"bar", ptr @"bar.resumers")
  %need.alloc = call i1 @llvm.coro.alloc(token %id)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  %resume = call ptr @llvm.coro.subfn.addr(ptr %hdl, i8 0)
  call fastcc void %resume(ptr %hdl)
  %destroy = call ptr @llvm.coro.subfn.addr(ptr %hdl, i8 1)
  call fastcc void %destroy(ptr %hdl)
  ret void
}

declare token @llvm.coro.id(i32, ptr, ptr, ptr)
declare i1 @llvm.coro.alloc(token)
declare ptr @llvm.coro.begin(token, ptr)
declare ptr @llvm.coro.subfn.addr(ptr, i8)
