; RUN: llvm-as < %s | llvm-dis | FileCheck %s

@im_layout = external global [2 x i64]
@pin_layout = external global [2 x i64]

; CHECK-LABEL: define ptr @test_retag_reg(ptr %p) {
; CHECK-NEXT: %r = call ptr @llvm.borsan.retag.reg(ptr %p, i64 8, i8 11, ptr @im_layout, ptr @pin_layout)
; CHECK-NEXT: ret ptr %r
define ptr @test_retag_reg(ptr %p) {
  %r = call ptr @llvm.borsan.retag.reg(ptr %p, i64 8, i8 11, ptr @im_layout, ptr @pin_layout)
  ret ptr %r
}

; CHECK-LABEL: define void @test_retag_mem(ptr %slot) {
; CHECK-NEXT: call void @llvm.borsan.retag.mem(ptr %slot, i64 16, i8 10, ptr null, ptr null)
; CHECK-NEXT: ret void
define void @test_retag_mem(ptr %slot) {
  call void @llvm.borsan.retag.mem(ptr %slot, i64 16, i8 10, ptr null, ptr null)
  ret void
}

; CHECK: declare ptr @llvm.borsan.retag.reg(ptr, i64 immarg, i8 immarg, ptr, ptr) #[[ATTR:[0-9]+]]
; CHECK: declare void @llvm.borsan.retag.mem(ptr, i64 immarg, i8 immarg, ptr, ptr) #[[ATTR]]
; CHECK: attributes #[[ATTR]] = { nomerge nounwind }
declare ptr @llvm.borsan.retag.reg(ptr, i64 immarg, i8 immarg, ptr, ptr)
declare void @llvm.borsan.retag.mem(ptr, i64 immarg, i8 immarg, ptr, ptr)
