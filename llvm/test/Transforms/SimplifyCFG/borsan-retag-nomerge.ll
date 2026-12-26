; RUN: opt -passes='simplifycfg<hoist-common-insts;sink-common-insts>' -S < %s | FileCheck %s
; Verify IntrNoMerge prevents SimplifyCFG from sinking/hoisting retag intrinsics.

declare ptr @llvm.borsan.retag.reg(ptr, i64 immarg, i8 immarg, ptr, ptr)
declare void @llvm.borsan.retag.mem(ptr, i64 immarg, i8 immarg, ptr, ptr)

; CHECK-LABEL: define ptr @no_sink_retag_reg(
; CHECK: then:
; CHECK-NEXT: call ptr @llvm.borsan.retag.reg(ptr %p, i64 4, i8 10, ptr null, ptr null)
; CHECK: else:
; CHECK-NEXT: call ptr @llvm.borsan.retag.reg(ptr %p, i64 4, i8 10, ptr null, ptr null)
define ptr @no_sink_retag_reg(i1 %cond, ptr %p) {
entry:
  br i1 %cond, label %then, label %else

then:
  %r1 = call ptr @llvm.borsan.retag.reg(ptr %p, i64 4, i8 10, ptr null, ptr null)
  br label %join

else:
  %r2 = call ptr @llvm.borsan.retag.reg(ptr %p, i64 4, i8 10, ptr null, ptr null)
  br label %join

join:
  %r = phi ptr [ %r1, %then ], [ %r2, %else ]
  ret ptr %r
}

; CHECK-LABEL: define void @no_sink_retag_mem(
; CHECK: then:
; CHECK-NEXT: call void @llvm.borsan.retag.mem(ptr %p, i64 4, i8 10, ptr null, ptr null)
; CHECK: else:
; CHECK-NEXT: call void @llvm.borsan.retag.mem(ptr %p, i64 4, i8 10, ptr null, ptr null)
define void @no_sink_retag_mem(i1 %cond, ptr %p) {
entry:
  br i1 %cond, label %then, label %else

then:
  call void @llvm.borsan.retag.mem(ptr %p, i64 4, i8 10, ptr null, ptr null)
  br label %join

else:
  call void @llvm.borsan.retag.mem(ptr %p, i64 4, i8 10, ptr null, ptr null)
  br label %join

join:
  ret void
}
