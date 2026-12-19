; RUN: llvm-as -disable-output %s

declare void @llvm.icall.branch.funnel(...)

@vt1 = constant ptr @target1
@vt2 = constant ptr @target2
declare void @target1(ptr)
declare void @target2(ptr)

define void @one_pair(ptr %s, ...) {
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt1, ptr @target1, ...)
  ret void
}

define void @two_pairs(ptr %s, ...) {
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt1, ptr @target1, ptr @vt2, ptr @target2, ...)
  ret void
}

define void @offset_address(ptr %s, ...) {
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr getelementptr (i8, ptr @vt1, i64 8), ptr @target1, ...)
  ret void
}
