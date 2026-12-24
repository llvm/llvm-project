; RUN: not llvm-as -disable-output < %s 2>&1 | FileCheck %s

declare void @llvm.icall.branch.funnel(...)

@vt = constant ptr @target
declare void @target(ptr)

define void @not_musttail(ptr %s, ...) {
  ; CHECK: llvm.icall.branch.funnel must be called with musttail
  ; CHECK-NEXT: call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ptr @target)
  call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ptr @target)
  ret void
}

define void @no_operands(...) {
  ; CHECK: llvm.icall.branch.funnel requires a selector and one or more address/target pairs
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(...)
  musttail call void (...) @llvm.icall.branch.funnel(...)
  ret void
}

define void @selector_only(ptr %s, ...) {
  ; CHECK: llvm.icall.branch.funnel requires a selector and one or more address/target pairs
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ...)
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ...)
  ret void
}

define void @unpaired_address(ptr %s, ...) {
  ; CHECK: llvm.icall.branch.funnel requires a selector and one or more address/target pairs
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ...)
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ...)
  ret void
}

define void @trailing_address(ptr %s, ...) {
  ; CHECK: llvm.icall.branch.funnel requires a selector and one or more address/target pairs
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ptr @target, ptr @vt, ...)
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ptr @target, ptr @vt, ...)
  ret void
}

define void @selector_not_pointer(i64 %s, ...) {
  ; CHECK: llvm.icall.branch.funnel selector must be a pointer
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(i64 %s, ptr @vt, ptr @target, ...)
  musttail call void (...) @llvm.icall.branch.funnel(i64 %s, ptr @vt, ptr @target, ...)
  ret void
}

define void @address_not_pointer(ptr %s, i64 %a, ...) {
  ; CHECK: llvm.icall.branch.funnel address must be a pointer
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(ptr %s, i64 %a, ptr @target, ...)
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, i64 %a, ptr @target, ...)
  ret void
}

define void @address_not_global(ptr %s, ptr %a, ...) {
  ; CHECK: llvm.icall.branch.funnel address must be a constant offset from a global object
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr %a, ptr @target, ...)
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr %a, ptr @target, ...)
  ret void
}

define void @target_not_global(ptr %s, ptr %t, ...) {
  ; CHECK: llvm.icall.branch.funnel target must be a global value
  ; CHECK-NEXT: musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ptr %t, ...)
  musttail call void (...) @llvm.icall.branch.funnel(ptr %s, ptr @vt, ptr %t, ...)
  ret void
}
