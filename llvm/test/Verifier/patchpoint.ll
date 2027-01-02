; RUN: not opt -passes=verify -disable-output < %s 2>&1 | FileCheck %s

; The patchpoint target must be a constant address (GH233157, GH248218).

declare void @llvm.experimental.patchpoint.void(i64, i32, ptr, i32, ...)
declare i64 @llvm.experimental.patchpoint.i64(i64, i32, ptr, i32, ...)
declare void @callee()

; CHECK: patchpoint: target must be a constant address (null, a global, or a constant integer cast to a pointer)
; CHECK-NEXT: call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 1, i32 15, ptr %fn, i32 0)
define void @argument_target(ptr %fn) {
  call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 1, i32 15, ptr %fn, i32 0)
  ret void
}

; CHECK: patchpoint: target must be a constant address
; CHECK-NEXT: %r = call anyregcc i64 (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.i64(i64 2, i32 15, ptr %fn, i32 0)
define i64 @selected_target(i1 %c) {
  %fn = select i1 %c, ptr @callee, ptr null
  %r = call anyregcc i64 (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.i64(i64 2, i32 15, ptr %fn, i32 0)
  ret i64 %r
}

; CHECK: patchpoint: target must be a constant address
; CHECK-NEXT: call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 3, i32 15, ptr %fn, i32 0)
define void @inttoptr_of_variable(i64 %addr) {
  %fn = inttoptr i64 %addr to ptr
  call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 3, i32 15, ptr %fn, i32 0)
  ret void
}

; CHECK-NOT: patchpoint: target must be a constant address
define void @constant_targets() {
  call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 4, i32 15, ptr null, i32 0)
  call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 5, i32 15, ptr @callee, i32 0)
  call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 6, i32 15, ptr inttoptr (i64 -559038736 to ptr), i32 0)
  %fn = inttoptr i64 -559038736 to ptr
  call void (i64, i32, ptr, i32, ...) @llvm.experimental.patchpoint.void(i64 7, i32 15, ptr %fn, i32 0)
  ret void
}
