; RUN: opt -S -passes=hotcoldsplit -hotcoldsplit-threshold=-1 < %s | FileCheck %s

; The cold region holds the lifetime of a variable-sized alloca. Its size does
; not become an input of the outlined function, so the alloca stays in the
; caller and its address is passed.

declare void @llvm.lifetime.start.p0(ptr captures(none))
declare void @llvm.lifetime.end.p0(ptr captures(none))
declare void @use(ptr)
declare void @sink() cold

; CHECK-LABEL: define void @foo(
; CHECK:         %buf = alloca i8, i64 %n
; CHECK:         call void @foo.cold.1(ptr %buf)
; CHECK-LABEL: define internal void @foo.cold.1(ptr %buf)
; CHECK-NOT:     alloca
; CHECK:         call void @use(ptr %buf)
define void @foo(i1 %c, i64 %n) {
entry:
  %buf = alloca i8, i64 %n
  br i1 %c, label %cold, label %exit

cold:
  call void @llvm.lifetime.start.p0(ptr %buf)
  call void @use(ptr %buf)
  call void @llvm.lifetime.end.p0(ptr %buf)
  call void @sink()
  br label %exit

exit:
  ret void
}
