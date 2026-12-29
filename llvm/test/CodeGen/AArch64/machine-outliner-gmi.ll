; RUN: llc -mtriple=aarch64 -mattr=+mte -enable-machine-outliner=always \
; RUN:   -stop-after=machine-outliner -verify-machineinstrs %s -o - | FileCheck %s

; GMI is not duplicable. Keep it in both callers and outline the common tail.
; CHECK-LABEL: name: f
; CHECK:       = GMI
; CHECK-NEXT:  TCRETURNdi [[FN:@OUTLINED_FUNCTION_[0-9]+]]
; CHECK-LABEL: name: g
; CHECK:       = GMI
; CHECK-NEXT:  TCRETURNdi [[FN]]

declare i64 @llvm.aarch64.gmi(ptr, i64)

define i64 @f(ptr %p, i64 %mask) noredzone minsize nounwind {
  %v = call i64 @llvm.aarch64.gmi(ptr %p, i64 %mask)
  %x = add i64 %v, 7
  %y = xor i64 %x, 1
  ret i64 %y
}

define i64 @g(ptr %p, i64 %mask) noredzone minsize nounwind {
  %v = call i64 @llvm.aarch64.gmi(ptr %p, i64 %mask)
  %x = add i64 %v, 7
  %y = xor i64 %x, 1
  ret i64 %y
}
