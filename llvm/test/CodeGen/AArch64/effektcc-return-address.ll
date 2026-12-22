; RUN: llc -mtriple=arm64-apple-macosx -reserve-regs-for-regalloc=X20,X21 < %s | FileCheck %s

; The address of an effektcc function's return address is x21 at entry, a
; plain move when the function has no frame.

declare ptr @llvm.addressofreturnaddress.p0()
declare void @keep(ptr)

define effektcc void @f() {
; CHECK-LABEL: f:
; CHECK: mov x0, x21
; CHECK-NOT: add x{{[0-9]+}}, x21, #0
  %a = call ptr @llvm.addressofreturnaddress.p0()
  call void @keep(ptr %a)
  ret void
}
