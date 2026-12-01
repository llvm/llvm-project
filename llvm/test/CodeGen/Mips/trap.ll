; RUN: llc -mtriple=mipsel -mcpu=mips32 < %s | FileCheck %s
; RUN: llc -mtriple=mipsel -mcpu=mips1 < %s | FileCheck %s --check-prefix=MIPS1

; Like GCC, trap with teq $0, $0 from MIPS II on, and with break before.

declare void @llvm.trap()

define void @f1() {
entry:
  call void @llvm.trap()
  unreachable

; CHECK:        teq $zero, $zero
; MIPS1:        break
}
