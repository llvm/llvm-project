; RUN: llc -mtriple=mipsel -mcpu=mips32r2 -mattr=+micromips \
; RUN:     -verify-machineinstrs -filetype=obj -o - %s \
; RUN:   | llvm-objdump --no-print-imm-hex -d - | FileCheck %s
; RUN: llc -mtriple=mipsel -mcpu=mips32r2 -mattr=+micromips,+fpxx \
; RUN:     -verify-machineinstrs -filetype=obj -o - %s \
; RUN:   | llvm-objdump --no-print-imm-hex -d - | FileCheck %s

;; Spills and reloads of an f64 in FP32/FPXX registers must be emitted with the
;; microMIPS encodings of sdc1 and ldc1.

declare void @g()

define double @f(double %x) {
; CHECK-LABEL: <f>:
; CHECK:       9d ba 18 00 {{.*}}sdc1 $f20, 24($sp)
; CHECK:       9d be 18 00 {{.*}}ldc1 $f20, 24($sp)
  call void @g()
  ret double %x
}
