; RUN: llc -mtriple=mipsel -mcpu=mips32r2 -mattr=+micromips,+fp64 \
; RUN:     -verify-machineinstrs -filetype=obj -o - %s \
; RUN:   | llvm-objdump --no-print-imm-hex -d - | FileCheck %s

;; Spills, reloads and copies of an f64 in 64-bit FPRs must be emitted with the
;; microMIPS encodings of sdc1, ldc1 and mov.d.

declare void @g()

define double @f(double %x) {
; CHECK-LABEL: <f>:
; CHECK:       9d ba 18 00 {{.*}}sdc1 $f20, 24($sp)
; CHECK:       8c 56 7b 20 {{.*}}mov.d $f20, $f12
; CHECK:       14 54 7b 20 {{.*}}mov.d $f0, $f20
; CHECK:       9d be 18 00 {{.*}}ldc1 $f20, 24($sp)
  call void @g()
  ret double %x
}
