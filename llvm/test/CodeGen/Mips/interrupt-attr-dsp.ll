; RUN: llc -mcpu=mips32r2 -mattr=+dsp -mtriple=mipsel -relocation-model=static \
; RUN:     -verify-machineinstrs -o - %s | FileCheck %s
; RUN: llc -mcpu=mips32r2 -mtriple=mipsel -relocation-model=static \
; RUN:     -verify-machineinstrs -o - %s | FileCheck %s -check-prefix=NODSP

; With the DSP ASE, an interrupt handler that makes a call also saves and
; restores the accumulators $ac1 to $ac3, like GCC does.

define void @isr_call() #0 {
; CHECK-LABEL: isr_call:
; CHECK:       mflo $26
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mfhi $26
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mfhi $26, $ac1
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mfhi $26, $ac2
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mfhi $26, $ac3
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mflo $26, $ac1
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mflo $26, $ac2
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mflo $26, $ac3
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  jal write
; CHECK-NEXT:  nop
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mtlo $26, $ac3
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mtlo $26, $ac2
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mtlo $26, $ac1
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mthi $26, $ac3
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mthi $26, $ac2
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mthi $26, $ac1
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mthi $26
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mtlo $26
; CHECK:       eret

; NODSP-LABEL: isr_call:
; NODSP-NOT:   $ac{{[1-3]}}
; NODSP:       eret
  call void @write()
  ret void
}

declare void @write()

attributes #0 = { nounwind "interrupt"="sw0" }
