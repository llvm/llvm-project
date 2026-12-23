; RUN: llvm-mc -triple avr -show-encoding < %s | FileCheck %s
; RUN: llvm-mc -filetype=obj -triple avr < %s \
; RUN:     | llvm-objdump -r - | FileCheck --check-prefix=INST %s

; In data directives '.' is the current location, unlike in instruction
; operands where it is the location after the instruction.

.byte .
.short .

; CHECK: .byte .Ltmp0
; CHECK: .short .Ltmp1

; INST: R_AVR_8 .text
; INST-NEXT: R_AVR_16 .text+0x1
