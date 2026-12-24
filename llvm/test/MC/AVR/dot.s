; RUN: llvm-mc -triple avr -mattr=sram,jmpcall -show-encoding < %s | FileCheck %s
; RUN: llvm-mc -filetype=obj -triple avr -mattr=sram,jmpcall < %s \
; RUN:     | llvm-objdump --no-print-imm-hex -dr --mattr=sram,jmpcall - \
; RUN:     | FileCheck --check-prefix=INST %s

; AVR evaluates '.' in instruction operands to the location after the
; instruction, regardless of the instruction size or how the expression is
; written.

  lds   r0, .
  sts   ., r0
  lds   r0, (.+2)
  lds   r0, +.
  lds   r0, 1+.
  ldi   r16, lo8(.)
  ldi   r16, lo8((.+1))
  rjmp  .
  rjmp  (.+2)
  rcall .
  brne  .
  call  .
  jmp   .

; CHECK: lds   r0, .Ltmp0
; CHECK: sts   .Ltmp1, r0
; CHECK: lds   r0, .Ltmp2+2
; CHECK: lds   r0, +.Ltmp3
; CHECK: lds   r0, 1+.Ltmp4
; CHECK: ldi   r16, lo8(.Ltmp5)
; CHECK: ldi   r16, lo8(.Ltmp6+1)
; CHECK: rjmp  .Ltmp7
; CHECK: rjmp  .Ltmp8+2
; CHECK: rcall .Ltmp9
; CHECK: brne  .Ltmp10
; CHECK: call  .Ltmp11
; CHECK: jmp   .Ltmp12

; INST-LABEL: <.text>:
; INST-NEXT: 00 90 00 00   lds   r0, 0
; INST-NEXT: R_AVR_16 .text+0x4
; INST-NEXT: 00 92 00 00   sts   0, r0
; INST-NEXT: R_AVR_16 .text+0x8
; INST-NEXT: 00 90 00 00   lds   r0, 0
; INST-NEXT: R_AVR_16 .text+0xe
; INST-NEXT: 00 90 00 00   lds   r0, 0
; INST-NEXT: R_AVR_16 .text+0x10
; INST-NEXT: 00 90 00 00   lds   r0, 0
; INST-NEXT: R_AVR_16 .text+0x15
; INST-NEXT: 00 e0         ldi   r16, 0
; INST-NEXT: R_AVR_LO8_LDI .text+0x16
; INST-NEXT: 00 e0         ldi   r16, 0
; INST-NEXT: R_AVR_LO8_LDI .text+0x19
; INST-NEXT: ff cf         rjmp  .-2
; INST-NEXT: R_AVR_13_PCREL .text+0x1a
; INST-NEXT: ff cf         rjmp  .-2
; INST-NEXT: R_AVR_13_PCREL .text+0x1e
; INST-NEXT: ff df         rcall .-2
; INST-NEXT: R_AVR_13_PCREL .text+0x1e
; INST-NEXT: f9 f7         brne  .-2
; INST-NEXT: R_AVR_7_PCREL .text+0x20
; INST-NEXT: 0e 94 00 00   call  0
; INST-NEXT: R_AVR_CALL .text+0x24
; INST-NEXT: 0c 94 00 00   jmp   0
; INST-NEXT: R_AVR_CALL .text+0x28
