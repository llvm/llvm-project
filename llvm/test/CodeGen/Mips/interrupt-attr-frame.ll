; RUN: llc -mcpu=mips32r2 -mtriple=mipsel -relocation-model=static \
; RUN:     -verify-machineinstrs -o - %s | FileCheck %s

; An interrupt handler saves and restores HI and LO through $k0, which takes
; two instructions for each of them. The CFI, the frame pointer setup and the
; stack realignment go after all of the saves, and the stack pointer is
; restored from the frame pointer before all of the restores.

@n = global i32 0

define void @isr_cfi() #0 {
; CHECK-LABEL: isr_cfi:
; CHECK-NOT:   .cfi_offset
; CHECK:       mflo $26
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mfhi $26
; CHECK-NEXT:  sw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  .cfi_offset
; CHECK:       .cfi_offset 65, -{{[0-9]+}}
; CHECK-NEXT:  .cfi_offset 64, -{{[0-9]+}}
; CHECK-NEXT:  jal write
  call void @write()
  ret void
}

define void @isr_fp() #0 {
; CHECK-LABEL: isr_fp:
; CHECK:       mfhi $26
; CHECK-NEXT:  sw $26, [[HI:[0-9]+]]($sp)
; CHECK:       move $fp, $sp
; CHECK:       jal use
; CHECK:       move $sp, $fp
; CHECK-NEXT:  lw $26, [[HI]]($sp)
; CHECK-NEXT:  mthi $26
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mtlo $26
  %n = load volatile i32, ptr @n
  %p = alloca i8, i32 %n
  call void @use(ptr %p)
  ret void
}

define void @isr_realign() #0 {
; CHECK-LABEL: isr_realign:
; CHECK:       mfhi $26
; CHECK-NEXT:  sw $26, [[HI:[0-9]+]]($sp)
; CHECK:       move $fp, $sp
; CHECK:       and $sp, $sp, ${{[0-9]+}}
; CHECK:       jal use
; CHECK:       move $sp, $fp
; CHECK-NEXT:  lw $26, [[HI]]($sp)
; CHECK-NEXT:  mthi $26
; CHECK-NEXT:  lw $26, {{[0-9]+}}($sp)
; CHECK-NEXT:  mtlo $26
  %p = alloca i8, align 64
  call void @use(ptr %p)
  ret void
}

declare void @write()
declare void @use(ptr)

attributes #0 = { "interrupt"="sw0" }
