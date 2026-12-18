/// Check that the ordering of .cfi_remember_state with other leading CFI
/// instruction isn't ignored.

// RUN: llvm-mc -filetype=obj -triple aarch64 %s -o %t.o
// RUN: %clang %cflags %t.o -o %t.exe -Wl,-q
// RUN: llvm-bolt %t.exe -o %t.bolt
// RUN: llvm-objdump --no-show-raw-insn -d %t.bolt | FileCheck %s --check-prefix=OBJDUMP
// RUN: llvm-dwarfdump --eh-frame %t.bolt | FileCheck %s --check-prefix=EHFRAME

// OBJDUMP-LABEL: 0000000000400000 <only_remember>:
// OBJDUMP-NEXT: 400000: mov     xzr, #0x0
// OBJDUMP-NEXT: 400004: ret

// EHFRAME:      0x400000: CFA=WSP: W19=W19, W20=W20
// EHFRAME-NEXT: 0x400004: CFA=WSP: W19=W19

  .globl only_remember
  .type only_remember,@function
only_remember:
  .cfi_startproc
  .cfi_register x19, x19
  .cfi_remember_state
  .cfi_register x20, x20
  mov xzr, #0
  .cfi_restore_state
  ret
  .cfi_endproc
  .size only_remember,.-only_remember

// OBJDUMP-LABEL: 0000000000400008 <only_remember_nops>:
// OBJDUMP-NEXT: 400008: mov     xzr, #0x0
// OBJDUMP-NEXT: 40000c: ret

// EHFRAME:      0x400008: CFA=WSP: W19=W19, W20=W20
// EHFRAME-NEXT: 0x40000c: CFA=WSP: W19=W19

  .globl only_remember_nops
  .type only_remember_nops,@function
only_remember_nops:
  .cfi_startproc
  .cfi_register x19, x19
  nop
  .cfi_remember_state
  nop
  .cfi_register x20, x20
  mov xzr, #0
  .cfi_restore_state
  ret
  .cfi_endproc
  .size only_remember_nops,.-only_remember_nops

// OBJDUMP-LABEL: 0000000000400010 <remember_restore>:
// OBJDUMP-NEXT: 400010: mov     xzr, #0x0
// OBJDUMP-NEXT: 400014: ret

// EHFRAME:      0x400010: CFA=WSP: W19=W19
// EHFRAME-NEXT: 0x400014: CFA=WSP

  .globl remember_restore
  .type remember_restore,@function
remember_restore:
  .cfi_startproc
  .cfi_remember_state
  .cfi_register x19, x19
  .cfi_remember_state
  .cfi_register x20, x20
  .cfi_restore_state
  mov xzr, #0
  .cfi_restore_state
  ret
  .cfi_endproc
  .size remember_restore,.-remember_restore

// OBJDUMP-LABEL: 0000000000400018 <remember_restore_nops>:
// OBJDUMP-NEXT: 400018: mov     xzr, #0x0
// OBJDUMP-NEXT: 40001c: ret

// EHFRAME:      0x400018: CFA=WSP: W19=W19
// EHFRAME-NEXT: 0x40001c: CFA=WSP

  .globl remember_restore_nops
  .type remember_restore_nops,@function
remember_restore_nops:
  .cfi_startproc
  .cfi_remember_state
  nop
  .cfi_register x19, x19
  nop
  .cfi_remember_state
  nop
  .cfi_register x20, x20
  nop
  .cfi_restore_state
  mov xzr, #0
  .cfi_restore_state
  ret
  .cfi_endproc
  .size remember_restore_nops,.-remember_restore_nops

/// Force relocation mode.
.reloc 0, R_AARCH64_NONE
