/// Test that a CFI directive at the end of the function isn't moved by BOLT.

// RUN: llvm-mc -filetype=obj -triple aarch64 %s -o %t.o
// RUN: %clang %cflags %t.o -o %t.exe -Wl,-q
// RUN: llvm-bolt %t.exe -o %t.bolt
// RUN: llvm-objdump --no-show-raw-insn --disassemble=main %t.bolt | \
// RUN:     FileCheck %s --check-prefix=OBJDUMP
// RUN: llvm-dwarfdump --eh-frame %t.bolt | FileCheck %s --check-prefix=EHFRAME

// OBJDUMP-LABEL: 0000000000400000 <main>:
// OBJDUMP-NEXT: 400000: ret

// EHFRAME:      0x400000: CFA=WSP
// EHFRAME-NEXT: 0x400004: CFA=WSP: W19=same

  .globl main
  .type main,@function
main:
  .cfi_startproc
  ret
  .cfi_same_value x19
  .cfi_endproc
  .size main,.-main

/// Force relocation mode.
.reloc 0, R_AARCH64_NONE
