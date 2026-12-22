/// Check that .cfi_def_cfa_offset and .cfi_def_cfa_register aren't discarded
/// errnoeously during CFI replay.
// REQUIRES: system-linux

// RUN: %clang %cflags %s -o %t.exe -Wl,-q -Wl,-z,separate-loadable-segments
// RUN: llvm-bolt %t.exe -o %t.bolt
// RUN: llvm-objdump -d --no-show-raw-insn %t.bolt | FileCheck %s --check-prefix=OBJDUMP
// RUN: llvm-dwarfdump --eh-frame %t.bolt | FileCheck %s --check-prefix=EHFRAME

// OBJDUMP-LABEL: 0000000000400000 <def_cfa_offset>:
// OBJDUMP-NEXT:    400000: ret

// EHFRAME-LABEL: FDE cie=00000000 pc=00400000...00400004
// EHFRAME-NEXT: Format:
// EHFRAME-NEXT: DW_CFA_def_cfa_offset: +0
// EHFRAME-NEXT: DW_CFA_nop:
// EHFRAME-EMPTY:

  .globl def_cfa_offset
  .type def_cfa_offset,@function
def_cfa_offset:
  .cfi_startproc
  b 0f

  /// Unreachable block.
  sub sp, sp, #16
  .cfi_def_cfa sp, 16
  add sp, sp, #16
  .cfi_def_cfa_offset 0

0:
  ret
  .cfi_endproc
  .size def_cfa_offset,.-def_cfa_offset

// OBJDUMP-LABEL: 0000000000400004 <def_cfa_register>:
// OBJDUMP-NEXT:    400004: ret

// EHFRAME-LABEL: FDE cie=00000000 pc=00400004...00400008
// EHFRAME-NEXT: Format:
// EHFRAME-NEXT: DW_CFA_def_cfa_register: WSP
// EHFRAME-NEXT: DW_CFA_nop:
// EHFRAME-NEXT: DW_CFA_nop:
// EHFRAME-NEXT: DW_CFA_nop:
// EHFRAME-NEXT: DW_CFA_nop:
// EHFRAME-NEXT: DW_CFA_nop:
// EHFRAME-EMPTY:

  .globl def_cfa_register
  .type def_cfa_register,@function
def_cfa_register:
  .cfi_startproc
  b 0f

  /// Unreachable block.
  mov x8, x29
  mov x29, sp
  .cfi_def_cfa x29, 0
  .cfi_register x29, x8
  mov sp, x29
  .cfi_def_cfa_register sp
  mov x29, x8
  .cfi_restore x29

0:
  ret
  .cfi_endproc
  .size def_cfa_register,.-def_cfa_register

/// Force relocation mode.
.reloc 0, R_AARCH64_NONE
