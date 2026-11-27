// REQUIRES: system-linux

// RUN: %clang %cflags %s -o %t.exe -Wl,-q -Wl,-z,separate-loadable-segments
// RUN: llvm-bolt %t.exe -o %t.bolt

// RUN: llvm-objdump --no-show-raw-insn -d %t.exe | \
// RUN:     FileCheck %s --check-prefix=OBJDUMP-EXE
// RUN: llvm-objdump --no-show-raw-insn -d %t.bolt | \
// RUN:     FileCheck %s --check-prefix=OBJDUMP-BOLT
// RUN: llvm-dwarfdump --eh-frame %t.exe | FileCheck %s --check-prefix=EHFRAME-EXE
// RUN: llvm-dwarfdump --eh-frame %t.bolt | FileCheck %s --check-prefix=EHFRAME-BOLT

// OBJDUMP-EXE-LABEL: 0000000000010000 <direct_branch>:
// OBJDUMP-EXE-NEXT: 10000: cbz     x0, 0x1000c
// OBJDUMP-EXE-NEXT: 10004: mov     xzr, #0x1234
// OBJDUMP-EXE-NEXT: 10008: b       0x10010
// OBJDUMP-EXE-NEXT: 1000c: mov     xzr, #0x1234
// OBJDUMP-EXE-NEXT: 10010: ret

// EHFRAME-EXE:      0x10000: CFA=WSP
// EHFRAME-EXT-NEXT: 0x1000c: CFA=WSP: W19=same

// OBJDUMP-BOLT-LABEL: 0000000000400000 <direct_branch>:
// OBJDUMP-BOLT-NEXT: 400000: cbz     x0, 0x40000c
// OBJDUMP-BOLT-NEXT: 400004: mov     xzr, #0x1234
// OBJDUMP-BOLT-NEXT: 400008: b       0x400010
// OBJDUMP-BOLT-NEXT: 40000c: mov     xzr, #0x1234
// OBJDUMP-BOLT-NEXT: 400010: ret

// EHFRAME-BOLT:      0x400000: CFA=WSP
// EHFRAME-BOLT-NEXT: 0x400008: CFA=WSP: W19=same

  .globl direct_branch
  .type direct_branch,@function
direct_branch:
  .cfi_startproc
  cbz x0, 1f
0:
  mov xzr, #0x1234
  b 2f
1:
  .cfi_same_value x19
  mov xzr, #0x1234
2:
  ret
  .cfi_endproc
  .size direct_branch,.-direct_branch

// OBJDUMP-EXE-LABEL: 0000000000010014 <conditional_branch>:
// OBJDUMP-EXE-NEXT: 10014: cbz     x0, 0x10020
// OBJDUMP-EXE-NEXT: 10018: cbz     x1, 0x10024
// OBJDUMP-EXE-NEXT: 1001c: b       0x10028
// OBJDUMP-EXE-NEXT: 10020: mov     xzr, #0x1234
// OBJDUMP-EXE-NEXT: 10024: mov     xzr, #0x1234
// OBJDUMP-EXE-NEXT: 10028: ret

// EHFRAME-EXE:      0x10014: CFA=WSP
// EHFRAME-EXT-NEXT: 0x10020: CFA=WSP: W19=same

// OBJDUMP-BOLT-LABEL: 0000000000400014 <conditional_branch>:
// OBJDUMP-BOLT-NEXT: 400014: cbz     x0, 0x400020
// OBJDUMP-BOLT-NEXT: 400018: cbz     x1, 0x400024
// OBJDUMP-BOLT-NEXT: 40001c: b       0x400028
// OBJDUMP-BOLT-NEXT: 400020: mov     xzr, #0x1234
// OBJDUMP-BOLT-NEXT: 400024: mov     xzr, #0x1234
// OBJDUMP-BOLT-NEXT: 400028: ret

// EHFRAME-BOLT:      0x400014: CFA=WSP
// EHFRAME-BOLT-NEXT: 0x40001c: CFA=WSP: W19=same

  .globl conditional_branch
  .type conditional_branch,@function
conditional_branch:
  .cfi_startproc
  cbz x0, 0f
  cbz x1, 1f
  b 2f
0:
  .cfi_same_value x19
  mov xzr, #0x1234
1:
  mov xzr, #0x1234
2:
  ret
  .cfi_endproc
  .size conditional_branch,.-conditional_branch

// OBJDUMP-EXE-LABEL: 000000000001002c <conditional_branch_same_target>:
// OBJDUMP-EXE-NEXT: 1002c: cbz     x0, 0x10038
// OBJDUMP-EXE-NEXT: 10030: cbz     x1, 0x1003c
// OBJDUMP-EXE-NEXT: 10034: b       0x1003c
// OBJDUMP-EXE-NEXT: 10038: mov     xzr, #0x1234
// OBJDUMP-EXE-NEXT: 1003c: ret

// EHFRAME-EXE:      0x1002c: CFA=WSP
// EHFRAME-EXT-NEXT: 0x1003c: CFA=WSP: W19=same

// OBJDUMP-BOLT-LABEL: 000000000040002c <conditional_branch_same_target>:
// OBJDUMP-BOLT-NEXT: 40002c: cbz     x0, 0x400034
// OBJDUMP-BOLT-NEXT: 400030: b       0x400038
// OBJDUMP-BOLT-NEXT: 400034: mov     xzr, #0x1234
// OBJDUMP-BOLT-NEXT: 400038: ret

// EHFRAME-BOLT:      0x40002c: CFA=WSP
// EHFRAME-BOLT-NEXT: 0x400030: CFA=WSP: W19=same

  .globl conditional_branch_same_target
  .type conditional_branch_same_target,@function
conditional_branch_same_target:
  .cfi_startproc
  cbz x0, 0f
  cbz x1, 1f
  b 1f
0:
  .cfi_same_value x19
  mov xzr, #0x1234
1:
  ret
  .cfi_endproc
  .size conditional_branch_same_target,.-conditional_branch_same_target

// OBJDUMP-EXE-LABEL: 0000000000010040 <conditional_branch_at_function_end>:
// OBJDUMP-EXE-NEXT: 10040: cbz     x0, 0x10048
// OBJDUMP-EXE-NEXT: 10044: ret
// OBJDUMP-EXE-NEXT: 10048: mov     xzr, #0x1234
// OBJDUMP-EXE-NEXT: 1004c: cbz     x1, 0x10044

// EHFRAME-EXE:      0x10040: CFA=WSP
// EHFRAME-EXT-NEXT: 0x1004c: CFA=WSP: W19=same

// OBJDUMP-BOLT-LABEL: 000000000040003c <conditional_branch_at_function_end>:
// OBJDUMP-BOLT-NEXT: 40003c: cbz     x0, 0x400044
// OBJDUMP-BOLT-NEXT: 400040: ret
// OBJDUMP-BOLT-NEXT: 400044: mov     xzr, #0x1234
// OBJDUMP-BOLT-NEXT: 400048: b       0x400040

// EHFRAME-BOLT:      0x40003c: CFA=WSP
// EHFRAME-BOLT-NEXT: 0x400048: CFA=WSP: W19=same

  .globl conditional_branch_at_function_end
  .type conditional_branch_at_function_end,@function
conditional_branch_at_function_end:
  .cfi_startproc
  cbz x0, 1f
0:
  ret
1:
  mov xzr, #0x1234
  cbz x1, 0b
  .cfi_same_value x19
  .cfi_endproc
  .size conditional_branch_at_function_end,.-conditional_branch_at_function_end

/// Force relocation mode.
.reloc 0, R_AARCH64_NONE
