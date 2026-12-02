/// Check that an .cfi_negate_ra_state directive after leading NOPs gets
/// relocated correctly to the beginning of the function.

// RUN: llvm-mc -filetype=obj -triple aarch64 %s -o %t.o
// RUN: %clang %cflags %t.o -o %t.exe -Wl,-q
// RUN: llvm-bolt %t.exe -o %t.bolt
// RUN: llvm-objdump --no-show-raw-insn -d %t.bolt | FileCheck %s --check-prefix=OBJDUMP
// RUN: llvm-dwarfdump --eh-frame %t.bolt | FileCheck %s --check-prefix=EHFRAME

// OBJDUMP-LABEL: 0000000000400000 <single>:
// OBJDUMP-NEXT: 400000: autiasp
// OBJDUMP-NEXT: 400004: ret

// EHFRAME:      0x400000: CFA=WSP: reg34=1
// EHFRAME-NEXT: 0x400004: CFA=WSP: reg34=0

  .globl single
  .type single,@function
single:
  .cfi_startproc
  nop
  .cfi_negate_ra_state
  autiasp
  .cfi_negate_ra_state
  ret
  .cfi_endproc
  .size single,.-single

// OBJDUMP-LABEL: 0000000000400008 <double>:
// OBJDUMP-NEXT: 400008: ret

// EHFRAME:      0x400008: CFA=WSP{{$}}
// EHFRAME-EMPTY:

  .globl double
  .type double,@function
double:
  .cfi_startproc
  .cfi_negate_ra_state
  nop
  .cfi_negate_ra_state
  ret
  .cfi_endproc
  .size double,.-double

/// Force relocation mode.
.reloc 0, R_AARCH64_NONE
