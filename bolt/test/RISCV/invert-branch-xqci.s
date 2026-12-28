// Check that block reordering can invert every Xqci immediate branch.

// RUN: llvm-mc -triple=riscv32 -mattr=+xqcibi -filetype=obj -o %t.o %s
// RUN: ld.lld -e _start -q -o %t.exe %t.o
// RUN: llvm-bolt %t.exe -o %t.bolt --reorder-blocks=reverse
// RUN: llvm-objdump -d --no-show-raw-insn --mattr=+xqcibi %t.bolt | FileCheck %s

  .option exact
  .attribute arch, "rv32i2p1_zca1p0_xqcibi0p2"
  .text

  .macro define_branch name, branch, imm
  .globl \name
  .type \name, @function
\name:
  \branch t0, \imm, \name\()_hot
\name\()_cold:
  li a0, 1
  ret
\name\()_hot:
  li a0, 2
  ret
  .size \name, .-\name
  .endm

  define_branch invert_qc_beqi, qc.beqi, 1
  define_branch invert_qc_bnei, qc.bnei, 1
  define_branch invert_qc_blti, qc.blti, -1
  define_branch invert_qc_bgei, qc.bgei, -1
  define_branch invert_qc_bltui, qc.bltui, 1
  define_branch invert_qc_bgeui, qc.bgeui, 1
  define_branch invert_qc_e_beqi, qc.e.beqi, 1
  define_branch invert_qc_e_bnei, qc.e.bnei, 1
  define_branch invert_qc_e_blti, qc.e.blti, -1
  define_branch invert_qc_e_bgei, qc.e.bgei, -1
  define_branch invert_qc_e_bltui, qc.e.bltui, 1
  define_branch invert_qc_e_bgeui, qc.e.bgeui, 1

// CHECK-LABEL: <invert_qc_beqi>:
// CHECK-NEXT: {{.*}} qc.bnei t0, 0x1,
// CHECK-LABEL: <invert_qc_bnei>:
// CHECK-NEXT: {{.*}} qc.beqi t0, 0x1,
// CHECK-LABEL: <invert_qc_blti>:
// CHECK-NEXT: {{.*}} qc.bgei t0, -0x1,
// CHECK-LABEL: <invert_qc_bgei>:
// CHECK-NEXT: {{.*}} qc.blti t0, -0x1,
// CHECK-LABEL: <invert_qc_bltui>:
// CHECK-NEXT: {{.*}} qc.bgeui t0, 0x1,
// CHECK-LABEL: <invert_qc_bgeui>:
// CHECK-NEXT: {{.*}} qc.bltui t0, 0x1,
// CHECK-LABEL: <invert_qc_e_beqi>:
// CHECK-NEXT: {{.*}} qc.e.bnei t0, 0x1,
// CHECK-LABEL: <invert_qc_e_bnei>:
// CHECK-NEXT: {{.*}} qc.e.beqi t0, 0x1,
// CHECK-LABEL: <invert_qc_e_blti>:
// CHECK-NEXT: {{.*}} qc.e.bgei t0, -0x1,
// CHECK-LABEL: <invert_qc_e_bgei>:
// CHECK-NEXT: {{.*}} qc.e.blti t0, -0x1,
// CHECK-LABEL: <invert_qc_e_bltui>:
// CHECK-NEXT: {{.*}} qc.e.bgeui t0, 0x1,
// CHECK-LABEL: <invert_qc_e_bgeui>:
// CHECK-NEXT: {{.*}} qc.e.bltui t0, 0x1,

  .globl _start
  .type _start, @function
_start:
  ret
  .size _start, .-_start

// Force relocation mode.
.reloc 0, R_RISCV_NONE
