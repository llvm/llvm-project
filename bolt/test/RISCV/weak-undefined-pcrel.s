// RUN: llvm-mc -triple=riscv64 -filetype=obj %s -o %t.o
// RUN: ld.lld --emit-relocs --no-relax -static %t.o -o %t
// RUN: llvm-bolt %t -o %t.bolt --print-disasm | FileCheck %s
// RUN: llvm-objdump -d --no-show-raw-insn --no-print-imm-hex -M no-aliases \
// RUN:   %t.bolt | FileCheck %s --check-prefix=DISASM

/// Keep the high relocation for an undefined weak symbol so the pair still
/// computes zero after _start moves.

// CHECK-LABEL: Binary Function "_start" after disassembly {
// CHECK:      auipc a0, %pcrel_hi(weak_sym) # Label: [[HI:\.Ltmp[0-9]+]]
// CHECK-NEXT: addi a0, a0, %pcrel_lo([[HI]])

// AUIPC sign-extends its 32-bit offset. Check PC + (HI << 12) - 2^32 + LO = 0.
// DISASM-LABEL: <_start>:
// DISASM:      [[#%x,PC:]]: auipc a0, [[#%u,HI:]]
// DISASM-NEXT: addi a0, a0, [[#%d,0x100000000 - mul(HI, 4096) - PC]]{{$}}

  .text
  .weak weak_sym
  .globl _start
  .type _start, @function
_start:
  li a7, 93
.Lhi:
  auipc a0, %pcrel_hi(weak_sym)
  addi a0, a0, %pcrel_lo(.Lhi)
  snez a0, a0
  ecall
  .size _start, .-_start
