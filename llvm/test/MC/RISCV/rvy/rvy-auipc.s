// RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y --riscv-no-aliases --show-encoding --show-inst < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-ASM,CHECK-CAP %s
// RUN: llvm-mc --triple=riscv32 --mattr=+experimental-zyhybrid --riscv-no-aliases --show-encoding --show-inst < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-ASM,CHECK-INT %s
// RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y --riscv-no-aliases --show-encoding --show-inst < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-ASM,CHECK-CAP %s
// RUN: llvm-mc --triple=riscv64 --mattr=+experimental-zyhybrid --riscv-no-aliases --show-encoding --show-inst < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-ASM,CHECK-INT %s
/// Check that the capmode and hybrid output can be disassembled correctly
/// (this previously triggered an assertion in RISCVMCInstrAnalysis).
/// We use --show-inst because X* and X*_Y print identically in assembly and
/// we need to verify that RegClassByHwMode selected the right register enum.
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-y -M no-aliases -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-OBJ %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-y -M no-aliases -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-OBJ %s
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-zyhybrid < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-zyhybrid -M no-aliases -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-OBJ %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-zyhybrid -M no-aliases -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-NOALIAS,CHECK-OBJ %s
/// Verify alias printing (lpad via NullReg only when rd is zero) in capability
/// and hybrid modes.
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-y -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ALIAS,CHECK-OBJ %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-y -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ALIAS,CHECK-OBJ %s
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-zyhybrid < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-zyhybrid -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ALIAS,CHECK-OBJ %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid < %s -o - \
// RUN:   | llvm-objdump --mattr=+experimental-zyhybrid -d -r --no-print-imm-hex - \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ALIAS,CHECK-OBJ %s

auipc a0, 0
// CHECK: auipc a0, 0
// CHECK-ASM-SAME: # encoding: [0x17,0x05,0x00,0x00]
// CHECK-ASM-NEXT: # <MCInst #[[#]] AUIPC{{$}}
// CHECK-INT-NEXT: #  <MCOperand Reg:X10>
// CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>
// CHECK-ASM-NEXT: #  <MCOperand Imm:0>>
// CHECK-ASM-EMPTY:

auipc a0, 1
// CHECK-NEXT: auipc a0, 1
// CHECK-ASM-SAME: # encoding: [0x17,0x15,0x00,0x00]
// CHECK-ASM-NEXT: # <MCInst #[[#]] AUIPC{{$}}
// CHECK-INT-NEXT: #  <MCOperand Reg:X10>
// CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>
// CHECK-ASM-NEXT: #  <MCOperand Imm:1>>
// CHECK-ASM-EMPTY:

lpad 1
// CHECK-NOALIAS-NEXT: auipc zero, 1
// CHECK-ALIAS-NEXT: lpad 1
// CHECK-ASM-SAME: # encoding: [0x17,0x10,0x00,0x00]
// CHECK-ASM-NEXT: # <MCInst #[[#]] AUIPC{{$}}
// CHECK-INT-NEXT: #  <MCOperand Reg:X0>
// CHECK-CAP-NEXT: #  <MCOperand Reg:X0_Y>
// CHECK-ASM-NEXT: #  <MCOperand Imm:1>>
// CHECK-ASM-EMPTY:

auipc zero, 2
// CHECK-NOALIAS-NEXT: auipc zero, 2
// CHECK-ALIAS-NEXT: lpad 2
// CHECK-ASM-SAME: # encoding: [0x17,0x20,0x00,0x00]
// CHECK-ASM-NEXT: # <MCInst #[[#]] AUIPC{{$}}
// CHECK-INT-NEXT: #  <MCOperand Reg:X0>
// CHECK-CAP-NEXT: #  <MCOperand Reg:X0_Y>
// CHECK-ASM-NEXT: #  <MCOperand Imm:2>>
// CHECK-ASM-EMPTY:

auipc a0, %pcrel_hi(sym)
// CHECK-ASM-NEXT: auipc a0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x17,0bAAAA0101,A,A]
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: # <MCInst #[[#]] AUIPC{{$}}
// CHECK-INT-NEXT: #  <MCOperand Reg:X10>
// CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>
// CHECK-ASM-NEXT: #  <MCOperand Expr:%pcrel_hi(sym)>>
// CHECK-OBJ-NEXT: auipc a0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym

.data
sym:
.4byte 0
