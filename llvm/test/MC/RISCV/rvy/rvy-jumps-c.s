## Use --show-inst to verify that compressed jumps select YGPR (X*_Y) in
## capability mode and GPR (X*) in Zyhybrid integer pointer mode.
# RUN: split-file %s %t
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+c --riscv-no-aliases --show-encoding --show-inst < %t/valid.s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM,CHECK-CAP,CHECK-RV32-ASM %t/valid.s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y,+c --riscv-no-aliases --show-encoding --show-inst --defsym=RV64=1 < %t/valid.s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM,CHECK-CAP %t/valid.s
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-zyhybrid,+c --riscv-no-aliases --show-encoding --show-inst < %t/valid.s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM,CHECK-INT,CHECK-RV32-ASM %t/valid.s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-zyhybrid,+c --riscv-no-aliases --show-encoding --show-inst --defsym=RV64=1 < %t/valid.s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM,CHECK-INT %t/valid.s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y,+c < %t/valid.s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+c -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ,CHECK-RV32-OBJ %t/valid.s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+c --defsym=RV64=1 < %t/valid.s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+c -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ %t/valid.s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-zyhybrid,+c < %t/valid.s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+c -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ,CHECK-RV32-OBJ %t/valid.s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid,+c --defsym=RV64=1 < %t/valid.s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+c -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ %t/valid.s
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+c --verify %t/invalid.s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y,+c --verify %t/invalid.s

//--- valid.s
c.jr a0
# CHECK: c.jr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x85]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_JR{{$}}
# CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>>
# CHECK-INT-NEXT: #  <MCOperand Reg:X10>>
# CHECK-ASM-EMPTY:

c.jalr a0
# CHECK-NEXT: c.jalr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x95]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_JALR{{$}}
# CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>>
# CHECK-INT-NEXT: #  <MCOperand Reg:X10>>
# CHECK-ASM-EMPTY:

## Implicit compression: jalr ra, 0(a0) -> c.jalr a0
jalr ra, 0(a0)
# CHECK-NEXT: c.jalr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x95]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_JALR{{$}}
# CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>>
# CHECK-INT-NEXT: #  <MCOperand Reg:X10>>
# CHECK-ASM-EMPTY:

## Implicit compression via aliases: ret / jr a0 / jalr a0
ret
# CHECK-NEXT: c.jr ra
# CHECK-ASM-SAME: # encoding: [0x82,0x80]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_JR{{$}}
# CHECK-CAP-NEXT: #  <MCOperand Reg:X1_Y>>
# CHECK-INT-NEXT: #  <MCOperand Reg:X1>>
# CHECK-ASM-EMPTY:

jr a0
# CHECK-NEXT: c.jr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x85]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_JR{{$}}
# CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>>
# CHECK-INT-NEXT: #  <MCOperand Reg:X10>>
# CHECK-ASM-EMPTY:

jalr a0
# CHECK-NEXT: c.jalr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x95]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_JALR{{$}}
# CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>>
# CHECK-INT-NEXT: #  <MCOperand Reg:X10>>
# CHECK-ASM-EMPTY:

## Implicit compression: jalr zero, 0(a0) -> c.jr a0
jalr zero, 0(a0)
# CHECK-NEXT: c.jr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x85]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_JR{{$}}
# CHECK-CAP-NEXT: #  <MCOperand Reg:X10_Y>>
# CHECK-INT-NEXT: #  <MCOperand Reg:X10>>
# CHECK-ASM-EMPTY:

c.j -2048
# CHECK-ASM-NEXT: c.j -2048
# CHECK-ASM-SAME: # encoding: [0x01,0xb0]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_J{{$}}
# CHECK-ASM-NEXT: #  <MCOperand Imm:-2048>>
# CHECK-ASM-EMPTY:
# CHECK-OBJ-NEXT: c.j {{0x[f]+80e}}

## Implicit compression: jal zero, -2048 -> c.j -2048
jal zero, -2048
# CHECK-ASM-NEXT: c.j -2048
# CHECK-ASM-SAME: # encoding: [0x01,0xb0]
# CHECK-ASM-NEXT: # <MCInst #[[#]] C_J{{$}}
# CHECK-ASM-NEXT: #  <MCOperand Imm:-2048>>
# CHECK-ASM-EMPTY:
# CHECK-OBJ-NEXT: c.j {{0x[f]+810}}

.ifndef RV64
c.jal 2046
# CHECK-RV32-ASM-NEXT: c.jal 2046
# CHECK-RV32-ASM-SAME: # encoding: [0xfd,0x2f]
# CHECK-RV32-ASM-NEXT: # <MCInst #[[#]] C_JAL{{$}}
# CHECK-RV32-ASM-NEXT: #  <MCOperand Imm:2046>>
# CHECK-RV32-ASM-EMPTY:
# CHECK-RV32-OBJ-NEXT: c.jal 0x810

## Implicit compression: jal ra, 2046 -> c.jal 2046
jal ra, 2046
# CHECK-RV32-ASM-NEXT: c.jal 2046
# CHECK-RV32-ASM-SAME: # encoding: [0xfd,0x2f]
# CHECK-RV32-ASM-NEXT: # <MCInst #[[#]] C_JAL{{$}}
# CHECK-RV32-ASM-NEXT: #  <MCOperand Imm:2046>>
# CHECK-RV32-OBJ-NEXT: c.jal 0x812
.endif

//--- invalid.s
c.jr zero # expected-error:6 {{register must be a GPR excluding zero (x0)}}
c.jalr zero # expected-error:8 {{register must be a GPR excluding zero (x0)}}
