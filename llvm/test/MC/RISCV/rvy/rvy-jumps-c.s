## Use --show-inst=compact to verify that compressed jumps select YGPR (X*_Y) in
## capability mode and GPR (X*) in Zyhybrid integer pointer mode.
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+c --riscv-no-aliases --show-encoding --show-inst=compact < %s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM,CHECK-RV32-ASM -DY=_Y %s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y,+c --riscv-no-aliases --show-encoding --show-inst=compact --defsym=RV64=1 < %s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY=_Y %s
# RUN: llvm-mc --triple=riscv32 --mattr=+c,+experimental-zyhybrid --riscv-no-aliases --show-encoding --show-inst=compact < %s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM,CHECK-RV32-ASM -DY= %s
# RUN: llvm-mc --triple=riscv64 --mattr=+c,+experimental-zyhybrid --riscv-no-aliases --show-encoding --show-inst=compact --defsym=RV64=1 < %s \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y,+c < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+c -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ,CHECK-RV32-OBJ %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+c --defsym=RV64=1 < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+c -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+c,+experimental-zyhybrid < %s \
# RUN:   | llvm-objdump --mattr=+c,+experimental-zyhybrid -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ,CHECK-RV32-OBJ %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+c,+experimental-zyhybrid --defsym=RV64=1 < %s \
# RUN:   | llvm-objdump --mattr=+c,+experimental-zyhybrid -M no-aliases -d -r --no-print-imm-hex - \
# RUN:   | FileCheck --check-prefixes=CHECK,CHECK-OBJ %s

c.jr a0
# CHECK: c.jr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x85], inst: C_JR(reg:X10[[Y]])
# CHECK-ASM-EMPTY:

c.jalr a0
# CHECK-NEXT: c.jalr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x95], inst: C_JALR(reg:X10[[Y]])
# CHECK-ASM-EMPTY:

## Implicit compression: jalr ra, 0(a0) -> c.jalr a0
jalr ra, 0(a0)
# CHECK-NEXT: c.jalr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x95], inst: C_JALR(reg:X10[[Y]])
# CHECK-ASM-EMPTY:

## Implicit compression via aliases: ret / jr a0 / jalr a0
ret
# CHECK-NEXT: c.jr ra
# CHECK-ASM-SAME: # encoding: [0x82,0x80], inst: C_JR(reg:X1[[Y]])
# CHECK-ASM-EMPTY:

jr a0
# CHECK-NEXT: c.jr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x85], inst: C_JR(reg:X10[[Y]])
# CHECK-ASM-EMPTY:

jalr a0
# CHECK-NEXT: c.jalr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x95], inst: C_JALR(reg:X10[[Y]])
# CHECK-ASM-EMPTY:

## Implicit compression: jalr zero, 0(a0) -> c.jr a0
jalr zero, 0(a0)
# CHECK-NEXT: c.jr a0
# CHECK-ASM-SAME: # encoding: [0x02,0x85], inst: C_JR(reg:X10[[Y]])
# CHECK-ASM-EMPTY:

c.j -2048
# CHECK-ASM-NEXT: c.j -2048
# CHECK-ASM-SAME: # encoding: [0x01,0xb0], inst: C_J(imm:-2048)
# CHECK-ASM-EMPTY:
# CHECK-OBJ-NEXT: c.j {{0x[f]+80e}}

## Implicit compression: jal zero, -2048 -> c.j -2048
jal zero, -2048
# CHECK-ASM-NEXT: c.j -2048
# CHECK-ASM-SAME: # encoding: [0x01,0xb0], inst: C_J(imm:-2048)
# CHECK-ASM-EMPTY:
# CHECK-OBJ-NEXT: c.j {{0x[f]+810}}

.ifndef RV64
c.jal 2046
# CHECK-RV32-ASM-NEXT: c.jal 2046
# CHECK-RV32-ASM-SAME: # encoding: [0xfd,0x2f], inst: C_JAL(imm:2046)
# CHECK-RV32-ASM-EMPTY:
# CHECK-RV32-OBJ-NEXT: c.jal 0x810

## Implicit compression: jal ra, 2046 -> c.jal 2046
jal ra, 2046
# CHECK-RV32-ASM-NEXT: c.jal 2046
# CHECK-RV32-ASM-SAME: # encoding: [0xfd,0x2f], inst: C_JAL(imm:2046)
# CHECK-RV32-OBJ-NEXT: c.jal 0x812
.endif
