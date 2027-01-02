# RUN: llvm-mc %s -triple=mipsel -mcpu=allegrex | FileCheck %s --check-prefix=ALLEGREX
# RUN: llvm-mc %s -triple=mipsel -mcpu=allegrex -mattr=+use-tcc-in-div \
# RUN:   | FileCheck %s --check-prefix=ALLEGREX
# RUN: llvm-mc %s -triple=mipsel -mcpu=mips2 -mattr=+use-tcc-in-div \
# RUN:   | FileCheck %s --check-prefix=MIPS2
# RUN: llvm-mc %s -triple=mipsel -mcpu=allegrex -filetype=obj -o - \
# RUN:   | llvm-readelf -h -A - | FileCheck %s --check-prefix=OBJ

## The Allegrex has no trap instructions, so the division macros use break
## even with use-tcc-in-div. It has HI/LO interlocks, so no nops are needed
## between mflo and a following mult.

  div $4, $5
  mflo $2
  mult $2, $6

# ALLEGREX:      div $zero, $4, $5
# ALLEGREX-NEXT: .set push
# ALLEGREX-NEXT: .set noreorder
# ALLEGREX-NEXT: bnez $5, $tmp0
# ALLEGREX-NEXT: nop
# ALLEGREX-NEXT: .set pop
# ALLEGREX-NEXT: break 7
# ALLEGREX-NEXT: $tmp0:
# ALLEGREX-NEXT: addiu $1, $zero, -1
# ALLEGREX-NEXT: .set push
# ALLEGREX-NEXT: .set noreorder
# ALLEGREX-NEXT: bne $5, $1, $tmp1
# ALLEGREX-NEXT: nop
# ALLEGREX-NEXT: .set pop
# ALLEGREX-NEXT: lui $1, 32768
# ALLEGREX-NEXT: .set push
# ALLEGREX-NEXT: .set noreorder
# ALLEGREX-NEXT: bne $4, $1, $tmp1
# ALLEGREX-NEXT: nop
# ALLEGREX-NEXT: .set pop
# ALLEGREX-NEXT: break 6
# ALLEGREX-NEXT: $tmp1:
# ALLEGREX-NEXT: mflo $4
# ALLEGREX-NEXT: mflo $2
# ALLEGREX-NEXT: mult $2, $6

# MIPS2:      div $zero, $4, $5
# MIPS2-NEXT: teq $5, $zero, 7
# MIPS2-NEXT: addiu $1, $zero, -1
# MIPS2-NEXT: .set push
# MIPS2-NEXT: .set noreorder
# MIPS2-NEXT: bne $5, $1, $tmp0
# MIPS2-NEXT: nop
# MIPS2-NEXT: .set pop
# MIPS2-NEXT: lui $1, 32768
# MIPS2-NEXT: teq $4, $1, 6
# MIPS2-NEXT: $tmp0:
# MIPS2-NEXT: mflo $4
# MIPS2-NEXT: mflo $2
# MIPS2-NEXT: nop
# MIPS2-NEXT: nop
# MIPS2-NEXT: mult $2, $6

# OBJ: Flags: {{.*}}, o32, allegrex, mips2
# OBJ: ISA: MIPS2
# OBJ: FP ABI: Hard float (single precision)
# OBJ: ISA Extension: Sony PSP Allegrex
