# RUN: llvm-mc -triple=mips -mcpu=mips1 %s | FileCheck %s

# A directive that changes which hazards need nops, like .set mips32 or .set
# pop, first resolves the hazards that the instructions before it have under
# the old ISA. Otherwise the code after it would not get them.

  .text
  .set reorder

# CHECK-LABEL: to_mips32:
# CHECK:         lw $2, 0($4)
# CHECK-NEXT:    nop
# CHECK-NEXT:    .set mips32
# CHECK-EMPTY:
# CHECK-NEXT:    addu $3, $2, $2
to_mips32:
  lw $2, 0($4)
  .set mips32
  addu $3, $2, $2

# The load has no hazard on MIPS32, but the addu after .set mips0 is MIPS I
# code, so it gets the nop.
# CHECK-LABEL: from_mips32:
# CHECK:         lw $2, 0($4)
# CHECK-NEXT:    .set mips0
# CHECK-EMPTY:
# CHECK-NEXT:    nop
# CHECK-NEXT:    addu $3, $2, $2
from_mips32:
  lw $2, 0($4)
  .set mips0
  addu $3, $2, $2

# CHECK-LABEL: pop:
# CHECK:         .set mips1
# CHECK-EMPTY:
# CHECK-NEXT:    lw $2, 0($4)
# CHECK-NEXT:    nop
# CHECK-NEXT:    .set pop
# CHECK-EMPTY:
# CHECK-NEXT:    addu $3, $2, $2
pop:
  .set mips32
  .set push
  .set mips1
  lw $2, 0($4)
  .set pop
  addu $3, $2, $2
  .set mips0

# CHECK-LABEL: arch:
# CHECK:         lw $2, 0($4)
# CHECK-NEXT:    nop
# CHECK-NEXT:    .set arch=mips32
# CHECK-EMPTY:
# CHECK-NEXT:    addu $3, $2, $2
arch:
  lw $2, 0($4)
  .set arch=mips32
  addu $3, $2, $2
  .set mips0

# MIPS II and MIPS III have the same hazards, so nothing is resolved early.
# CHECK-LABEL: same_hazards:
# CHECK:         mfc1 $2, $f0
# CHECK-NEXT:    .set mips3
# CHECK-EMPTY:
# CHECK-NEXT:    nop
# CHECK-NEXT:    addu $3, $2, $2
same_hazards:
  .set mips2
  mfc1 $2, $f0
  .set mips3
  addu $3, $2, $2

# The 64-bit coprocessor 2 moves have the same hazards as the 32-bit ones.
# CHECK-LABEL: dcop2:
# CHECK:         dmfc2 $3, $1, 0
# CHECK-NEXT:    nop
# CHECK-NEXT:    daddu $4, $3, $3
# CHECK-NEXT:    dmtc2 $2, $1, 0
# CHECK-NEXT:    nop
# CHECK-NEXT:    mfc2 $3, $1, 0
# CHECK-NEXT:    nop
# CHECK-NEXT:    .set mips0
# CHECK-EMPTY:
dcop2:
  dmfc2 $3, $1, 0
  daddu $4, $3, $3
  dmtc2 $2, $1, 0
  mfc2 $3, $1
  .set mips0
