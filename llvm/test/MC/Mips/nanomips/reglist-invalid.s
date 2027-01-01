# RUN: not llvm-mc %s -triple=nanomips-elf 2>&1 | FileCheck %s

# The SAVE/RESTORE count field is 4 bits wide, so at most 15 registers fit.

  save 64, $s0-$ra
# CHECK: :[[@LINE-1]]:12: error: too many registers in list
  restore 64, $s0-$ra
# CHECK: :[[@LINE-1]]:15: error: too many registers in list
  save 64, $s0, $s1-$ra
# CHECK: :[[@LINE-1]]:12: error: too many registers in list
  save 64, $s0, $s1, $s2, $s3, $s4, $s5, $s6, $s7, $t8, $t9, $k0, $k1, $gp, $sp, $fp, $ra
# CHECK: :[[@LINE-1]]:12: error: too many registers in list
  save 64, 16, $s0
# CHECK: :[[@LINE-1]]:14: error: too many registers in list
