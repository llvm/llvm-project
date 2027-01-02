## The Allegrex has no trap instructions, ldc2, sdc2 or COP3 instructions.
# RUN: not llvm-mc %s -triple=mipsel -mcpu=allegrex 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:

# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  teq $4, $5
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  teq $4, $5, 7
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tge $4, $5
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tgeu $4, $5
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tlt $4, $5
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tltu $4, $5
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tne $4, $5
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  teqi $4, 1
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tgei $4, 1
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tgeiu $4, 1
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tlti $4, 1
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tltiu $4, 1
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  tnei $4, 1
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  ldc2 $1, 0($4)
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  sdc2 $1, 0($4)
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  lwc3 $1, 0($4)
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  swc3 $1, 0($4)
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  ldc3 $1, 0($4)
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  sdc3 $1, 0($4)

## .set arch=mips2 enables them, and .set arch=allegrex disables them again.
  .set arch=mips2
  teq $4, $5
  ldc2 $1, 0($4)
  .set arch=allegrex
# CHECK: :[[@LINE+1]]:3: error: instruction requires a CPU feature not currently enabled
  teq $4, $5
