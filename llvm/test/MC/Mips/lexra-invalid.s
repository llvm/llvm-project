# RUN: not llvm-mc %s -triple=mipsel-unknown-none -mcpu=lexra 2>&1 | FileCheck %s
# RUN: not llvm-mc %s -triple=mipsel-unknown-none -mcpu=mips1 -mattr=+lexra 2>&1 | FileCheck %s
# RUN: llvm-mc %s -triple=mipsel-unknown-none -mcpu=mips1 | FileCheck %s --check-prefix=MIPS1

  lwl $2, 0($4)   # CHECK: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
                  # MIPS1: lwl $2, 0($4)
  lwr $2, 0($4)   # CHECK: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
                  # MIPS1: lwr $2, 0($4)
  swl $2, 0($4)   # CHECK: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
                  # MIPS1: swl $2, 0($4)
  swr $2, 0($4)   # CHECK: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
                  # MIPS1: swr $2, 0($4)
  ulw $2, 0($4)   # CHECK: :[[@LINE]]:3: error: instruction not supported on lexra
                  # MIPS1: lwl
  usw $2, 0($4)   # CHECK: :[[@LINE]]:3: error: instruction not supported on lexra
                  # MIPS1: swl
