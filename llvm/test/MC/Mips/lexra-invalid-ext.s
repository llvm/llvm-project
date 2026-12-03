# RUN: not llvm-mc %s -triple=mips64el-unknown-none -mcpu=mips64r2 -mattr=+lexra 2>&1 | FileCheck %s --check-prefix=MIPS64
# RUN: not llvm-mc %s -triple=mipsel-unknown-none -mcpu=mips32r2 -mattr=+eva,+lexra 2>&1 | FileCheck %s --check-prefix=EVA
# RUN: not llvm-mc %s -triple=mipsel-unknown-none -mcpu=mips32r2 -mattr=+micromips,+lexra 2>&1 | FileCheck %s --check-prefix=MM

  ldl $2, 0($4)   # MIPS64: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  ldr $2, 0($4)   # MIPS64: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  sdl $2, 0($4)   # MIPS64: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  sdr $2, 0($4)   # MIPS64: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  lwle $2, 0($4)  # EVA: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  lwre $2, 0($4)  # EVA: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  swle $2, 0($4)  # EVA: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  swre $2, 0($4)  # EVA: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  lwl $2, 0($4)   # MM: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  lwr $2, 0($4)   # MM: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  swl $2, 0($4)   # MM: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
  swr $2, 0($4)   # MM: :[[@LINE]]:3: error: instruction requires a CPU feature not currently enabled
