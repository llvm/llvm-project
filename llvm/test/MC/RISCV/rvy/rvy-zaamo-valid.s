## Use --show-inst=compact to verify X*_Y vs X* operands since they print identically.
# RUN: llvm-mc %s --triple=riscv32 --mattr=+experimental-y,+a -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+a -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y,+a < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+a -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+a < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+a -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv32 --mattr=+experimental-y,+zaamo -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+zaamo -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y,+zaamo < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+zaamo -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+zaamo < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+zaamo -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv32 --mattr=+experimental-zyhybrid,+zaamo -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-zyhybrid,+zaamo -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-zyhybrid,+zaamo < %s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+zaamo -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid,+zaamo < %s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+zaamo -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv32 --mattr=+a,+experimental-zyhybrid -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+a,+experimental-zyhybrid -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+a,+experimental-zyhybrid < %s \
# RUN:   | llvm-objdump --mattr=+a,+experimental-zyhybrid -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+a,+experimental-zyhybrid < %s \
# RUN:   | llvm-objdump --mattr=+a,+experimental-zyhybrid -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s

amoswap.w a4, ra, (s0)
# CHECK: amoswap.w a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0x14,0x08], inst: AMOSWAP_W(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.w a1, a2, (a3)
# CHECK-NEXT: amoadd.w a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa5,0xc6,0x00], inst: AMOADD_W(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.w a2, a3, (a4)
# CHECK-NEXT: amoxor.w a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x26,0xd7,0x20], inst: AMOXOR_W(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.w a3, a4, (a5)
# CHECK-NEXT: amoand.w a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa6,0xe7,0x60], inst: AMOAND_W(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.w a4, a5, (a6)
# CHECK-NEXT: amoor.w a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0xf8,0x40], inst: AMOOR_W(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.w a5, a6, (a7)
# CHECK-NEXT: amomin.w a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa7,0x08,0x81], inst: AMOMIN_W(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.w s7, s6, (s5)
# CHECK-NEXT: amomax.w s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xab,0x6a,0xa1], inst: AMOMAX_W(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.w s6, s5, (s4)
# CHECK-NEXT: amominu.w s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x2b,0x5a,0xc1], inst: AMOMINU_W(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.w s5, s4, (s3)
# CHECK-NEXT: amomaxu.w s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xaa,0x49,0xe1], inst: AMOMAXU_W(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.w.aq a4, ra, (s0)
# CHECK-NEXT: amoswap.w.aq a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0x14,0x0c], inst: AMOSWAP_W_AQ(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.w.aq a1, a2, (a3)
# CHECK-NEXT: amoadd.w.aq a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa5,0xc6,0x04], inst: AMOADD_W_AQ(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.w.aq a2, a3, (a4)
# CHECK-NEXT: amoxor.w.aq a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x26,0xd7,0x24], inst: AMOXOR_W_AQ(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.w.aq a3, a4, (a5)
# CHECK-NEXT: amoand.w.aq a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa6,0xe7,0x64], inst: AMOAND_W_AQ(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.w.aq a4, a5, (a6)
# CHECK-NEXT: amoor.w.aq a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0xf8,0x44], inst: AMOOR_W_AQ(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.w.aq a5, a6, (a7)
# CHECK-NEXT: amomin.w.aq a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa7,0x08,0x85], inst: AMOMIN_W_AQ(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.w.aq s7, s6, (s5)
# CHECK-NEXT: amomax.w.aq s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xab,0x6a,0xa5], inst: AMOMAX_W_AQ(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.w.aq s6, s5, (s4)
# CHECK-NEXT: amominu.w.aq s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x2b,0x5a,0xc5], inst: AMOMINU_W_AQ(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.w.aq s5, s4, (s3)
# CHECK-NEXT: amomaxu.w.aq s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xaa,0x49,0xe5], inst: AMOMAXU_W_AQ(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.w.rl a4, ra, (s0)
# CHECK-NEXT: amoswap.w.rl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0x14,0x0a], inst: AMOSWAP_W_RL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.w.rl a1, a2, (a3)
# CHECK-NEXT: amoadd.w.rl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa5,0xc6,0x02], inst: AMOADD_W_RL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.w.rl a2, a3, (a4)
# CHECK-NEXT: amoxor.w.rl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x26,0xd7,0x22], inst: AMOXOR_W_RL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.w.rl a3, a4, (a5)
# CHECK-NEXT: amoand.w.rl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa6,0xe7,0x62], inst: AMOAND_W_RL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.w.rl a4, a5, (a6)
# CHECK-NEXT: amoor.w.rl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0xf8,0x42], inst: AMOOR_W_RL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.w.rl a5, a6, (a7)
# CHECK-NEXT: amomin.w.rl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa7,0x08,0x83], inst: AMOMIN_W_RL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.w.rl s7, s6, (s5)
# CHECK-NEXT: amomax.w.rl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xab,0x6a,0xa3], inst: AMOMAX_W_RL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.w.rl s6, s5, (s4)
# CHECK-NEXT: amominu.w.rl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x2b,0x5a,0xc3], inst: AMOMINU_W_RL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.w.rl s5, s4, (s3)
# CHECK-NEXT: amomaxu.w.rl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xaa,0x49,0xe3], inst: AMOMAXU_W_RL(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.w.aqrl a4, ra, (s0)
# CHECK-NEXT: amoswap.w.aqrl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0x14,0x0e], inst: AMOSWAP_W_AQRL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.w.aqrl a1, a2, (a3)
# CHECK-NEXT: amoadd.w.aqrl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa5,0xc6,0x06], inst: AMOADD_W_AQRL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.w.aqrl a2, a3, (a4)
# CHECK-NEXT: amoxor.w.aqrl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x26,0xd7,0x26], inst: AMOXOR_W_AQRL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.w.aqrl a3, a4, (a5)
# CHECK-NEXT: amoand.w.aqrl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa6,0xe7,0x66], inst: AMOAND_W_AQRL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.w.aqrl a4, a5, (a6)
# CHECK-NEXT: amoor.w.aqrl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x27,0xf8,0x46], inst: AMOOR_W_AQRL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.w.aqrl a5, a6, (a7)
# CHECK-NEXT: amomin.w.aqrl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xa7,0x08,0x87], inst: AMOMIN_W_AQRL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.w.aqrl s7, s6, (s5)
# CHECK-NEXT: amomax.w.aqrl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xab,0x6a,0xa7], inst: AMOMAX_W_AQRL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.w.aqrl s6, s5, (s4)
# CHECK-NEXT: amominu.w.aqrl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x2b,0x5a,0xc7], inst: AMOMINU_W_AQRL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.w.aqrl s5, s4, (s3)
# CHECK-NEXT: amomaxu.w.aqrl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xaa,0x49,0xe7], inst: AMOMAXU_W_AQRL(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.y a4, ra, (s0)
# CHECK-NEXT: amoswap.y a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x7b,0x37,0x14,0x08], inst: AMOSWAP_Y(reg:X14_Y, reg:X1_Y, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoswap.y.aq a4, ra, 0(s0)
# CHECK-NEXT: amoswap.y.aq a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x7b,0x37,0x14,0x0c], inst: AMOSWAP_Y_AQ(reg:X14_Y, reg:X1_Y, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoswap.y.rl a4, ra, (s0)
# CHECK-NEXT: amoswap.y.rl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x7b,0x37,0x14,0x0a], inst: AMOSWAP_Y_RL(reg:X14_Y, reg:X1_Y, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoswap.y.aqrl a4, ra, 0(s0)
# CHECK-NEXT: amoswap.y.aqrl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x7b,0x37,0x14,0x0e], inst: AMOSWAP_Y_AQRL(reg:X14_Y, reg:X1_Y, reg:X8[[Y]])
