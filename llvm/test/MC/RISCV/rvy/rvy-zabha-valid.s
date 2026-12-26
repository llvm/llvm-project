## Use --show-inst=compact to verify X*_Y vs X* operands since they print identically.
# RUN: llvm-mc %s --triple=riscv32 --mattr=+experimental-y,+a,+zabha -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+a,+zabha -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y,+a,+zabha < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+a,+zabha -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+a,+zabha < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+a,+zabha -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv32 --mattr=+a,+experimental-zyhybrid,+zabha -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+a,+experimental-zyhybrid,+zabha -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+a,+experimental-zyhybrid,+zabha < %s \
# RUN:   | llvm-objdump --mattr=+a,+experimental-zyhybrid,+zabha -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+a,+experimental-zyhybrid,+zabha < %s \
# RUN:   | llvm-objdump --mattr=+a,+experimental-zyhybrid,+zabha -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s

amoswap.b a4, ra, (s0)
# CHECK: amoswap.b a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0x14,0x08], inst: AMOSWAP_B(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.b a1, a2, (a3)
# CHECK-NEXT: amoadd.b a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x85,0xc6,0x00], inst: AMOADD_B(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.b a2, a3, (a4)
# CHECK-NEXT: amoxor.b a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x06,0xd7,0x20], inst: AMOXOR_B(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.b a3, a4, (a5)
# CHECK-NEXT: amoand.b a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x86,0xe7,0x60], inst: AMOAND_B(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.b a4, a5, (a6)
# CHECK-NEXT: amoor.b a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0xf8,0x40], inst: AMOOR_B(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.b a5, a6, (a7)
# CHECK-NEXT: amomin.b a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x87,0x08,0x81], inst: AMOMIN_B(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.b s7, s6, (s5)
# CHECK-NEXT: amomax.b s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8b,0x6a,0xa1], inst: AMOMAX_B(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.b s6, s5, (s4)
# CHECK-NEXT: amominu.b s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x0b,0x5a,0xc1], inst: AMOMINU_B(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.b s5, s4, (s3)
# CHECK-NEXT: amomaxu.b s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8a,0x49,0xe1], inst: AMOMAXU_B(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.b.aq a4, ra, (s0)
# CHECK-NEXT: amoswap.b.aq a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0x14,0x0c], inst: AMOSWAP_B_AQ(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.b.aq a1, a2, (a3)
# CHECK-NEXT: amoadd.b.aq a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x85,0xc6,0x04], inst: AMOADD_B_AQ(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.b.aq a2, a3, (a4)
# CHECK-NEXT: amoxor.b.aq a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x06,0xd7,0x24], inst: AMOXOR_B_AQ(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.b.aq a3, a4, (a5)
# CHECK-NEXT: amoand.b.aq a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x86,0xe7,0x64], inst: AMOAND_B_AQ(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.b.aq a4, a5, (a6)
# CHECK-NEXT: amoor.b.aq a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0xf8,0x44], inst: AMOOR_B_AQ(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.b.aq a5, a6, (a7)
# CHECK-NEXT: amomin.b.aq a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x87,0x08,0x85], inst: AMOMIN_B_AQ(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.b.aq s7, s6, (s5)
# CHECK-NEXT: amomax.b.aq s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8b,0x6a,0xa5], inst: AMOMAX_B_AQ(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.b.aq s6, s5, (s4)
# CHECK-NEXT: amominu.b.aq s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x0b,0x5a,0xc5], inst: AMOMINU_B_AQ(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.b.aq s5, s4, (s3)
# CHECK-NEXT: amomaxu.b.aq s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8a,0x49,0xe5], inst: AMOMAXU_B_AQ(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.b.rl a4, ra, (s0)
# CHECK-NEXT: amoswap.b.rl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0x14,0x0a], inst: AMOSWAP_B_RL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.b.rl a1, a2, (a3)
# CHECK-NEXT: amoadd.b.rl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x85,0xc6,0x02], inst: AMOADD_B_RL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.b.rl a2, a3, (a4)
# CHECK-NEXT: amoxor.b.rl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x06,0xd7,0x22], inst: AMOXOR_B_RL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.b.rl a3, a4, (a5)
# CHECK-NEXT: amoand.b.rl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x86,0xe7,0x62], inst: AMOAND_B_RL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.b.rl a4, a5, (a6)
# CHECK-NEXT: amoor.b.rl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0xf8,0x42], inst: AMOOR_B_RL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.b.rl a5, a6, (a7)
# CHECK-NEXT: amomin.b.rl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x87,0x08,0x83], inst: AMOMIN_B_RL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.b.rl s7, s6, (s5)
# CHECK-NEXT: amomax.b.rl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8b,0x6a,0xa3], inst: AMOMAX_B_RL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.b.rl s6, s5, (s4)
# CHECK-NEXT: amominu.b.rl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x0b,0x5a,0xc3], inst: AMOMINU_B_RL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.b.rl s5, s4, (s3)
# CHECK-NEXT: amomaxu.b.rl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8a,0x49,0xe3], inst: AMOMAXU_B_RL(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.b.aqrl a4, ra, (s0)
# CHECK-NEXT: amoswap.b.aqrl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0x14,0x0e], inst: AMOSWAP_B_AQRL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.b.aqrl a1, a2, (a3)
# CHECK-NEXT: amoadd.b.aqrl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x85,0xc6,0x06], inst: AMOADD_B_AQRL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.b.aqrl a2, a3, (a4)
# CHECK-NEXT: amoxor.b.aqrl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x06,0xd7,0x26], inst: AMOXOR_B_AQRL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.b.aqrl a3, a4, (a5)
# CHECK-NEXT: amoand.b.aqrl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x86,0xe7,0x66], inst: AMOAND_B_AQRL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.b.aqrl a4, a5, (a6)
# CHECK-NEXT: amoor.b.aqrl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x07,0xf8,0x46], inst: AMOOR_B_AQRL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.b.aqrl a5, a6, (a7)
# CHECK-NEXT: amomin.b.aqrl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x87,0x08,0x87], inst: AMOMIN_B_AQRL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.b.aqrl s7, s6, (s5)
# CHECK-NEXT: amomax.b.aqrl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8b,0x6a,0xa7], inst: AMOMAX_B_AQRL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.b.aqrl s6, s5, (s4)
# CHECK-NEXT: amominu.b.aqrl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x0b,0x5a,0xc7], inst: AMOMINU_B_AQRL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.b.aqrl s5, s4, (s3)
# CHECK-NEXT: amomaxu.b.aqrl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x8a,0x49,0xe7], inst: AMOMAXU_B_AQRL(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.h a4, ra, (s0)
# CHECK-NEXT: amoswap.h a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0x14,0x08], inst: AMOSWAP_H(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.h a1, a2, (a3)
# CHECK-NEXT: amoadd.h a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x95,0xc6,0x00], inst: AMOADD_H(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.h a2, a3, (a4)
# CHECK-NEXT: amoxor.h a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x16,0xd7,0x20], inst: AMOXOR_H(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.h a3, a4, (a5)
# CHECK-NEXT: amoand.h a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x96,0xe7,0x60], inst: AMOAND_H(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.h a4, a5, (a6)
# CHECK-NEXT: amoor.h a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0xf8,0x40], inst: AMOOR_H(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.h a5, a6, (a7)
# CHECK-NEXT: amomin.h a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x97,0x08,0x81], inst: AMOMIN_H(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.h s7, s6, (s5)
# CHECK-NEXT: amomax.h s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9b,0x6a,0xa1], inst: AMOMAX_H(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.h s6, s5, (s4)
# CHECK-NEXT: amominu.h s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x1b,0x5a,0xc1], inst: AMOMINU_H(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.h s5, s4, (s3)
# CHECK-NEXT: amomaxu.h s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9a,0x49,0xe1], inst: AMOMAXU_H(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.h.aq a4, ra, (s0)
# CHECK-NEXT: amoswap.h.aq a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0x14,0x0c], inst: AMOSWAP_H_AQ(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.h.aq a1, a2, (a3)
# CHECK-NEXT: amoadd.h.aq a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x95,0xc6,0x04], inst: AMOADD_H_AQ(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.h.aq a2, a3, (a4)
# CHECK-NEXT: amoxor.h.aq a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x16,0xd7,0x24], inst: AMOXOR_H_AQ(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.h.aq a3, a4, (a5)
# CHECK-NEXT: amoand.h.aq a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x96,0xe7,0x64], inst: AMOAND_H_AQ(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.h.aq a4, a5, (a6)
# CHECK-NEXT: amoor.h.aq a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0xf8,0x44], inst: AMOOR_H_AQ(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.h.aq a5, a6, (a7)
# CHECK-NEXT: amomin.h.aq a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x97,0x08,0x85], inst: AMOMIN_H_AQ(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.h.aq s7, s6, (s5)
# CHECK-NEXT: amomax.h.aq s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9b,0x6a,0xa5], inst: AMOMAX_H_AQ(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.h.aq s6, s5, (s4)
# CHECK-NEXT: amominu.h.aq s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x1b,0x5a,0xc5], inst: AMOMINU_H_AQ(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.h.aq s5, s4, (s3)
# CHECK-NEXT: amomaxu.h.aq s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9a,0x49,0xe5], inst: AMOMAXU_H_AQ(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.h.rl a4, ra, (s0)
# CHECK-NEXT: amoswap.h.rl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0x14,0x0a], inst: AMOSWAP_H_RL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.h.rl a1, a2, (a3)
# CHECK-NEXT: amoadd.h.rl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x95,0xc6,0x02], inst: AMOADD_H_RL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.h.rl a2, a3, (a4)
# CHECK-NEXT: amoxor.h.rl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x16,0xd7,0x22], inst: AMOXOR_H_RL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.h.rl a3, a4, (a5)
# CHECK-NEXT: amoand.h.rl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x96,0xe7,0x62], inst: AMOAND_H_RL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.h.rl a4, a5, (a6)
# CHECK-NEXT: amoor.h.rl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0xf8,0x42], inst: AMOOR_H_RL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.h.rl a5, a6, (a7)
# CHECK-NEXT: amomin.h.rl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x97,0x08,0x83], inst: AMOMIN_H_RL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.h.rl s7, s6, (s5)
# CHECK-NEXT: amomax.h.rl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9b,0x6a,0xa3], inst: AMOMAX_H_RL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.h.rl s6, s5, (s4)
# CHECK-NEXT: amominu.h.rl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x1b,0x5a,0xc3], inst: AMOMINU_H_RL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.h.rl s5, s4, (s3)
# CHECK-NEXT: amomaxu.h.rl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9a,0x49,0xe3], inst: AMOMAXU_H_RL(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.h.aqrl a4, ra, (s0)
# CHECK-NEXT: amoswap.h.aqrl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0x14,0x0e], inst: AMOSWAP_H_AQRL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.h.aqrl a1, a2, (a3)
# CHECK-NEXT: amoadd.h.aqrl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x95,0xc6,0x06], inst: AMOADD_H_AQRL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.h.aqrl a2, a3, (a4)
# CHECK-NEXT: amoxor.h.aqrl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x16,0xd7,0x26], inst: AMOXOR_H_AQRL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.h.aqrl a3, a4, (a5)
# CHECK-NEXT: amoand.h.aqrl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x96,0xe7,0x66], inst: AMOAND_H_AQRL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.h.aqrl a4, a5, (a6)
# CHECK-NEXT: amoor.h.aqrl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x17,0xf8,0x46], inst: AMOOR_H_AQRL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.h.aqrl a5, a6, (a7)
# CHECK-NEXT: amomin.h.aqrl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0x97,0x08,0x87], inst: AMOMIN_H_AQRL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.h.aqrl s7, s6, (s5)
# CHECK-NEXT: amomax.h.aqrl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9b,0x6a,0xa7], inst: AMOMAX_H_AQRL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.h.aqrl s6, s5, (s4)
# CHECK-NEXT: amominu.h.aqrl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x1b,0x5a,0xc7], inst: AMOMINU_H_AQRL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.h.aqrl s5, s4, (s3)
# CHECK-NEXT: amomaxu.h.aqrl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x9a,0x49,0xe7], inst: AMOMAXU_H_AQRL(reg:X21, reg:X20, reg:X19[[Y]])
