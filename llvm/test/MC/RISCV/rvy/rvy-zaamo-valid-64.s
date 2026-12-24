## Use --show-inst=compact to verify X*_Y vs X* operands since they print identically.
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+a -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+a < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+a -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+zaamo -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+zaamo < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+zaamo -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+a,+experimental-zyhybrid -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+a,+experimental-zyhybrid < %s \
# RUN:   | llvm-objdump --mattr=+a,+experimental-zyhybrid -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-zyhybrid,+zaamo -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid,+zaamo < %s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+zaamo -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s

# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+a --verify %s
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+zaamo --verify %s
# RUN: llvm-mc --triple=riscv32 --mattr=+a,+experimental-zyhybrid --verify %s
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-zyhybrid,+zaamo --verify %s

amoswap.d a4, ra, (s0) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK: amoswap.d a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0x14,0x08], inst: AMOSWAP_D(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.d a1, a2, (a3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoadd.d a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb5,0xc6,0x00], inst: AMOADD_D(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.d a2, a3, (a4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoxor.d a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x36,0xd7,0x20], inst: AMOXOR_D(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.d a3, a4, (a5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoand.d a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb6,0xe7,0x60], inst: AMOAND_D(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.d a4, a5, (a6) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoor.d a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0xf8,0x40], inst: AMOOR_D(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.d a5, a6, (a7) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomin.d a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb7,0x08,0x81], inst: AMOMIN_D(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.d s7, s6, (s5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomax.d s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xbb,0x6a,0xa1], inst: AMOMAX_D(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.d s6, s5, (s4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amominu.d s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x3b,0x5a,0xc1], inst: AMOMINU_D(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.d s5, s4, (s3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomaxu.d s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xba,0x49,0xe1], inst: AMOMAXU_D(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.d.aq a4, ra, (s0) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoswap.d.aq a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0x14,0x0c], inst: AMOSWAP_D_AQ(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.d.aq a1, a2, (a3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoadd.d.aq a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb5,0xc6,0x04], inst: AMOADD_D_AQ(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.d.aq a2, a3, (a4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoxor.d.aq a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x36,0xd7,0x24], inst: AMOXOR_D_AQ(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.d.aq a3, a4, (a5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoand.d.aq a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb6,0xe7,0x64], inst: AMOAND_D_AQ(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.d.aq a4, a5, (a6) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoor.d.aq a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0xf8,0x44], inst: AMOOR_D_AQ(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.d.aq a5, a6, (a7) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomin.d.aq a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb7,0x08,0x85], inst: AMOMIN_D_AQ(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.d.aq s7, s6, (s5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomax.d.aq s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xbb,0x6a,0xa5], inst: AMOMAX_D_AQ(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.d.aq s6, s5, (s4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amominu.d.aq s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x3b,0x5a,0xc5], inst: AMOMINU_D_AQ(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.d.aq s5, s4, (s3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomaxu.d.aq s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xba,0x49,0xe5], inst: AMOMAXU_D_AQ(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.d.rl a4, ra, (s0) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoswap.d.rl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0x14,0x0a], inst: AMOSWAP_D_RL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.d.rl a1, a2, (a3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoadd.d.rl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb5,0xc6,0x02], inst: AMOADD_D_RL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.d.rl a2, a3, (a4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoxor.d.rl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x36,0xd7,0x22], inst: AMOXOR_D_RL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.d.rl a3, a4, (a5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoand.d.rl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb6,0xe7,0x62], inst: AMOAND_D_RL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.d.rl a4, a5, (a6) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoor.d.rl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0xf8,0x42], inst: AMOOR_D_RL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.d.rl a5, a6, (a7) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomin.d.rl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb7,0x08,0x83], inst: AMOMIN_D_RL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.d.rl s7, s6, (s5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomax.d.rl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xbb,0x6a,0xa3], inst: AMOMAX_D_RL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.d.rl s6, s5, (s4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amominu.d.rl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x3b,0x5a,0xc3], inst: AMOMINU_D_RL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.d.rl s5, s4, (s3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomaxu.d.rl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xba,0x49,0xe3], inst: AMOMAXU_D_RL(reg:X21, reg:X20, reg:X19[[Y]])
# CHECK-ASM-EMPTY:

amoswap.d.aqrl a4, ra, (s0) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoswap.d.aqrl a4, ra, (s0)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0x14,0x0e], inst: AMOSWAP_D_AQRL(reg:X14, reg:X1, reg:X8[[Y]])
# CHECK-ASM-EMPTY:

amoadd.d.aqrl a1, a2, (a3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoadd.d.aqrl a1, a2, (a3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb5,0xc6,0x06], inst: AMOADD_D_AQRL(reg:X11, reg:X12, reg:X13[[Y]])
# CHECK-ASM-EMPTY:

amoxor.d.aqrl a2, a3, (a4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoxor.d.aqrl a2, a3, (a4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x36,0xd7,0x26], inst: AMOXOR_D_AQRL(reg:X12, reg:X13, reg:X14[[Y]])
# CHECK-ASM-EMPTY:

amoand.d.aqrl a3, a4, (a5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoand.d.aqrl a3, a4, (a5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb6,0xe7,0x66], inst: AMOAND_D_AQRL(reg:X13, reg:X14, reg:X15[[Y]])
# CHECK-ASM-EMPTY:

amoor.d.aqrl a4, a5, (a6) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amoor.d.aqrl a4, a5, (a6)
# CHECK-ASM-SAME: # encoding: [0x2f,0x37,0xf8,0x46], inst: AMOOR_D_AQRL(reg:X14, reg:X15, reg:X16[[Y]])
# CHECK-ASM-EMPTY:

amomin.d.aqrl a5, a6, (a7) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomin.d.aqrl a5, a6, (a7)
# CHECK-ASM-SAME: # encoding: [0xaf,0xb7,0x08,0x87], inst: AMOMIN_D_AQRL(reg:X15, reg:X16, reg:X17[[Y]])
# CHECK-ASM-EMPTY:

amomax.d.aqrl s7, s6, (s5) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomax.d.aqrl s7, s6, (s5)
# CHECK-ASM-SAME: # encoding: [0xaf,0xbb,0x6a,0xa7], inst: AMOMAX_D_AQRL(reg:X23, reg:X22, reg:X21[[Y]])
# CHECK-ASM-EMPTY:

amominu.d.aqrl s6, s5, (s4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amominu.d.aqrl s6, s5, (s4)
# CHECK-ASM-SAME: # encoding: [0x2f,0x3b,0x5a,0xc7], inst: AMOMINU_D_AQRL(reg:X22, reg:X21, reg:X20[[Y]])
# CHECK-ASM-EMPTY:

amomaxu.d.aqrl s5, s4, (s3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: amomaxu.d.aqrl s5, s4, (s3)
# CHECK-ASM-SAME: # encoding: [0xaf,0xba,0x49,0xe7], inst: AMOMAXU_D_AQRL(reg:X21, reg:X20, reg:X19[[Y]])
