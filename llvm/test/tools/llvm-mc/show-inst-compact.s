# REQUIRES: riscv-registered-target

# RUN: llvm-mc --triple=riscv64 --mattr=+d,+zfh,+v --show-inst=compact %s \
# RUN:   | FileCheck %s --check-prefix=COMPACT
# RUN: llvm-mc --triple=riscv64 --mattr=+d,+zfh,+v --show-encoding --show-inst=compact %s \
# RUN:   | FileCheck %s --check-prefix=COMPACT-ENC
# RUN: llvm-mc --triple=riscv64 --mattr=+d,+zfh,+v --show-inst %s \
# RUN:   | FileCheck %s --check-prefix=FULL
# RUN: llvm-mc --triple=riscv64 --mattr=+d,+zfh,+v --show-inst=full %s \
# RUN:   | FileCheck %s --check-prefix=FULL
# RUN: llvm-mc --triple=riscv64 --mattr=+d,+zfh,+v --show-inst=none %s \
# RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not='inst:' --implicit-check-not='<MCInst'
# RUN: echo '0x53 0xf5 0xc5 0x00 0x53 0xf5 0xc5 0x02 0x57 0x24 0x28 0x52' \
# RUN:   | llvm-mc --triple=riscv64 --mattr=+d,+v --disassemble --show-inst=compact \
# RUN:   | FileCheck %s --check-prefix=DISASM
# RUN: not llvm-mc --triple=riscv64 --show-inst=invalid %s 2>&1 \
# RUN:   | FileCheck %s --check-prefix=ERR

fadd.h fa0, fa1, fa2
# COMPACT:          fadd.h fa0, fa1, fa2 # inst: FADD_H(reg:F10_H, reg:F11_H, reg:F12_H, imm:7)
# COMPACT-ENC:      fadd.h fa0, fa1, fa2 # encoding: [0x53,0xf5,0xc5,0x04], inst: FADD_H(reg:F10_H, reg:F11_H, reg:F12_H, imm:7)
# FULL:             fadd.h fa0, fa1, fa2 # <MCInst #[[#]] FADD_H
# FULL-NEXT:        #  <MCOperand Reg:F10_H>
# FULL-NEXT:        #  <MCOperand Reg:F11_H>
# FULL-NEXT:        #  <MCOperand Reg:F12_H>
# FULL-NEXT:        #  <MCOperand Imm:7>>
# NONE:             fadd.h fa0, fa1, fa2

fadd.s fa0, fa1, fa2
# COMPACT:          fadd.s fa0, fa1, fa2 # inst: FADD_S(reg:F10_F, reg:F11_F, reg:F12_F, imm:7)
# COMPACT-ENC:      fadd.s fa0, fa1, fa2 # encoding: [0x53,0xf5,0xc5,0x00], inst: FADD_S(reg:F10_F, reg:F11_F, reg:F12_F, imm:7)
# DISASM:           fadd.s fa0, fa1, fa2 # inst: FADD_S(reg:F10_F, reg:F11_F, reg:F12_F, imm:7)

fadd.d fa0, fa1, fa2
# COMPACT:          fadd.d fa0, fa1, fa2 # inst: FADD_D(reg:F10_D, reg:F11_D, reg:F12_D, imm:7)
# COMPACT-ENC:      fadd.d fa0, fa1, fa2 # encoding: [0x53,0xf5,0xc5,0x02], inst: FADD_D(reg:F10_D, reg:F11_D, reg:F12_D, imm:7)
# DISASM:           fadd.d fa0, fa1, fa2 # inst: FADD_D(reg:F10_D, reg:F11_D, reg:F12_D, imm:7)

viota.m v8, v2
# COMPACT:          viota.m v8, v2 # inst: VIOTA_M(reg:V8, reg:V2, reg:noreg)
# COMPACT-ENC:      viota.m v8, v2 # encoding: [0x57,0x24,0x28,0x52], inst: VIOTA_M(reg:V8, reg:V2, reg:noreg)
# DISASM:           viota.m v8, v2 # inst: VIOTA_M(reg:V8, reg:V2, reg:noreg)

viota.m v8, v2, v0.t
# COMPACT:          viota.m v8, v2, v0.t # inst: VIOTA_M(reg:V8, reg:V2, reg:V0)
# COMPACT-ENC:      viota.m v8, v2, v0.t # encoding: [0x57,0x24,0x28,0x50], inst: VIOTA_M(reg:V8, reg:V2, reg:V0)

addi a0, a1, 16
# COMPACT:          addi a0, a1, 16 # inst: ADDI(reg:X10, reg:X11, imm:16)
# COMPACT-ENC:      addi a0, a1, 16 # encoding: [0x13,0x85,0x05,0x01], inst: ADDI(reg:X10, reg:X11, imm:16)

ebreak
# COMPACT:          ebreak # inst: EBREAK()
# COMPACT-ENC:      ebreak # encoding: [0x73,0x00,0x10,0x00], inst: EBREAK()

auipc a0, %pcrel_hi(foo)
# COMPACT:          auipc a0, %pcrel_hi(foo) # inst: AUIPC(reg:X10, expr:%pcrel_hi(foo))
# COMPACT-ENC:      auipc a0, %pcrel_hi(foo) # encoding: [0x17,0bAAAA0101,A,A], inst: AUIPC(reg:X10, expr:%pcrel_hi(foo))
# COMPACT-ENC-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(foo), kind: fixup_riscv_pcrel_hi20

# ERR: Cannot find option named 'invalid'
