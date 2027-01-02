// RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+d,+q,+zfh --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY=_Y %s
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y,+d,+q,+zfh --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d -r --no-print-imm-hex - | FileCheck --check-prefixes=CHECK,CHECK-OBJ %s
// RUN: llvm-mc --triple=riscv32 --mattr=+experimental-zyhybrid,+d,+q,+zfh --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY= %s
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-zyhybrid,+d,+q,+zfh --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d -r --no-print-imm-hex - | FileCheck --check-prefixes=CHECK,CHECK-OBJ %s

// RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y,+d,+q,+zfh --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY=_Y %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+d,+q,+zfh --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d -r --no-print-imm-hex - | FileCheck --check-prefixes=CHECK,CHECK-OBJ %s
// RUN: llvm-mc --triple=riscv64 --mattr=+experimental-zyhybrid,+d,+q,+zfh --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY= %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid,+d,+q,+zfh --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d -r --no-print-imm-hex - | FileCheck --check-prefixes=CHECK,CHECK-OBJ %s

/// Both capability & normal RISC-V instruction use the same encoding, and the
/// same MCInst as we rely on RegClassByHwMode to select the right base pointer.
/// The only difference is that using register x0 as the base is illegal for
/// RVY (see rvy-invalid-load-store.s).

lb a0, 0(a1)
// CHECK: lb	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x03,0x85,0x05,0x00], inst: LB(reg:X10, reg:X11[[Y]], imm:0)
lbu a0, 0(a1)
// CHECK: lbu	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x03,0xc5,0x05,0x00], inst: LBU(reg:X10, reg:X11[[Y]], imm:0)
lh a0, 0(a1)
// CHECK: lh	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x03,0x95,0x05,0x00], inst: LH(reg:X10, reg:X11[[Y]], imm:0)
lhu a0, 0(a1)
// CHECK: lhu	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x03,0xd5,0x05,0x00], inst: LHU(reg:X10, reg:X11[[Y]], imm:0)
lw a0, 0(a1)
// CHECK: lw	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x03,0xa5,0x05,0x00], inst: LW(reg:X10, reg:X11[[Y]], imm:0)
sb a0, 0(a1)
// CHECK: sb	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x23,0x80,0xa5,0x00], inst: SB(reg:X10, reg:X11[[Y]], imm:0)
sh a0, 0(a1)
// CHECK: sh	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x23,0x90,0xa5,0x00], inst: SH(reg:X10, reg:X11[[Y]], imm:0)
sw a0, 0(a1)
// CHECK: sw	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x23,0xa0,0xa5,0x00], inst: SW(reg:X10, reg:X11[[Y]], imm:0)

///
/// Capability load & store
///
ly a0, 0(a1)
// CHECK: ly	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x7b,0x95,0x05,0x00], inst: LY(reg:X10_Y, reg:X11[[Y]], imm:0)
sy a0, 0(a1)
// CHECK: sy	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x7b,0xa0,0xa5,0x00], inst: SY(reg:X10_Y, reg:X11[[Y]], imm:0)

///
/// Floating point load & store
///
flw fa0, 0(a1)
// CHECK: flw	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x07,0xa5,0x05,0x00], inst: FLW(reg:F10_F, reg:X11[[Y]], imm:0)
fsw fa0, 0(a1)
// CHECK: fsw	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x27,0xa0,0xa5,0x00], inst: FSW(reg:F10_F, reg:X11[[Y]], imm:0)
fld fa0, 0(a1)
// CHECK: fld	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x07,0xb5,0x05,0x00], inst: FLD(reg:F10_D, reg:X11[[Y]], imm:0)
fsd fa0, 0(a1)
// CHECK: fsd	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x27,0xb0,0xa5,0x00], inst: FSD(reg:F10_D, reg:X11[[Y]], imm:0)
flh fa0, 0(a1)
// CHECK: flh	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x07,0x95,0x05,0x00], inst: FLH(reg:F10_H, reg:X11[[Y]], imm:0)
fsh fa0, 0(a1)
// CHECK: fsh	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x27,0x90,0xa5,0x00], inst: FSH(reg:F10_H, reg:X11[[Y]], imm:0)
flq fa0, 0(a1)
// CHECK: flq	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x07,0xc5,0x05,0x00], inst: FLQ(reg:F10_Q, reg:X11[[Y]], imm:0)
fsq fa0, 0(a1)
// CHECK: fsq	fa0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x27,0xc0,0xa5,0x00], inst: FSQ(reg:F10_Q, reg:X11[[Y]], imm:0)

///
/// Pseudos loading from and storing to a symbol
///

lb a0, sym
// CHECK: .Lpcrel_hi0
// CHECK-OBJ-NEXT: auipc a0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: lb a0, 0(a0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi0
// CHECK-ASM-NEXT: auipc a0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x17,0bAAAA0101,A,A], inst: AUIPC(reg:X10[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: lb a0, %pcrel_lo(.Lpcrel_hi0)(a0)
// CHECK-ASM-SAME: # encoding: [0x03,0x05,0bAAAA0101,A], inst: LB(reg:X10, reg:X10[[Y]], expr:%pcrel_lo(.Lpcrel_hi0))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi0), kind: fixup_riscv_pcrel_lo12_i

lbu a0, sym
// CHECK: .Lpcrel_hi1
// CHECK-OBJ-NEXT: auipc a0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: lbu a0, 0(a0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi1
// CHECK-ASM-NEXT: auipc a0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x17,0bAAAA0101,A,A], inst: AUIPC(reg:X10[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: lbu a0, %pcrel_lo(.Lpcrel_hi1)(a0)
// CHECK-ASM-SAME: # encoding: [0x03,0x45,0bAAAA0101,A], inst: LBU(reg:X10, reg:X10[[Y]], expr:%pcrel_lo(.Lpcrel_hi1))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi1), kind: fixup_riscv_pcrel_lo12_i

lh a0, sym
// CHECK: .Lpcrel_hi2
// CHECK-OBJ-NEXT: auipc a0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: lh a0, 0(a0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi2
// CHECK-ASM-NEXT: auipc a0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x17,0bAAAA0101,A,A], inst: AUIPC(reg:X10[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: lh a0, %pcrel_lo(.Lpcrel_hi2)(a0)
// CHECK-ASM-SAME: # encoding: [0x03,0x15,0bAAAA0101,A], inst: LH(reg:X10, reg:X10[[Y]], expr:%pcrel_lo(.Lpcrel_hi2))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi2), kind: fixup_riscv_pcrel_lo12_i

lhu a0, sym
// CHECK: .Lpcrel_hi3
// CHECK-OBJ-NEXT: auipc a0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: lhu a0, 0(a0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi3
// CHECK-ASM-NEXT: auipc a0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x17,0bAAAA0101,A,A], inst: AUIPC(reg:X10[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: lhu a0, %pcrel_lo(.Lpcrel_hi3)(a0)
// CHECK-ASM-SAME: # encoding: [0x03,0x55,0bAAAA0101,A], inst: LHU(reg:X10, reg:X10[[Y]], expr:%pcrel_lo(.Lpcrel_hi3))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi3), kind: fixup_riscv_pcrel_lo12_i

lw a0, sym
// CHECK: .Lpcrel_hi4
// CHECK-OBJ-NEXT: auipc a0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: lw a0, 0(a0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi4
// CHECK-ASM-NEXT: auipc a0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x17,0bAAAA0101,A,A], inst: AUIPC(reg:X10[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: lw a0, %pcrel_lo(.Lpcrel_hi4)(a0)
// CHECK-ASM-SAME: # encoding: [0x03,0x25,0bAAAA0101,A], inst: LW(reg:X10, reg:X10[[Y]], expr:%pcrel_lo(.Lpcrel_hi4))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi4), kind: fixup_riscv_pcrel_lo12_i

ly a0, sym
// CHECK: .Lpcrel_hi5
// CHECK-OBJ-NEXT: auipc a0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: ly a0, 0(a0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi5
// CHECK-ASM-NEXT: auipc a0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x17,0bAAAA0101,A,A], inst: AUIPC(reg:X10[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: ly a0, %pcrel_lo(.Lpcrel_hi5)(a0)
// CHECK-ASM-SAME: # encoding: [0x7b,0x15,0bAAAA0101,A], inst: LY(reg:X10_Y, reg:X10[[Y]], expr:%pcrel_lo(.Lpcrel_hi5))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi5), kind: fixup_riscv_pcrel_lo12_i

sb a0, sym, t0
// CHECK: .Lpcrel_hi6
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: sb a0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi6
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: sb a0, %pcrel_lo(.Lpcrel_hi6)(t0)
// CHECK-ASM-SAME: # encoding: [0x23'A',0x80'A',0xa2'A',A], inst: SB(reg:X10, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi6))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi6), kind: fixup_riscv_pcrel_lo12_s

sh a0, sym, t0
// CHECK: .Lpcrel_hi7
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: sh a0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi7
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: sh a0, %pcrel_lo(.Lpcrel_hi7)(t0)
// CHECK-ASM-SAME: # encoding: [0x23'A',0x90'A',0xa2'A',A], inst: SH(reg:X10, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi7))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi7), kind: fixup_riscv_pcrel_lo12_s

sw a0, sym, t0
// CHECK: .Lpcrel_hi8
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: sw a0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi8
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: sw a0, %pcrel_lo(.Lpcrel_hi8)(t0)
// CHECK-ASM-SAME: # encoding: [0x23'A',0xa0'A',0xa2'A',A], inst: SW(reg:X10, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi8))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi8), kind: fixup_riscv_pcrel_lo12_s

sy a0, sym, t0
// CHECK: .Lpcrel_hi9
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: sy a0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi9
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: sy a0, %pcrel_lo(.Lpcrel_hi9)(t0)
// CHECK-ASM-SAME: # encoding: [0x7b'A',0xa0'A',0xa2'A',A], inst: SY(reg:X10_Y, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi9))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi9), kind: fixup_riscv_pcrel_lo12_s

flw fa0, sym, t0
// CHECK: .Lpcrel_hi10
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: flw fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi10
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: flw fa0, %pcrel_lo(.Lpcrel_hi10)(t0)
// CHECK-ASM-SAME: # encoding: [0x07,0xa5,0bAAAA0010,A], inst: FLW(reg:F10_F, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi10))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi10), kind: fixup_riscv_pcrel_lo12_i

fld fa0, sym, t0
// CHECK: .Lpcrel_hi11
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: fld fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi11
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: fld fa0, %pcrel_lo(.Lpcrel_hi11)(t0)
// CHECK-ASM-SAME: # encoding: [0x07,0xb5,0bAAAA0010,A], inst: FLD(reg:F10_D, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi11))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi11), kind: fixup_riscv_pcrel_lo12_i

flh fa0, sym, t0
// CHECK: .Lpcrel_hi12
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: flh fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi12
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: flh fa0, %pcrel_lo(.Lpcrel_hi12)(t0)
// CHECK-ASM-SAME: # encoding: [0x07,0x95,0bAAAA0010,A], inst: FLH(reg:F10_H, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi12))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi12), kind: fixup_riscv_pcrel_lo12_i

flq fa0, sym, t0
// CHECK: .Lpcrel_hi13
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: flq fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_I .Lpcrel_hi13
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: flq fa0, %pcrel_lo(.Lpcrel_hi13)(t0)
// CHECK-ASM-SAME: # encoding: [0x07,0xc5,0bAAAA0010,A], inst: FLQ(reg:F10_Q, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi13))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi13), kind: fixup_riscv_pcrel_lo12_i

fsw fa0, sym, t0
// CHECK: .Lpcrel_hi14
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: fsw fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi14
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: fsw fa0, %pcrel_lo(.Lpcrel_hi14)(t0)
// CHECK-ASM-SAME: # encoding: [0x27'A',0xa0'A',0xa2'A',A], inst: FSW(reg:F10_F, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi14))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi14), kind: fixup_riscv_pcrel_lo12_s

fsd fa0, sym, t0
// CHECK: .Lpcrel_hi15
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: fsd fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi15
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: fsd fa0, %pcrel_lo(.Lpcrel_hi15)(t0)
// CHECK-ASM-SAME: # encoding: [0x27'A',0xb0'A',0xa2'A',A], inst: FSD(reg:F10_D, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi15))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi15), kind: fixup_riscv_pcrel_lo12_s

fsh fa0, sym, t0
// CHECK: .Lpcrel_hi16
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: fsh fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi16
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: fsh fa0, %pcrel_lo(.Lpcrel_hi16)(t0)
// CHECK-ASM-SAME: # encoding: [0x27'A',0x90'A',0xa2'A',A], inst: FSH(reg:F10_H, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi16))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi16), kind: fixup_riscv_pcrel_lo12_s

fsq fa0, sym, t0
// CHECK: .Lpcrel_hi17
// CHECK-OBJ-NEXT: auipc t0, 0
// CHECK-OBJ-NEXT: R_RISCV_PCREL_HI20 sym
// CHECK-OBJ-NEXT: fsq fa0, 0(t0)
// CHECK-OBJ-NEXT: R_RISCV_PCREL_LO12_S .Lpcrel_hi17
// CHECK-ASM-NEXT: auipc t0, %pcrel_hi(sym)
// CHECK-ASM-SAME: # encoding: [0x97,0bAAAA0010,A,A], inst: AUIPC(reg:X5[[Y]], expr:%pcrel_hi(sym))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_hi(sym), kind: fixup_riscv_pcrel_hi20
// CHECK-ASM-NEXT: fsq fa0, %pcrel_lo(.Lpcrel_hi17)(t0)
// CHECK-ASM-SAME: # encoding: [0x27'A',0xc0'A',0xa2'A',A], inst: FSQ(reg:F10_Q, reg:X5[[Y]], expr:%pcrel_lo(.Lpcrel_hi17))
// CHECK-ASM-NEXT: #   fixup A - offset: 0, value: %pcrel_lo(.Lpcrel_hi17), kind: fixup_riscv_pcrel_lo12_s
