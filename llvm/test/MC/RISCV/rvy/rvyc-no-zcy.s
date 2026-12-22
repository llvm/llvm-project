/// Check RVY capability pointer mode with Zca (and Zcf/Zclsd/Zcd) when Zcy is
/// not enabled: c.ly*/c.sy* are unavailable (so ly/sy stay uncompressed), and
/// the reused 16-bit encodings remain available for Zcf/Zclsd (RV32Y) and Zcd
/// (RV64Y) with capability base pointers.

// RUN: split-file %s %t

/// Zca without Zcy rejects c.ly*/c.sy* in capability pointer mode:
// RUN: llvm-mc --triple=riscv32 --mattr=+zca,+experimental-y --verify=expected,rv32 %t/invalid.s
// RUN: llvm-mc --triple=riscv64 --mattr=+zca,+experimental-y --verify=expected,rv64 %t/invalid.s

/// RV32Y + Zca + Zcf (no Zcy):
// RUN: llvm-mc --triple=riscv32 --mattr=+zca,+zcf,+f,+experimental-y \
// RUN:   --riscv-no-aliases --show-encoding --show-inst %t/rv32-zcf.s \
// RUN:   | FileCheck %t/rv32-zcf.s --check-prefixes=ZCF,ZCF-ASM
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+zca,+zcf,+f,+experimental-y \
// RUN:   --riscv-add-build-attributes %t/rv32-zcf.s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - \
// RUN:   | FileCheck %t/rv32-zcf.s --check-prefix=ZCF

/// RV32Y + Zca + Zclsd (no Zcy):
// RUN: llvm-mc --triple=riscv32 --mattr=+zca,+zclsd,+zilsd,+experimental-y \
// RUN:   --riscv-no-aliases --show-encoding --show-inst %t/rv32-zclsd.s \
// RUN:   | FileCheck %t/rv32-zclsd.s --check-prefixes=ZCLSD,ZCLSD-ASM
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+zca,+zclsd,+zilsd,+experimental-y \
// RUN:   --riscv-add-build-attributes %t/rv32-zclsd.s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - \
// RUN:   | FileCheck %t/rv32-zclsd.s --check-prefix=ZCLSD

/// RV64Y + Zca + Zcd (no Zcy):
// RUN: llvm-mc --triple=riscv64 --mattr=+zca,+zcd,+d,+experimental-y \
// RUN:   --riscv-no-aliases --show-encoding --show-inst %t/rv64-zcd.s \
// RUN:   | FileCheck %t/rv64-zcd.s --check-prefixes=ZCD,ZCD-ASM
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+zca,+zcd,+d,+experimental-y \
// RUN:   --riscv-add-build-attributes %t/rv64-zcd.s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - \
// RUN:   | FileCheck %t/rv64-zcd.s --check-prefix=ZCD

//--- invalid.s
c.ly a0, 0(a1)
// expected-error@-1:1 {{invalid instruction, any one of the following would fix this:}}
// rv32-note@-2:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV64I Base Instruction Set}}
// rv64-note@-3:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV32I Base Instruction Set}}
// expected-note@-4:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions)}}
c.sy a0, 0(a1)
// expected-error@-1:1 {{invalid instruction, any one of the following would fix this:}}
// rv32-note@-2:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV64I Base Instruction Set}}
// rv64-note@-3:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV32I Base Instruction Set}}
// expected-note@-4:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions)}}
c.lysp a0, 0(sp)
// expected-error@-1:1 {{invalid instruction, any one of the following would fix this:}}
// rv32-note@-2:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV64I Base Instruction Set}}
// rv64-note@-3:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV32I Base Instruction Set}}
// expected-note@-4:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions)}}
c.sysp a0, 0(sp)
// expected-error@-1:1 {{invalid instruction, any one of the following would fix this:}}
// rv32-note@-2:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV64I Base Instruction Set}}
// rv64-note@-3:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions), RV32I Base Instruction Set}}
// expected-note@-4:1 {{instruction requires the following: 'Zcy' (Compressed Capability Load and Store Instructions)}}

//--- rv32-zcf.s
/// Zca integer compressed loads/stores still work, ly/sy stay 32-bit, and Zcf
/// uses capability base pointers:
c.lw a0, 0(a1)
// ZCF: c.lw	a0, 0(a1)
// ZCF-ASM-SAME: # encoding: [0x88,0x41]
// ZCF-ASM-NEXT: # <MCInst #[[#]] C_LW{{$}}
// ZCF-ASM-NEXT: #  <MCOperand Reg:X10>
// ZCF-ASM-NEXT: #  <MCOperand Reg:X11_Y>
// ZCF-ASM-NEXT: #  <MCOperand Imm:0>>
ly a0, 0(a1)
// ZCF-NEXT: ly	a0, 0(a1)
// ZCF-ASM-SAME: # encoding: [0x7b,0x95,0x05,0x00]
// ZCF-ASM-NEXT: # <MCInst #[[#]] LY{{$}}
sy a0, 0(sp)
// ZCF: sy	a0, 0(sp)
// ZCF-ASM-SAME: # encoding: [0x7b,0x20,0xa1,0x00]
// ZCF-ASM-NEXT: # <MCInst #[[#]] SY{{$}}
flw fa0, 4(a1)
// ZCF: c.flw	fa0, 4(a1)
// ZCF-ASM-SAME: # encoding: [0xc8,0x61]
// ZCF-ASM-NEXT: # <MCInst #[[#]] C_FLW{{$}}
// ZCF-ASM-NEXT: #  <MCOperand Reg:F10_F>
// ZCF-ASM-NEXT: #  <MCOperand Reg:X11_Y>
// ZCF-ASM-NEXT: #  <MCOperand Imm:4>>
fsw fa0, 4(a1)
// ZCF-NEXT: c.fsw	fa0, 4(a1)
// ZCF-ASM-SAME: # encoding: [0xc8,0xe1]
// ZCF-ASM-NEXT: # <MCInst #[[#]] C_FSW{{$}}
// ZCF-ASM-NEXT: #  <MCOperand Reg:F10_F>
// ZCF-ASM-NEXT: #  <MCOperand Reg:X11_Y>
// ZCF-ASM-NEXT: #  <MCOperand Imm:4>>
flw fa0, 4(sp)
// ZCF-NEXT: c.flwsp	fa0, 4(sp)
// ZCF-ASM-SAME: # encoding: [0x12,0x65]
// ZCF-ASM-NEXT: # <MCInst #[[#]] C_FLWSP{{$}}
// ZCF-ASM-NEXT: #  <MCOperand Reg:F10_F>
// ZCF-ASM-NEXT: #  <MCOperand Reg:X2_Y>
// ZCF-ASM-NEXT: #  <MCOperand Imm:4>>
fsw fa0, 4(sp)
// ZCF-NEXT: c.fswsp	fa0, 4(sp)
// ZCF-ASM-SAME: # encoding: [0x2a,0xe2]
// ZCF-ASM-NEXT: # <MCInst #[[#]] C_FSWSP{{$}}
// ZCF-ASM-NEXT: #  <MCOperand Reg:F10_F>
// ZCF-ASM-NEXT: #  <MCOperand Reg:X2_Y>
// ZCF-ASM-NEXT: #  <MCOperand Imm:4>>

//--- rv32-zclsd.s
ld a0, 8(a2)
// ZCLSD: c.ld	a0, 8(a2)
// ZCLSD-ASM-SAME: # encoding: [0x08,0x66]
// ZCLSD-ASM-NEXT: # <MCInst #[[#]] C_LD_RV32{{$}}
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X10_X11>
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X12_Y>
// ZCLSD-ASM-NEXT: #  <MCOperand Imm:8>>
sd a0, 8(a2)
// ZCLSD-NEXT: c.sd	a0, 8(a2)
// ZCLSD-ASM-SAME: # encoding: [0x08,0xe6]
// ZCLSD-ASM-NEXT: # <MCInst #[[#]] C_SD_RV32{{$}}
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X10_X11>
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X12_Y>
// ZCLSD-ASM-NEXT: #  <MCOperand Imm:8>>
ld a0, 8(sp)
// ZCLSD-NEXT: c.ldsp	a0, 8(sp)
// ZCLSD-ASM-SAME: # encoding: [0x22,0x65]
// ZCLSD-ASM-NEXT: # <MCInst #[[#]] C_LDSP_RV32{{$}}
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X10_X11>
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X2_Y>
// ZCLSD-ASM-NEXT: #  <MCOperand Imm:8>>
sd a0, 8(sp)
// ZCLSD-NEXT: c.sdsp	a0, 8(sp)
// ZCLSD-ASM-SAME: # encoding: [0x2a,0xe4]
// ZCLSD-ASM-NEXT: # <MCInst #[[#]] C_SDSP_RV32{{$}}
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X10_X11>
// ZCLSD-ASM-NEXT: #  <MCOperand Reg:X2_Y>
// ZCLSD-ASM-NEXT: #  <MCOperand Imm:8>>

//--- rv64-zcd.s
ly a0, 0(a1)
// ZCD: ly	a0, 0(a1)
// ZCD-ASM-SAME: # encoding: [0x7b,0x95,0x05,0x00]
// ZCD-ASM-NEXT: # <MCInst #[[#]] LY{{$}}
sy a0, 0(sp)
// ZCD: sy	a0, 0(sp)
// ZCD-ASM-SAME: # encoding: [0x7b,0x20,0xa1,0x00]
// ZCD-ASM-NEXT: # <MCInst #[[#]] SY{{$}}
fld fa0, 8(a1)
// ZCD: c.fld	fa0, 8(a1)
// ZCD-ASM-SAME: # encoding: [0x88,0x25]
// ZCD-ASM-NEXT: # <MCInst #[[#]] C_FLD{{$}}
// ZCD-ASM-NEXT: #  <MCOperand Reg:F10_D>
// ZCD-ASM-NEXT: #  <MCOperand Reg:X11_Y>
// ZCD-ASM-NEXT: #  <MCOperand Imm:8>>
fsd fa0, 8(a1)
// ZCD-NEXT: c.fsd	fa0, 8(a1)
// ZCD-ASM-SAME: # encoding: [0x88,0xa5]
// ZCD-ASM-NEXT: # <MCInst #[[#]] C_FSD{{$}}
// ZCD-ASM-NEXT: #  <MCOperand Reg:F10_D>
// ZCD-ASM-NEXT: #  <MCOperand Reg:X11_Y>
// ZCD-ASM-NEXT: #  <MCOperand Imm:8>>
fld fa0, 8(sp)
// ZCD-NEXT: c.fldsp	fa0, 8(sp)
// ZCD-ASM-SAME: # encoding: [0x22,0x25]
// ZCD-ASM-NEXT: # <MCInst #[[#]] C_FLDSP{{$}}
// ZCD-ASM-NEXT: #  <MCOperand Reg:F10_D>
// ZCD-ASM-NEXT: #  <MCOperand Reg:X2_Y>
// ZCD-ASM-NEXT: #  <MCOperand Imm:8>>
fsd fa0, 8(sp)
// ZCD-NEXT: c.fsdsp	fa0, 8(sp)
// ZCD-ASM-SAME: # encoding: [0x2a,0xa4]
// ZCD-ASM-NEXT: # <MCInst #[[#]] C_FSDSP{{$}}
// ZCD-ASM-NEXT: #  <MCOperand Reg:F10_D>
// ZCD-ASM-NEXT: #  <MCOperand Reg:X2_Y>
// ZCD-ASM-NEXT: #  <MCOperand Imm:8>>
