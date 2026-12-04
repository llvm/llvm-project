## Pipe the assembly output through a second llvm-mc invocation to ensure the
## emitted '.attribute 5, "..."' arch string round-trips cleanly.
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+d,+c | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64YDC
# RUN: llvm-mc %s -triple=riscv32 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+f,+c | llvm-mc -triple=riscv32 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV32YFC
# RUN: llvm-mc %s -triple=riscv32 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zca,+f | llvm-mc -triple=riscv32 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV32Y-ZCA-F
# RUN: llvm-mc %s -triple=riscv32 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+experimental-zcy,+f | llvm-mc -triple=riscv32 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV32YFC
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zca,+d | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64Y-ZCA-D
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+experimental-zcy,+d | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64YDC
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zca,+zcb | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64Y-ZCA-ZCB
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zca,+zcmp | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64Y-ZCA-ZCMP
# RUN: llvm-mc %s -triple=riscv32 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zce | llvm-mc -triple=riscv32 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV32Y-ZCE
# RUN: llvm-mc %s -triple=riscv32 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zce,+f | llvm-mc -triple=riscv32 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV32Y-ZCE-F
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zce | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64Y-ZCE
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+c,+zcb | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64Y-ZCE
# RUN: llvm-mc %s -triple=riscv64 -filetype=asm -riscv-add-build-attributes \
# RUN:   -mattr=+experimental-y,+zce,+d | llvm-mc -triple=riscv64 -filetype=asm \
# RUN:   | FileCheck %s --check-prefix=RV64Y-ZCE-D

## RV64Y + D + C (or Zcy): y is enabled, so zcd is not implied; zca + zcy implies c.
# RV64YDC: .attribute 5, "rv64y0p911_f2p2_d2p2_c2p0_zicsr2p0_zca1p0_zcy0p911"

## RV32Y + F + C (or Zcy): y is enabled, so zcf is not implied; zca + zcy implies c.
# RV32YFC: .attribute 5, "rv32y0p911_f2p2_c2p0_zicsr2p0_zca1p0_zcy0p911"

## RV32Y + ZCA + F (without Zcy): does not imply c.
# RV32Y-ZCA-F: .attribute 5, "rv32y0p911_f2p2_zicsr2p0_zca1p0"

## RV64Y + ZCA + D (without Zcy): does not imply c.
# RV64Y-ZCA-D: .attribute 5, "rv64y0p911_f2p2_d2p2_zicsr2p0_zca1p0"

## RV64Y + ZCA + ZCB (without Zcy): does not imply c or zce.
# RV64Y-ZCA-ZCB: .attribute 5, "rv64y0p911_zca1p0_zcb1p0"

## RV64Y + ZCA + ZCMP (without Zcy): allowed when Zcy is not enabled.
# RV64Y-ZCA-ZCMP: .attribute 5, "rv64y0p911_zca1p0_zcmp1p0"

## RV32Y + ZCE: zce implies zca, zcb, zcmp, zcmt, and zcy; zca + zcy implies c.
# RV32Y-ZCE: .attribute 5, "rv32y0p911_c2p0_zicsr2p0_zca1p0_zcb1p0_zce1p0_zcmp1p0_zcmt1p0_zcy0p911"

## RV32Y + ZCE + F: y is enabled, so zcf is not implied by zce + f; zca + zcy implies c.
# RV32Y-ZCE-F: .attribute 5, "rv32y0p911_f2p2_c2p0_zicsr2p0_zca1p0_zcb1p0_zce1p0_zcmp1p0_zcmt1p0_zcy0p911"

## RV64Y + ZCE: zce implies zca, zcb, and zcy (but not zcmp/zcmt, which conflict
## with zcy); zca + zcy implies c. Conversely, c + zcb implies zce.
# RV64Y-ZCE: .attribute 5, "rv64y0p911_c2p0_zca1p0_zcb1p0_zce1p0_zcy0p911"

## RV64Y + ZCE + D: y is enabled, so zcd is not implied.
# RV64Y-ZCE-D: .attribute 5, "rv64y0p911_f2p2_d2p2_c2p0_zicsr2p0_zca1p0_zcb1p0_zce1p0_zcy0p911"
