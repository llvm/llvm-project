# RUN: not llvm-mc -triple=riscv64 -mattr=+experimental-y,+zce,+zcmp /dev/null 2>&1 | FileCheck %s --check-prefix=RV64Y-ZCE-ZCMP
# RUN: not llvm-mc -triple=riscv32 -mattr=+experimental-y,+experimental-zcy,+zcf /dev/null 2>&1 | FileCheck %s --check-prefix=RV32Y-ZCF
# RUN: not llvm-mc -triple=riscv32 -mattr=+experimental-y,+experimental-zcy,+zclsd /dev/null 2>&1 | FileCheck %s --check-prefix=RV32Y-ZCLSD
# RUN: not llvm-mc -triple=riscv64 -mattr=+experimental-y,+experimental-zcy,+zcd /dev/null 2>&1 | FileCheck %s --check-prefix=RV64Y-ZCD
# RUN: not llvm-mc -triple=riscv64 -mattr=+experimental-zcy /dev/null 2>&1 | FileCheck %s --check-prefix=RVI-ZCY
# RUN: not llvm-mc -triple=riscv64 -mattr=+experimental-y,+c,+zcmp /dev/null 2>&1 | FileCheck %s --check-prefix=RV64Y-C-ZCMP
# RUN: not llvm-mc -triple=riscv64 -mattr=+experimental-y,+experimental-zcy,+zcmp /dev/null 2>&1 | FileCheck %s --check-prefix=RV64Y-ZCY-ZCMP

# RUN: llvm-mc --verify -triple=riscv64 < %s

# RV64Y-ZCE-ZCMP: LLVM ERROR: 'zcmp' and 'zcy' extensions are incompatible
# RV32Y-ZCF: LLVM ERROR: 'zcf' and 'zcy' extensions are incompatible
# RV32Y-ZCLSD: LLVM ERROR: 'zclsd' and 'zcy' extensions are incompatible
# RV64Y-ZCD: LLVM ERROR: 'zcd' and 'zcy' extensions are incompatible
# RVI-ZCY: LLVM ERROR: 'zcy' requires 'y' extension to also be specified
# RV64Y-C-ZCMP: LLVM ERROR: 'zcmp' and 'zcy' extensions are incompatible
# RV64Y-ZCY-ZCMP: LLVM ERROR: 'zcmp' and 'zcy' extensions are incompatible

.attribute arch, "rv64y0p911_zce_zcmt" # expected-error {{invalid arch name 'rv64y0p911_zce_zcmt', 'zcmt' and 'zcy' extensions are incompatible}}

.attribute arch, "rv32y0p911_zcf_zcy0p911" # expected-error {{invalid arch name 'rv32y0p911_zcf_zcy0p911', 'zcf' and 'zcy' extensions are incompatible}}

.attribute arch, "rv32y0p911_zclsd_zcy0p911" # expected-error {{invalid arch name 'rv32y0p911_zclsd_zcy0p911', 'zclsd' and 'zcy' extensions are incompatible}}

.attribute arch, "rv64y0p911_zcd_zcy0p911" # expected-error {{invalid arch name 'rv64y0p911_zcd_zcy0p911', 'zcd' and 'zcy' extensions are incompatible}}

.attribute arch, "rv64i_zcy0p911" # expected-error {{invalid arch name 'rv64i_zcy0p911', 'zcy' requires 'y' extension to also be specified}}

.attribute arch, "rv64y0p911_c_zcmp" # expected-error {{invalid arch name 'rv64y0p911_c_zcmp', 'zcmp' and 'zcy' extensions are incompatible}}

.attribute arch, "rv64y0p911_zcy0p911_zcmp" # expected-error {{invalid arch name 'rv64y0p911_zcy0p911_zcmp', 'zcmp' and 'zcy' extensions are incompatible}}

## Check that resetToArch does not enable 'zcd' on rv64y or 'zcf' on rv64i.
.attribute arch, "rv64y0p911_c_d"
c.fld fa0, 0(a0) # expected-error:1 {{instruction requires the following: 'C' (Compressed Instructions) and 'D' (Double-Precision Floating-Point) or 'Zcd' (Compressed Double-Precision Floating-Point Instructions)}}
.option arch, +m

.option arch, rv64y0p911_c_d
c.fld fa0, 0(a0) # expected-error:1 {{instruction requires the following: 'C' (Compressed Instructions) and 'D' (Double-Precision Floating-Point) or 'Zcd' (Compressed Double-Precision Floating-Point Instructions)}}
.option arch, +m

.attribute arch, "rv32i"
.attribute arch, "rv64icf"
c.flw fa0, 0(a0) # expected-error:1 {{instruction requires the following: 'C' (Compressed Instructions) and 'F' (Single-Precision Floating-Point) or 'Zcf' (Compressed Single-Precision Floating-Point Instructions), RV32I Base Instruction Set}}
.option arch, +m
