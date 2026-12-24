## Use --show-inst=compact to verify X* vs X*_Y base pointer operands since they print identically.
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+a -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+a < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+a -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+zalrsc -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+zalrsc < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+zalrsc -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+a,+experimental-zyhybrid -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+a,+experimental-zyhybrid < %s \
# RUN:   | llvm-objdump --mattr=+a,+experimental-zyhybrid -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-zyhybrid,+zalrsc -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid,+zalrsc < %s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+zalrsc -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s

# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+a --verify %s
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+zalrsc --verify %s
# RUN: llvm-mc --triple=riscv32 --mattr=+a,+experimental-zyhybrid --verify %s
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-zyhybrid,+zalrsc --verify %s

lr.d t0, (t1) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK: lr.d t0, (t1)
# CHECK-ASM-SAME: # encoding: [0xaf,0x32,0x03,0x10], inst: LR_D(reg:X5, reg:X6[[Y]])
# CHECK-ASM-EMPTY:

lr.d.aq t1, (t2) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: lr.d.aq t1, (t2)
# CHECK-ASM-SAME: # encoding: [0x2f,0xb3,0x03,0x14], inst: LR_D_AQ(reg:X6, reg:X7[[Y]])
# CHECK-ASM-EMPTY:

lr.d.rl t2, (t3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: lr.d.rl t2, (t3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x33,0x0e,0x12], inst: LR_D_RL(reg:X7, reg:X28[[Y]])
# CHECK-ASM-EMPTY:

lr.d.aqrl t3, (t4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: lr.d.aqrl t3, (t4)
# CHECK-ASM-SAME: # encoding: [0x2f,0xbe,0x0e,0x16], inst: LR_D_AQRL(reg:X28, reg:X29[[Y]])
# CHECK-ASM-EMPTY:

sc.d t6, t5, (t4) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: sc.d t6, t5, (t4)
# CHECK-ASM-SAME: # encoding: [0xaf,0xbf,0xee,0x19], inst: SC_D(reg:X31, reg:X30, reg:X29[[Y]])
# CHECK-ASM-EMPTY:

sc.d.aq t5, t4, (t3) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: sc.d.aq t5, t4, (t3)
# CHECK-ASM-SAME: # encoding: [0x2f,0x3f,0xde,0x1d], inst: SC_D_AQ(reg:X30, reg:X29, reg:X28[[Y]])
# CHECK-ASM-EMPTY:

sc.d.rl t4, t3, (t2) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: sc.d.rl t4, t3, (t2)
# CHECK-ASM-SAME: # encoding: [0xaf,0xbe,0xc3,0x1b], inst: SC_D_RL(reg:X29, reg:X28, reg:X7[[Y]])
# CHECK-ASM-EMPTY:

sc.d.aqrl t3, t2, (t1) # expected-error:1 {{instruction requires the following: RV64I Base Instruction Set}}
# CHECK-NEXT: sc.d.aqrl t3, t2, (t1)
# CHECK-ASM-SAME: # encoding: [0x2f,0x3e,0x73,0x1e], inst: SC_D_AQRL(reg:X28, reg:X7, reg:X6[[Y]])
