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
# RUN: llvm-mc %s --triple=riscv32 --mattr=+experimental-y,+zalrsc -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-y,+zalrsc -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY=_Y %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y,+zalrsc < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+zalrsc -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y,+zalrsc < %s \
# RUN:   | llvm-objdump --mattr=+experimental-y,+zalrsc -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc %s --triple=riscv32 --mattr=+experimental-zyhybrid,+zalrsc -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc %s --triple=riscv64 --mattr=+experimental-zyhybrid,+zalrsc -M no-aliases --show-encoding --show-inst=compact \
# RUN:   | FileCheck --check-prefixes=CHECK-ASM,CHECK -DY= %s
# RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-zyhybrid,+zalrsc < %s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+zalrsc -M no-aliases -d -r - \
# RUN:   | FileCheck --check-prefix=CHECK %s
# RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-zyhybrid,+zalrsc < %s \
# RUN:   | llvm-objdump --mattr=+experimental-zyhybrid,+zalrsc -M no-aliases -d -r - \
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

lr.w t0, (t1)
# CHECK: lr.w t0, (t1)
# CHECK-ASM-SAME: # encoding: [0xaf,0x22,0x03,0x10], inst: LR_W(reg:X5, reg:X6[[Y]])
# CHECK-ASM-EMPTY:

lr.w.aq t1, (t2)
# CHECK-NEXT: lr.w.aq t1, (t2)
# CHECK-ASM-SAME: # encoding: [0x2f,0xa3,0x03,0x14], inst: LR_W_AQ(reg:X6, reg:X7[[Y]])
# CHECK-ASM-EMPTY:

lr.w.rl t2, (t3)
# CHECK-NEXT: lr.w.rl t2, (t3)
# CHECK-ASM-SAME: # encoding: [0xaf,0x23,0x0e,0x12], inst: LR_W_RL(reg:X7, reg:X28[[Y]])
# CHECK-ASM-EMPTY:

lr.w.aqrl t3, (t4)
# CHECK-NEXT: lr.w.aqrl t3, (t4)
# CHECK-ASM-SAME: # encoding: [0x2f,0xae,0x0e,0x16], inst: LR_W_AQRL(reg:X28, reg:X29[[Y]])
# CHECK-ASM-EMPTY:

sc.w t6, t5, (t4)
# CHECK-NEXT: sc.w t6, t5, (t4)
# CHECK-ASM-SAME: # encoding: [0xaf,0xaf,0xee,0x19], inst: SC_W(reg:X31, reg:X30, reg:X29[[Y]])
# CHECK-ASM-EMPTY:

sc.w.aq t5, t4, (t3)
# CHECK-NEXT: sc.w.aq t5, t4, (t3)
# CHECK-ASM-SAME: # encoding: [0x2f,0x2f,0xde,0x1d], inst: SC_W_AQ(reg:X30, reg:X29, reg:X28[[Y]])
# CHECK-ASM-EMPTY:

sc.w.rl t4, t3, (t2)
# CHECK-NEXT: sc.w.rl t4, t3, (t2)
# CHECK-ASM-SAME: # encoding: [0xaf,0xae,0xc3,0x1b], inst: SC_W_RL(reg:X29, reg:X28, reg:X7[[Y]])
# CHECK-ASM-EMPTY:

sc.w.aqrl t3, t2, (t1)
# CHECK-NEXT: sc.w.aqrl t3, t2, (t1)
# CHECK-ASM-SAME: # encoding: [0x2f,0x2e,0x73,0x1e], inst: SC_W_AQRL(reg:X28, reg:X7, reg:X6[[Y]])
# CHECK-ASM-EMPTY:

lr.y t0, (t1)
# CHECK-NEXT: lr.y t0, (t1)
# CHECK-ASM-SAME: # encoding: [0xfb,0x32,0x03,0x10], inst: LR_Y(reg:X5_Y, reg:X6[[Y]])
# CHECK-ASM-EMPTY:

lr.y.aq t1, 0(t2)
# CHECK-NEXT: lr.y.aq t1, (t2)
# CHECK-ASM-SAME: # encoding: [0x7b,0xb3,0x03,0x14], inst: LR_Y_AQ(reg:X6_Y, reg:X7[[Y]])
# CHECK-ASM-EMPTY:

lr.y.rl t2, (t3)
# CHECK-NEXT: lr.y.rl t2, (t3)
# CHECK-ASM-SAME: # encoding: [0xfb,0x33,0x0e,0x12], inst: LR_Y_RL(reg:X7_Y, reg:X28[[Y]])
# CHECK-ASM-EMPTY:

lr.y.aqrl t3, 0(t4)
# CHECK-NEXT: lr.y.aqrl t3, (t4)
# CHECK-ASM-SAME: # encoding: [0x7b,0xbe,0x0e,0x16], inst: LR_Y_AQRL(reg:X28_Y, reg:X29[[Y]])
# CHECK-ASM-EMPTY:

sc.y t6, t5, (t4)
# CHECK-NEXT: sc.y t6, t5, (t4)
# CHECK-ASM-SAME: # encoding: [0xfb,0xbf,0xee,0x19], inst: SC_Y(reg:X31, reg:X30_Y, reg:X29[[Y]])
# CHECK-ASM-EMPTY:

sc.y.aq t5, t4, 0(t3)
# CHECK-NEXT: sc.y.aq t5, t4, (t3)
# CHECK-ASM-SAME: # encoding: [0x7b,0x3f,0xde,0x1d], inst: SC_Y_AQ(reg:X30, reg:X29_Y, reg:X28[[Y]])
# CHECK-ASM-EMPTY:

sc.y.rl t4, t3, (t2)
# CHECK-NEXT: sc.y.rl t4, t3, (t2)
# CHECK-ASM-SAME: # encoding: [0xfb,0xbe,0xc3,0x1b], inst: SC_Y_RL(reg:X29, reg:X28_Y, reg:X7[[Y]])
# CHECK-ASM-EMPTY:

sc.y.aqrl t3, t2, 0(t1)
# CHECK-NEXT: sc.y.aqrl t3, t2, (t1)
# CHECK-ASM-SAME: # encoding: [0x7b,0x3e,0x73,0x1e], inst: SC_Y_AQRL(reg:X28, reg:X7_Y, reg:X6[[Y]])
