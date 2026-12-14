# REQUIRES: riscv

# RV32 with the C extension.
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+c,+relax %s -o %t.rv32.o
# RUN: ld.lld %t.rv32.o --defsym=pos=0x1f000 --defsym=neg=0xfffe0000 --defsym=zero=0x100 --defsym=out=0x20000 --defsym=negout=0xfffdf000 -o %t.rv32 -e 0x0
# RUN: llvm-objdump -d -M no-aliases --mattr=+c --no-show-raw-insn %t.rv32 | FileCheck %s --check-prefix=COMPRESSED-LUI

# Relaxation disabled or no compressed extension: keep all instructions as lui.
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+c,-relax %s -o %t.rv32.o
# RUN: ld.lld %t.rv32.o --defsym=pos=0x1f000 --defsym=neg=0xfffe0000 --defsym=zero=0x100 --defsym=out=0x20000 --defsym=negout=0xfffdf000 -o %t.rv32 -e 0x0
# RUN: llvm-objdump -d -M no-aliases --mattr=+c --no-show-raw-insn %t.rv32 | FileCheck %s --check-prefix=NO-RELAX-LUI

# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+relax %s -o %t.rv32.o
# RUN: ld.lld %t.rv32.o --defsym=pos=0x1f000 --defsym=neg=0xfffe0000 --defsym=zero=0x100 --defsym=out=0x20000 --defsym=negout=0xfffdf000 -o %t.rv32 -e 0x0
# RUN: llvm-objdump -d -M no-aliases --no-show-raw-insn %t.rv32 | FileCheck %s --check-prefix=RELAXED-LUI

# RV64
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax %s -o %t.rv64.o
# RUN: ld.lld %t.rv64.o --defsym=pos=0x1f000 --defsym=neg=0xfffffffffffe0000 --defsym=zero=0x100 --defsym=out=0x20000 --defsym=negout=0xfffffffffffdf000 -o %t.rv64 -e 0x0
# RUN: llvm-objdump -d -M no-aliases --mattr=+c --no-show-raw-insn %t.rv64 | FileCheck %s --check-prefix=COMPRESSED-LUI

# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,-relax %s -o %t.rv64.o
# RUN: ld.lld %t.rv64.o --defsym=pos=0x1f000 --defsym=neg=0xfffffffffffe0000 --defsym=zero=0x100 --defsym=out=0x20000 --defsym=negout=0xfffffffffffdf000 -o %t.rv64 -e 0x0
# RUN: llvm-objdump -d -M no-aliases --mattr=+c --no-show-raw-insn %t.rv64 | FileCheck %s --check-prefix=NO-RELAX-LUI

# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+relax %s -o %t.rv64.o
# RUN: ld.lld %t.rv64.o --defsym=pos=0x1f000 --defsym=neg=0xfffffffffffe0000 --defsym=zero=0x100 --defsym=out=0x20000 --defsym=negout=0xfffffffffffdf000 -o %t.rv64 -e 0x0
# RUN: llvm-objdump -d -M no-aliases --no-show-raw-insn %t.rv64 | FileCheck %s --check-prefix=RELAXED-LUI

.text
.globl _start
_start:
    lui x5, %hi(pos)
    lui x6, %hi(neg)
    lui x7, %hi(zero)
    lui x8, %hi(out)
    lui x9, %hi(negout)
    lui x0, %hi(pos)
    lui x2, %hi(pos)

# c.lui accepts signed six-bit immediates except zero: [-32, -1] and [1, 31].
# These instructions test both endpoints, zero, both out-of-range neighbors,
# and the two reserved destination registers (x0 and x2).
# COMPRESSED-LUI: <_start>:
# COMPRESSED-LUI-NEXT: {{[[:space:]]c\.lui[[:space:]]}}t0
# COMPRESSED-LUI-NEXT: {{[[:space:]]c\.lui[[:space:]]}}t1
# COMPRESSED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}s0
# COMPRESSED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}s1
# COMPRESSED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}zero
# COMPRESSED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}sp

# RELAXED-LUI: <_start>:
# RELAXED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}t0
# RELAXED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}t1
# RELAXED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}s0
# RELAXED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}s1
# RELAXED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}zero
# RELAXED-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}sp

# NO-RELAX-LUI: <_start>:
# NO-RELAX-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}t0
# NO-RELAX-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}t1
# NO-RELAX-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}t2
# NO-RELAX-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}s0
# NO-RELAX-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}s1
# NO-RELAX-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}zero
# NO-RELAX-LUI-NEXT: {{[[:space:]]lui[[:space:]]}}sp
