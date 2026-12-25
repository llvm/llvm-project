# REQUIRES: riscv

# RUN: rm -rf %t && split-file %s %t && cd %t

## Without Zcmt in the merged ISA, the option must have no effect, even
## when a jump table would be profitable. Ordinary relaxation still applies.
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax jumps.s -o noattr.o
# RUN: ld.lld noattr.o -o ref
# RUN: ld.lld --fatal-warnings --relax-tbljal noattr.o -o noattr
# RUN: cmp ref noattr

# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax noarch.s -o noarch.o
# RUN: ld.lld noarch.o -o ref
# RUN: ld.lld --fatal-warnings --relax-tbljal noarch.o -o noarch
# RUN: cmp ref noarch

# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+zca,+relax nozcmt.s -o nozcmt.o
# RUN: ld.lld nozcmt.o -o ref
# RUN: ld.lld --fatal-warnings --relax-tbljal nozcmt.o -o nozcmt
# RUN: cmp ref nozcmt

# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+zca,+relax zcmp.s -o zcmp.o
# RUN: ld.lld zcmp.o -o ref
# RUN: ld.lld --fatal-warnings --relax-tbljal=zcmt zcmp.o -o zcmp
# RUN: cmp ref zcmp
# RUN: llvm-objdump -d --no-show-raw-insn -M no-aliases zcmp | FileCheck %s --check-prefix=JAL
# JAL-COUNT-5: jal zero, {{.*}} <callee>

# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax zcd.s -o zcd.o
# RUN: ld.lld zcd.o -o ref
# RUN: ld.lld --fatal-warnings --relax-tbljal zcd.o -o zcd
# RUN: cmp ref zcd

## Only the second object advertises Zcmt. Its Tag_RISCV_arch makes the
## jumps in the first object eligible for relaxation.
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+zca,+zcmt,+relax support.s -o support.o
# RUN: ld.lld --fatal-warnings --relax-tbljal nozcmt.o support.o -o mixed
# RUN: llvm-objdump -d --no-show-raw-insn -M no-aliases mixed | FileCheck %s --check-prefix=JUMP
# RUN: llvm-readelf -S -s mixed | FileCheck %s --check-prefix=HAS-JVT
# RUN: llvm-readelf -A mixed | FileCheck %s --check-prefix=ATTR

## Merging Zcd and Zcmt is an ISA error even without table-jump relaxation.
# RUN: not ld.lld zcd.o support.o -o conflict 2>&1 | FileCheck %s --check-prefix=CONFLICT
# RUN: not ld.lld --relax-tbljal zcd.o support.o -o conflict 2>&1 | FileCheck %s --check-prefix=CONFLICT
# CONFLICT: error: 'zcmt' and 'zcd' extensions are incompatible

## Only the first code range uses the JVT. Preserve its M extension, the
## incompatible Zcd range, the intervening data and the untouched M range.
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax regions.s -o regions.o
# RUN: ld.lld -e _start --relax-tbljal regions.o support.o -o regions
# RUN: llvm-readelf -sW regions | FileCheck %s --check-prefix=REGION-SYM
# RUN: llvm-objdump -d --no-show-raw-insn -M no-aliases regions | FileCheck %s --check-prefix=REGION-DIS

# REGION-SYM:      NOTYPE LOCAL DEFAULT {{[0-9]+}} $xrv64i2p1_m2p0_{{.*}}_zcmt1p0
# REGION-SYM:      NOTYPE LOCAL DEFAULT {{[0-9]+}} $xrv64{{.*}}_zcd1p0{{$}}
# REGION-SYM:      NOTYPE LOCAL DEFAULT {{[0-9]+}} $d{{$}}
# REGION-SYM:      NOTYPE LOCAL DEFAULT {{[0-9]+}} $xrv64i2p1_m2p0_c2p0_zmmul1p0_zca1p0{{$}}
# REGION-DIS-LABEL: <_start>:
# REGION-DIS-COUNT-5: cm.jt
# REGION-DIS-LABEL: <incompatible>:
# REGION-DIS-NEXT: jal zero,
# REGION-DIS-LABEL: <callee>:
# REGION-DIS-NEXT: mul a0, a0, a1

# JUMP-COUNT-5: cm.jt
# HAS-JVT: .riscv.jvt
# HAS-JVT: __jvt_base$
# ATTR: TagName: arch
# ATTR-NEXT: Value:
# ATTR-SAME: zicsr
# ATTR-SAME: zca
# ATTR-SAME: zcmt

#--- jumps.s
.globl _start
_start:
  .rept 5
  tail callee
  .endr
  .space 4096
callee:
  ret

#--- noarch.s
.attribute stack_align, 16
## With no ISA attribute, the linker must leave this definition alone.
.globl __jvt_base$
__jvt_base$:
.include "jumps.s"

#--- nozcmt.s
.attribute arch, "rv64i2p1_zicsr2p0_zca1p0"
.include "jumps.s"

#--- zcmp.s
.attribute arch, "rv32ima_zca_zcb_zcmp"
.include "jumps.s"

#--- zcd.s
.attribute arch, "rv64i2p1_zicsr2p0_zca1p0_zcd1p0"
.include "jumps.s"

#--- support.s
.attribute arch, "rv64i2p1_zicsr2p0_zca1p0_zcmt1p0"
  ret

#--- regions.s
.option arch, +m
.globl _start
_start:
  .rept 5
  tail callee
  .endr
.option push
.option arch, +d
incompatible:
  tail callee
.option pop
  .space 4096
callee:
  mul a0, a0, a1
  ret
