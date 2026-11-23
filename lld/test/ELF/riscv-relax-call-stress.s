# REQUIRES: riscv
# RUN: rm -rf %t && split-file %s %t && cd %t

## The 'a' regression test led to oscillation between two states ("address assignment did not converge" error).
## First jump (~2^11 bytes away): alternated between 4 and 8 bytes.
## Second jump (~2^20 bytes away): alternated between 2 and 8 bytes.

# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax a.s -o a.o
# RUN: ld.lld -T lds a.o -o out
# RUN: llvm-objdump -td --no-show-raw-insn -M no-aliases out | FileCheck %s

# CHECK-LABEL: <_start>:
# CHECK-NEXT:                  jal     zero, {{.*}} <low>
# CHECK-EMPTY:
# CHECK-NEXT:  <jump_high>:
# CHECK-NEXT:      1004:       auipc   t0, 0x100
# CHECK-NEXT:                  jalr    zero, -0x2(t0) <high>
# CHECK-NEXT:                  ...
# CHECK:       <low>:
# CHECK:           1802:       c.jr    ra

# CHECK:       <high>:
# CHECK-NEXT:    101002:       jal     ra, 0x1004 <jump_high>
# CHECK-NEXT:                  auipc   ra, 0xfff00
# CHECK-NEXT:                  jalr    ra, -0x2(ra) <jump_high>

## The 'b' regression test exhibited collateral relaxation of 'jump near' and
## unrelaxation of 'jump _start' during the fifth relaxation pass caused by the
## unrelaxation and relaxation, respectively, of relocations processed earlier
## during that pass.

# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+c,+relax b.s -o b.o
# RUN: ld.lld -T b.lds --relax-gp b.o -o b
# RUN: llvm-objdump -td --no-show-raw-insn -M no-aliases b | FileCheck %s --check-prefix=CHECK-B

# CHECK-B:       0000000000101000 g       *ABS*  0000000000000000 __global_pointer$
# CHECK-B-LABEL: <chain>:
# CHECK-B-NEXT:    101002:       c.j     0x1017fe <far>
# CHECK-B-NEXT:    101004:       c.j     0x1017fe <far>
# CHECK-B-NEXT:    101006:       c.j     0x1017fe <far>
# CHECK-B-NEXT:    101008:       c.j     0x1017fe <far>
# CHECK-B-NEXT:                  ...
# CHECK-B-EMPTY:
# CHECK-B-NEXT:  <far>:
# CHECK-B-NEXT:    1017fe:       c.jr    ra

# CHECK-B-LABEL: <_start>:
# CHECK-B-NEXT:    201800:       auipc   t0, 0xfff00
# CHECK-B-NEXT:    201804:       jalr    zero, -0x2(t0) <far>
# CHECK-B-NEXT:    201808:       jal     zero, 0x202008 <near>
# CHECK-B-NEXT:                  ...
# CHECK-B-EMPTY:
# CHECK-B-NEXT:  <near>:
# CHECK-B-NEXT:    202008:       addi    a0, gp, 0x7fe
# CHECK-B-NEXT:    20200c:       jal     zero, 0x201800 <_start>

#--- a.s
## At the beginning of state1, low-_start = 0x800-2, reachable by a c.j.
## This increases high-jump_high from 0x100000-2 to 0x100000, unreachable by a jal.
## In the next iteration, low-_start increases to 0x800, unreachable by a c.j.
.global _start
_start:
  jump low, t0    # state0: 4 bytes; state1: 2 bytes
jump_high:
  jump high, t0   # state0: 4 bytes; state1: 8 bytes

  .space 0x800-10
low:
  ret

.section .high,"ax",@progbits
  nop
high:
  call jump_high
  call jump_high

#--- lds
SECTIONS {
  .text 0x1000 : { *(.text) }
  .high 0x101000 : { *(.high) }
}

#--- b.s
## Each tail call to 'far' falls within c.j range over successive relaxation
## passes, dragging 'far' closer pass by pass. Eventually, at the beginning of
## the fifth relaxation pass:
## (1) 'far' is no longer in jal range for 'jump far', so the latter grows back
## to auipc+jalr. That pushes the following 'jump near' into c.j range of 'near'
## but that jump shall not shrink further on this pass. It must remain a jal.
## (2) 'far' is now within GP range, so GP relaxation removes the lui in 'near'.
## That drags the following 'jump _start' closer to '_start', but it remains in
## jal range so it shall not grow back to auipc+jalr.
.section .chain,"ax",@progbits
chain:
  tail far
  tail far
  tail far
  tail far
  .space 2036

.section .far,"ax",@progbits
far:
  ret

.text
.global _start
_start:
  jump far, t0
  jump near, t0
  .space 2044

.section .text.near,"ax",@progbits
near:
  lui a0, %hi(far)
  addi a0, a0, %lo(far)
  jump _start, t0

#--- b.lds
SECTIONS {
  __global_pointer$ = 0x101000;
  .far 0x101002 : { *(.chain) *(.far) }
  .text 0x201800 : { *(.text) *(.text.near) }
}
