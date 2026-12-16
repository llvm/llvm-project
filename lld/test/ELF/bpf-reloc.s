# REQUIRES: bpf
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=bpfel a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=bpfel b.s -o b.o
# RUN: llvm-mc -filetype=obj -triple=bpfeb a.s -o a.be.o
# RUN: llvm-mc -filetype=obj -triple=bpfeb b.s -o b.be.o

## BPF output is only supported with -r, as libbpf only loads relocatable
## objects.
# RUN: not ld.lld a.o b.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not ld.lld -shared a.o b.o -o /dev/null 2>&1 | \
# RUN:   FileCheck %s --check-prefix=ERR
# ERR: error: BPF output is only supported with -r

## The implicit addends of relocations referencing section symbols are adjusted
## by the offset of the input section in the output section. b.o precedes a.o,
## so .text, sec1, .data and nonalloc of a.o are shifted by 0x10, 8, 8 and 4
## bytes, respectively. nonalloc is a non-SHF_ALLOC section (like .BTF.ext and
## .debug_*), whose relocations are processed by relocateNonAlloc.
# RUN: ld.lld -r b.o a.o -o r.o
# RUN: llvm-objdump -dr -s --no-show-raw-insn --no-print-imm-hex r.o | \
# RUN:   FileCheck %s --check-prefixes=CHECK,LE
# RUN: ld.lld -r b.be.o a.be.o -o r.be.o
# RUN: llvm-objdump -dr -s --no-show-raw-insn --no-print-imm-hex r.be.o | \
# RUN:   FileCheck %s --check-prefixes=CHECK,BE

## R_BPF_64_ABS64: foo, sv (.data+4)
## R_BPF_64_ABS32: foo, foo+8
## R_BPF_64_NODYLD32: sv (.data+4), gv
# LE:      Contents of section .data:
# LE-NEXT: 0000 00000000 00000000 01000000 02000000
# LE-NEXT: 0010 00000000 00000000 0c000000 00000000
# LE-NEXT: 0020 00000000 08000000 0c000000 00000000
## R_BPF_64_NODYLD32: .Ltmp0 (sec1+8 in a.o, sec1+16 in the output)
## R_BPF_64_ABS32: foo
# LE:      Contents of section nonalloc:
# LE-NEXT: 0000 00000000 10000000 00000000

# BE:      Contents of section .data:
# BE-NEXT: 0000 00000000 00000000 00000001 00000002
# BE-NEXT: 0010 00000000 00000000 00000000 0000000c
# BE-NEXT: 0020 00000000 00000008 0000000c 00000000
# BE:      Contents of section nonalloc:
# BE-NEXT: 0000 00000000 00000010 00000000

## R_BPF_64_32: the implicit addend is (imm + 1) * 8.
## R_BPF_64_64: the low and high 32 bits of the implicit addend are in the two
## imm fields.
# CHECK:      <_start>:
# CHECK-NEXT:  2: call -1
# CHECK-NEXT:     R_BPF_64_32 foo
# CHECK-NEXT:  3: call 0
# CHECK-NEXT:     R_BPF_64_32 sec1
# CHECK-NEXT:  4: call 1
# CHECK-NEXT:     R_BPF_64_32 sec1
# CHECK-NEXT:  5: r1 = 0 ll
# CHECK-NEXT:     R_BPF_64_64 gv
# CHECK-NEXT:  7: r2 = 12 ll
# CHECK-NEXT:     R_BPF_64_64 .data
# CHECK-NEXT:  9: r3 = 0 ll
# CHECK-NEXT:     R_BPF_64_64 far

#--- a.s
  .text
  .globl _start
_start:
  call foo
  call lfunc0
  call lfunc1
  r1 = gv ll
  r2 = sv ll
  r3 = far ll
  exit

  .section sec1,"ax",@progbits
lfunc0:
  exit
lfunc1:
.Ltmp0:
  exit

  .data
  .globl gv
gv:
  .long 1
sv:
  .long 2
  .quad foo
  .quad sv
  .long foo
  .long foo+8
  .long sv
  .long gv

  .section nonalloc,"",@progbits
  .long .Ltmp0
  .long foo

#--- b.s
  .text
  .globl foo
foo:
  exit
  exit

  .section sec1,"ax",@progbits
  exit

  .data
  .quad 0

  .section nonalloc,"",@progbits
  .long 0
