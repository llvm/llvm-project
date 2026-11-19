# REQUIRES: x86
# RUN: rm -rf %t && split-file %s %t && cd %t

## Verify that under -z fgkaslr, SHT_RELR splits groups at chunk boundaries
## (including rand_start and rand_end) rather than folding cross-chunk words
## into one bitmap, and emits FGK_ABS64 fixups on RELR address words in chunks.
# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu relr.s -o relr.o
# RUN: ld.lld -pie -z notext --pack-dyn-relocs=relr -T relr.lds relr.o -o out.plain
# RUN: ld.lld -pie -z notext --pack-dyn-relocs=relr -z fgkaslr -T relr.lds relr.o -o out.fgk

## Check raw 64-bit words in .relr.dyn:
## Chunk 0 [0x101000, 0x102000) places two pointers at 0x101fd0, 0x101fd8,
## only 6 words before Chunk 1 [0x102000, 0x103000) which places two pointers
## at 0x102000, 0x102008 and one at 0x102fd8, 5 words before pinned tail's
## pointer at 0x103000. Without per-chunk RELR splitting, 0x102000/0x102008 and
## 0x103000 would fold into the preceding chunk's odd bitmap word; under
## -z fgkaslr, each chunk boundary starts a fresh even address word (6 words = 48B).
# RUN: llvm-readelf -S -x .relr.dyn out.fgk | FileCheck %s
# CHECK: .relr.dyn RELR 0000000000104000 {{[0-9a-f]+}} 000030 08 A 0 0 8
# CHECK: Hex dump of section '.relr.dyn':
# CHECK-NEXT: 0x00104000 d01f1000 00000000 03000000 00000000
# CHECK-NEXT: 0x00104010 00201000 00000000 03000000 00000000
# CHECK-NEXT: 0x00104020 d82f1000 00000000 00301000 00000000

#--- relr.s
.section .text.head, "ax", @progbits
.globl _start
_start:
  ret

.section .text.c0, "ax", @progbits
.balign 8
  .rept 4048
  nop
  .endr
.globl c0_tbl
c0_tbl:
  .quad _start
  .quad _start

.section .text.c1, "ax", @progbits
.balign 8
.globl c1_tbl
c1_tbl:
  .quad _start
  .quad _start
  .rept 4040
  nop
  .endr
  .quad _start

.section .sched.text, "ax", @progbits
.balign 8
.globl tail_tbl
tail_tbl:
  .quad _start
  ret

#--- relr.lds
SECTIONS {
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text.c0 .text.c1)
    __fgkaslr_end = .;
    *(.sched.text)
  }
  . = 0x104000;
  .relr.dyn : { *(.relr.dyn) }
  .dynamic : { *(.dynamic) }
  /DISCARD/ : { *(.relr.auth.dyn) }
}
