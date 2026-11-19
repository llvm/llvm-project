# REQUIRES: aarch64
# RUN: rm -rf %t && split-file %s %t && cd %t

## Test intra-chunk ADRP+ADD relaxation preserved vs cross-chunk ADRP+ADD suppressed,
## intra-chunk must-link CONDBR19/TSTBR14 co-located with 0 FG relocs, and udf #0 trap fill.
# RUN: llvm-mc -filetype=obj -triple=aarch64-unknown-linux-gnu relax.s -o relax.o
# RUN: ld.lld -shared -Bsymbolic --no-apply-dynamic-relocs --pack-dyn-relocs=relr \
# RUN:   -z fgkaslr relax.o -o relax.so
# RUN: llvm-readelf -S -l relax.so | FileCheck %s --check-prefix=SEC
# SEC:      .gnu.fgkaslr      FGKASLR
# SEC-NEXT: .gnu.fgkaslr.rela FGKASLR_RELA
# SEC:      GNU_FGKASLR 0x{{[0-9a-f]+}} 0x0000000000000000 0x0000000000000000 0x{{[0-9a-f]+}} 0x000000 R 0x8

# RUN: llvm-objdump -d relax.so | FileCheck %s --check-prefix=DISASM
# DISASM-LABEL: <fn_a>:
# DISASM-NEXT:    nop
# DISASM-NEXT:    adr x0, 0x{{[0-9a-f]+}} <same_chunk_sym>
# DISASM-NEXT:    adrp x1, 0x{{[0-9a-f]+}} <fn_b>
# DISASM-NEXT:    add x1, x1, #0x0
# DISASM-NEXT:    b.eq 0x{{[0-9a-f]+}} <a_helper>
# DISASM-LABEL: <a_helper>:
# DISASM-NEXT:    tbz w0, #0x0, 0x{{[0-9a-f]+}} <fn_a>

## Test chunk-local ADRP range-extension thunks (>128 MiB) + Cortex-A53 843419 + non-randomized MOVW.
# RUN: llvm-mc -filetype=obj -triple=aarch64-unknown-linux-gnu thunk.s -o thunk.o
# RUN: ld.lld --fix-cortex-a53-843419 -z fgkaslr -T thunk.lds thunk.o -o thunk.elf
# RUN: llvm-objdump -d thunk.elf | FileCheck %s --check-prefix=THUNK
# THUNK-LABEL: <fn_c0>:
# THUNK:         bl {{.*}} <__AArch64ADRPThunk_far_fn>
# THUNK:       <__AArch64ADRPThunk_far_fn>:
# THUNK:       <__CortexA53843419_{{.*}}>:
# THUNK-LABEL: <fn_c1>:
# THUNK:         bl {{.*}} <__AArch64ADRPThunk_far_fn>

## Cross-chunk narrow PC-relative branches (TSTBR14 / CONDBR19) are rejected cleanly.
# RUN: llvm-mc -filetype=obj -triple=aarch64-unknown-linux-gnu short-err.s -o short-err.o
# RUN: not ld.lld -z fgkaslr -T short-err.lds short-err.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-TSTBR
# ERR-TSTBR: error: {{.*}} -z fgkaslr: narrow PC-relative relocation R_AARCH64_TSTBR14 cannot cross chunks

# RUN: llvm-mc -filetype=obj -triple=aarch64-unknown-linux-gnu condbr-err.s -o condbr-err.o
# RUN: not ld.lld -z fgkaslr --fgkaslr-policy=sequential condbr-err.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-CONDBR
# ERR-CONDBR: error: {{.*}} -z fgkaslr: narrow PC-relative relocation R_AARCH64_CONDBR19 cannot cross chunks

## Non-PIC MOVW instruction slices targeting randomized .text are rejected cleanly.
# RUN: llvm-mc -filetype=obj -triple=aarch64-unknown-linux-gnu movw-err.s -o movw-err.o
# RUN: not ld.lld -z fgkaslr movw-err.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-MOVW
# ERR-MOVW: error: {{.*}} -z fgkaslr: MOVW relocation R_AARCH64_MOVW_UABS_G0_NC cannot target randomized .text

#--- relax.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  bl fn_a
  bl fn_b
  ret

.section .text.a, "ax", @progbits
.globl fn_a, same_chunk_sym
.hidden fn_a, same_chunk_sym
.type fn_a, @function
fn_a:
  adrp x0, same_chunk_sym
  add x0, x0, :lo12:same_chunk_sym
  adrp x1, fn_b
  add x1, x1, :lo12:fn_b
  b.eq a_helper
  bl fn_b
  .space 3000, 0
same_chunk_sym:
  ret

.section .text.a_helper, "ax", @progbits
.globl a_helper
.hidden a_helper
.type a_helper, @function
a_helper:
  tbz x0, #0, fn_a
  ret

.section .text.b, "ax", @progbits
.globl fn_b
.hidden fn_b
.type fn_b, @function
fn_b:
  bl fn_a
  .space 3000, 0
  ret

.section .data, "aw", @progbits
.balign 8
.xword fn_a
.xword fn_b

#--- thunk.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  ret

.section .text.c0, "ax", @progbits
.globl fn_c0
.type fn_c0, @function
fn_c0:
  bl far_fn
  movz x3, #:abs_g0_nc:far_fn
  movk x3, #:abs_g1_nc:far_fn
  movk x3, #:abs_g2_nc:far_fn
  movk x3, #:abs_g3:far_fn
  .space 0xff8 - 20, 0
  adrp x0, data_page
  ldr x1, [x2]
  ldr x0, [x0, #8]
  .space 2500, 0
  ret

.section .text.c1, "ax", @progbits
.globl fn_c1
.type fn_c1, @function
fn_c1:
  bl far_fn
  .space 3500, 0
  ret

.section .far.text, "ax", @progbits
.globl far_fn
.type far_fn, @function
far_fn:
  ret

.section .data, "aw", @progbits
.balign 4096
data_page:
  .xword 0, 0

## Sorted __ex_table on AArch64 contains $d mapping symbols at interior entry offsets;
## verify -z fgkaslr ignores AArch64 mapping symbols in interior-symbol checks.
.section __ex_table, "a", @progbits
.balign 4
.globl __ex_start, __ex_end
__ex_start:
  .word fn_c0 - .
  .word fn_c1 - .
$d.inner:
  .word fn_c1 - .
  .word fn_c0 - .
__ex_end:

#--- thunk.lds
SECTIONS {
  . = 0x100000;
  .text : {
    *(.text.entry)
    __fgkaslr_start = .;
    *(.text.c0 .text.c1)
    __fgkaslr_end = .;
  }
  . = 0x10000000;
  .far.text : { *(.far.text) }
  __ex_table : { *(__ex_table) }
  .data : {
    *(.data*)
    . = ALIGN(8);
    __fgkaslr_tables_start = .;
    LONG(0x544b4746) SHORT(1) SHORT(0)
    QUAD(__ex_start) QUAD(__ex_end) QUAD(0)
    LONG(8) SHORT(2) SHORT(0)
    SHORT(0) BYTE(1) BYTE(3)
    SHORT(4) BYTE(1) BYTE(2)
    __fgkaslr_tables_end = .;
  }
}

#--- short-err.s
.section .text.entry, "ax", @progbits
.globl _start, pinned_far
_start:
pinned_far:
  ret

.section .text.s1, "ax", @progbits
.globl s1
s1:
  tbz x0, #0, pinned_far
  .space 3000, 0
  ret

.section .text.s2, "ax", @progbits
.globl s2
s2:
  .space 3000, 0
  ret

#--- short-err.lds
SECTIONS {
  . = 0x100000;
  .text : {
    *(.text.entry)
    __fgkaslr_start = .;
    *(.text.s1 .text.s2)
    __fgkaslr_end = .;
  }
}

#--- condbr-err.s
.section .text.c1, "ax", @progbits
.globl _start
_start:
  .space 3000, 0
  b.eq c2
  ret

.section .text.c2, "ax", @progbits
.globl c2
c2:
  .space 3000, 0
  ret

#--- movw-err.s
.section .text.m1, "ax", @progbits
.globl _start
_start:
  movz x0, #:abs_g0_nc:m2
  .space 3000, 0
  ret

.section .text.m2, "ax", @progbits
.globl m2
m2:
  .space 3000, 0
  ret
