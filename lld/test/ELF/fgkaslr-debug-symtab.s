# REQUIRES: x86
# RUN: rm -rf %t && split-file %s %t && cd %t

## Verify DWARF + .symtab file-only FG relocations in .gnu.fgkaslr.rela and
## end-to-end interaction with llvm-objcopy (-S/--strip-all, --only-keep-debug,
## and --strip-symbol).
# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu -g dbg.s -o dbg.o
# RUN: ld.lld -pie -z fgkaslr dbg.o -o dbg.elf

# RUN: llvm-readelf -S -l dbg.elf | FileCheck %s --check-prefix=FULL
# FULL: .gnu.fgkaslr      FGKASLR
# FULL: .gnu.fgkaslr.rela FGKASLR_RELA 0000000000000000 {{[0-9a-f]+}} 0000f0 18
# FULL: GNU_FGKASLR

## --strip-all keeps .gnu.fgkaslr (covered by PT_GNU_FGKASLR) and drops .gnu.fgkaslr.rela.
# RUN: llvm-objcopy --strip-all dbg.elf dbg.stripped
# RUN: llvm-readelf -S -l dbg.stripped | FileCheck %s --check-prefix=STRIP
# STRIP:     .gnu.fgkaslr FGKASLR
# STRIP-NOT: .gnu.fgkaslr.rela
# STRIP:     GNU_FGKASLR

## --only-keep-debug preserves both .gnu.fgkaslr and .gnu.fgkaslr.rela.
# RUN: llvm-objcopy --only-keep-debug dbg.elf dbg.debug
# RUN: llvm-readelf -S dbg.debug | FileCheck %s --check-prefix=DBG
# DBG: .gnu.fgkaslr      FGKASLR
# DBG: .gnu.fgkaslr.rela FGKASLR_RELA

## --strip-symbol rewrites .symtab, shrinks .gnu.fgkaslr.rela by 1 entry (24 bytes),
## and updates sh_link -> .gnu.fgkaslr.
# RUN: llvm-objcopy --strip-symbol=fn_drop dbg.elf dbg.symstrip
# RUN: llvm-readelf -S dbg.symstrip | FileCheck %s --check-prefix=SYMSTRIP
# SYMSTRIP:      {{\[ *}}[[META:[0-9]+]]{{\]}} .gnu.fgkaslr      FGKASLR
# SYMSTRIP-NEXT: {{\[ *}}{{[0-9]+}}{{\]}}      .gnu.fgkaslr.rela FGKASLR_RELA {{[0-9a-f]+}} {{[0-9a-f]+}} 0000d8 18 [[META]] 0 8

#--- dbg.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  call fn_keep
  call fn_drop
  ret

.section .text.keep, "ax", @progbits
.globl fn_keep
.type fn_keep, @function
fn_keep:
  .rept 3000
  nop
  .endr
  ret

.section .text.drop, "ax", @progbits
.globl fn_drop
.type fn_drop, @function
fn_drop:
  .rept 3000
  nop
  .endr
  ret
