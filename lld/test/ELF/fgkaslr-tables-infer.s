# REQUIRES: x86, aarch64, riscv
## -z fgkaslr infers table descriptors (design §7.8) from sh_entsize and the
## relocations in each record; SHF_LINK_ORDER tables become sorted tables keyed
## by the field at record offset 0. The descriptor count is at .gnu.fgkaslr+0x30.

# RUN: rm -rf %t && split-file %s %t && cd %t

## A sorted (link-order) and an unsorted (entsize-only) table are inferred; a
## table that only refers to pinned code (.pinned) needs no descriptor.
# RUN: llvm-mc -filetype=obj -triple=x86_64 infer.s -o infer.o
# RUN: ld.lld -pie -z fgkaslr -T lds infer.o -o infer
# RUN: llvm-readelf -x .gnu.fgkaslr infer | FileCheck %s --check-prefix=TWO
# TWO: 0x00000030 02000000

## The text is laid out as f3, f2, f1, and the records (tagged with their
## function) are emitted for f1, f2, f3: the linker sorted __ex_table by
## linked-to section.
# RUN: llvm-objdump -s -j __ex_table infer | FileCheck %s --check-prefix=SORTED
# SORTED:      Contents of section __ex_table:
# SORTED-NEXT: {{[0-9a-f]+}} {{[0-9a-f]+}} {{[0-9a-f]+}} 03000000 00000000
# SORTED-NEXT: {{[0-9a-f]+}} {{[0-9a-f]+}} {{[0-9a-f]+}} 02000000 00000000
# SORTED-NEXT: {{[0-9a-f]+}} {{[0-9a-f]+}} {{[0-9a-f]+}} 01000000 00000000

## Without sh_entsize, both tables are left to per-relocation FG relocations.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym NOENTSIZE=1 infer.s -o noent.o
# RUN: ld.lld -pie -z fgkaslr -T lds noent.o -o noent
# RUN: llvm-readelf -x .gnu.fgkaslr noent | FileCheck %s --check-prefix=ZERO
# ZERO: 0x00000030 00000000

## An entsize table whose field is not 32-bit place-relative is left to FG
## relocations; the link-order table is still inferred.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym ABS=1 infer.s -o abs.o
# RUN: ld.lld -pie -z notext -z fgkaslr -T lds abs.o -o abs
# RUN: llvm-readelf -x .gnu.fgkaslr abs | FileCheck %s --check-prefix=ONE
# ONE: 0x00000030 01000000

## A link-order record whose key lies in another chunk than its linked-to
## section, or that lacks the key relocation, cannot be described.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym BADKEY=1 infer.s -o badkey.o
# RUN: not ld.lld -pie -z fgkaslr -T lds badkey.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-KEY
# ERR-KEY: error: -z fgkaslr: cannot describe SHF_LINK_ORDER table badkey.o:(__ex_table): key at 0x{{[0-9a-f]+}} is not in the chunk of its linked-to section
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym NOKEY=1 infer.s -o nokey.o
# RUN: not ld.lld -pie -z fgkaslr -T lds nokey.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-NOKEY
# ERR-NOKEY: error: -z fgkaslr: cannot describe SHF_LINK_ORDER table nokey.o:(__ex_table): field at record offset 0 is not relocated in every record

## An explicit descriptor takes precedence over inference for the same range.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym EXPLICIT=1 infer.s -o explicit.o
# RUN: ld.lld -pie -z notext -z fgkaslr -T lds explicit.o -o explicit
# RUN: llvm-readelf -x .gnu.fgkaslr explicit | FileCheck %s --check-prefix=TWO

## AArch64 PREL32 and RISC-V `.4byte sym - .` fields are inferred too.
# RUN: llvm-mc -filetype=obj -triple=aarch64 arch.s -o a64.o
# RUN: ld.lld -pie -z fgkaslr -T lds a64.o -o a64
# RUN: llvm-readelf -x .gnu.fgkaslr a64 | FileCheck %s --check-prefix=TWO
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+relax arch.s -o rv.o
# RUN: ld.lld -pie -z fgkaslr -T lds rv.o -o rv
# RUN: llvm-readelf -x .gnu.fgkaslr rv | FileCheck %s --check-prefix=TWO

#--- lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.entry) __fgkaslr_start = .; *(.text.*) __fgkaslr_end = .; }
  . = ALIGN(0x1000);
  __ex_table : { *(__ex_table) }
  .sites : { __start_sites = .; *(.sites) __stop_sites = .; }
  .pinned : { *(.pinned) }
  .init.data : {
    . = ALIGN(8);
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
    __fgkaslr_tables_end = .;
  }
}

#--- infer.s
## extable insn, fixup, link, tag: a 16-byte record {insn - ., fixup - ., tag, 0}
## linked to `link` (the section of its key).
.macro extable insn, fixup, link, tag
.ifdef NOENTSIZE
  .pushsection __ex_table, "a"
.else
  .pushsection __ex_table, "ao", @progbits, 16, \link
.endif
.ifdef NOKEY
  .ifc \tag, 2
  .long 0
  .else
  .long \insn - .
  .endif
.else
  .long \insn - .
.endif
  .long \fixup - ., \tag, 0
  .popsection
.endm

.section .text.entry, "ax", @progbits
.globl _start
_start:
  ret

## Separate chunks: each function is larger than half a granule.
.irp n, 3, 2, 1
.section .text.f\n, "ax", @progbits
f\n:
.Lf\n\()_insn:
  nop
.Lf\n\()_fixup:
  ret
  .space 3000, 0xcc
.endr

.irp n, 1, 2, 3
.section .text.f\n, "ax", @progbits
.ifdef BADKEY
  .ifc \n, 2
  extable .Lf3_insn, .Lf2_fixup, .Lf2_insn, \n
  .else
  extable .Lf\n\()_insn, .Lf\n\()_fixup, .Lf\n\()_insn, \n
  .endif
.else
  extable .Lf\n\()_insn, .Lf\n\()_fixup, .Lf\n\()_insn, \n
.endif
.endr

.ifdef ABS
.section .sites, "aM", @progbits, 8
.irp n, 1, 2, 3
  .quad .Lf\n\()_insn
.endr
.else
.ifdef NOENTSIZE
.section .sites, "a", @progbits
.else
.section .sites, "aM", @progbits, 4
.endif
.irp n, 1, 2, 3
  .long .Lf\n\()_insn - .
.endr
.endif

.section .pinned, "ao", @progbits, 4, _start
  .long _start - .

.ifdef EXPLICIT
.section .init.rodata.fgkaslr, "a", @progbits
.balign 8
  .4byte 0x544b4746        # FGKT
  .2byte 1, 0
  .8byte __start_sites, __stop_sites, 0
  .4byte 4
  .2byte 1, 0
  .2byte 0
  .byte 1, 2               # REL32, BYADDR
  .4byte 0
.endif

#--- arch.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  nop

.irp n, 2, 1
.section .text.f\n, "ax", @progbits
.Lf\n\()_insn:
  nop
  .space 3000, 0
  .pushsection __ex_table, "ao", @progbits, 12, .Lf\n\()_insn
  .4byte .Lf\n\()_insn - .
  .4byte .Lf\n\()_insn - .
  .4byte \n
  .popsection
.endr

.section .sites, "aM", @progbits, 4
  .4byte .Lf1_insn - .
  .4byte .Lf2_insn - .
