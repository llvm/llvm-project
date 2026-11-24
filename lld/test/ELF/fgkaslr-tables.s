# REQUIRES: x86
# RUN: rm -rf %t && split-file %s %t && cd %t

## Test [__fgkaslr_tables_start, __fgkaslr_tables_end) in .init.data (SHF_ALLOC):
##   - .init.rodata.fgkaslr "aw" input sections (as emitted by C static const struct
##     initializers with pointer fields under -fpie) with inter-section alignment
##     zero padding
##   - linker-script BYTE/SHORT/LONG/QUAD commands inside the bracketed range
##   - automatic .eh_frame_hdr descriptor, start == end skipping, and PHDRS
##     PT_GNU_FGKASLR keyword parsing
##   - both default RELA (--no-apply-dynamic-relocs) and RELR (--pack-dyn-relocs=relr)
# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu tables.s -o tables.o
# RUN: ld.lld -pie --eh-frame-hdr --orphan-handling=error -z fgkaslr -T tables.lds tables.o -o tables-rela.elf
# RUN: llvm-readelf -S -l -x .gnu.fgkaslr tables-rela.elf | FileCheck %s --check-prefix=OK
# RUN: ld.lld -pie --pack-dyn-relocs=relr --eh-frame-hdr --orphan-handling=error -z fgkaslr -T tables-relr.lds tables.o -o tables-relr.elf
# RUN: llvm-readelf -S -l -x .gnu.fgkaslr tables-relr.elf | FileCheck %s --check-prefix=OK
# OK: .gnu.fgkaslr FGKASLR
# OK: GNU_FGKASLR 0x{{[0-9a-f]+}} 0x0000000000000000 0x0000000000000000 0x{{[0-9a-f]+}} 0x000000 R 0x8
# OK: 0x00000030 04000000

## Test KEEP(*(.init.rodata.fgkaslr)) under --gc-sections, and read-only "a"
## .init.rodata.fgkaslr sections under -shared -z notext (matching -fno-pie builds).
# RUN: ld.lld -pie --gc-sections --eh-frame-hdr --orphan-handling=error -z fgkaslr -T gc.lds tables.o -o gc.elf
# RUN: llvm-readelf -x .gnu.fgkaslr gc.elf | FileCheck %s --check-prefix=GC
# GC: 0x00000030 03000000

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu ro-tables.s -o ro-tables.o
# RUN: ld.lld -shared -Bsymbolic -z notext -z fgkaslr -T gc.lds ro-tables.o -o ro-tables.elf
# RUN: llvm-readelf -x .gnu.fgkaslr ro-tables.elf | FileCheck %s --check-prefix=RO
# RO: 0x00000030 01000000

## Empty [__fgkaslr_tables_start, __fgkaslr_tables_end) (0 user records) still
## synthesizes .eh_frame_hdr cleanly.
# RUN: ld.lld -pie --eh-frame-hdr -z fgkaslr -T empty-range.lds ro-tables.o -o empty-range.elf
# RUN: llvm-readelf -x .gnu.fgkaslr empty-range.elf | FileCheck %s --check-prefix=EMPTY
# EMPTY: 0x00000030 01000000

## Error cases: mismatched boundary symbol, range inside randomized .text,
## bad magic, sub-8-byte truncated trailing bytes, interior symbol in sorted table,
## base inside randomized region, dynamic relocation overlapping a declared table.
# RUN: not ld.lld -pie -z fgkaslr -T one-sym.lds tables.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-MISMATCH
# ERR-MISMATCH: error: -z fgkaslr: __fgkaslr_tables_start and __fgkaslr_tables_end must both be defined

# RUN: not ld.lld -pie -z fgkaslr -T nobits.lds tables.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-NOBITS
# ERR-NOBITS: error: -z fgkaslr: [__fgkaslr_tables_start, __fgkaslr_tables_end) must lie within one non-randomized SHF_ALLOC PROGBITS output section

# RUN: not ld.lld -pie -z fgkaslr -T bad-magic.lds tables.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-MAGIC
# ERR-MAGIC: error: -z fgkaslr: invalid FG-KASLR table descriptor header

# RUN: not ld.lld -pie -z fgkaslr -T trunc-pad.lds tables.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-TRUNC
# ERR-TRUNC: error: -z fgkaslr: truncated FG-KASLR table descriptor record

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu interior-sym.s -o interior-sym.o
# RUN: not ld.lld -pie -z fgkaslr -T interior-sym.lds interior-sym.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-SYM
# ERR-SYM: error: -z fgkaslr: symbol 'interior_label' {{.*}} is defined inside a sorted table

# RUN: not ld.lld -pie -z fgkaslr -T bad-base.lds tables.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-BASE
# ERR-BASE: error: -z fgkaslr: table descriptor base {{.*}} lies inside the randomized region

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux-gnu dyn-overlap.s -o dyn-overlap.o
# RUN: not ld.lld -pie --pack-dyn-relocs=relr -z fgkaslr -T dyn-overlap.lds dyn-overlap.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-DYN
# ERR-DYN: error: -z fgkaslr: dynamic relocation at {{.*}} overlaps a declared FG-KASLR table

#--- tables.s
.section .text.head, "ax", @progbits
.globl _start
.type _start, @function
_start:
  .cfi_startproc
  call fn1
  call fn2
  leaq __ex_start(%rip), %rax
  leaq __uleb_start(%rip), %rax
  leaq __samp_start(%rip), %rax
  leaq __remap_start(%rip), %rax
  leaq __site_start(%rip), %rax
  leaq __site2_start(%rip), %rax
  ret
  .cfi_endproc

.section .text.1, "ax", @progbits
.globl fn1
.type fn1, @function
fn1:
  .cfi_startproc
  .rept 3000
  nop
  .endr
  ret
  .cfi_endproc

.section .text.2, "ax", @progbits
.globl fn2
.type fn2, @function
fn2:
  .cfi_startproc
  .rept 3000
  nop
  .endr
  ret
  .cfi_endproc

.section .rodata.extab, "a", @progbits
.balign 4
.globl __ex_start, __ex_end
__ex_start:
  .long fn1 - .
  .long fn2 - .
  .long fn2 - .
  .long fn1 - .
__ex_end:

.section .rodata.uleb, "a", @progbits
.globl __uleb_start, __uleb_end
__uleb_start:
  .byte 2, 0xaa, 0xbb
  .byte 1, 0xcc
__uleb_end:

.section .rodata.sampled, "a", @progbits
.balign 4
.globl __samp_start, __samp_end
__samp_start:
  .long 0
__samp_end:

.section .rodata.remap, "a", @progbits
.globl __remap_start, __remap_end
__remap_start:
  .byte 0, 0, 0
  .byte 0, 0, 1
__remap_end:

.section .rodata.sites, "a", @progbits
.balign 4
.globl __site_start, __site_end
__site_start:
  .long fn2 - .
  .long fn1 - .
__site_end:

.section .rodata.sites2, "a", @progbits
.balign 4
.globl __site2_start, __site2_end
__site2_start:
  .long fn1 - .
__site2_end:

## .init.rodata.fgkaslr "aw" section #0 (48 bytes = 0x30).
.section .init.rodata.fgkaslr, "aw", @progbits, unique, 0
.balign 8
  .long 0x544b4746
  .short 1, 0
  .quad __site_start
  .quad __site_end
  .quad 0
  .long 4
  .short 1, 0
  .short 0
  .byte 1, 2
  .long 0

## Second .init.rodata.fgkaslr section with 32-byte alignment after a 0x30-byte record,
## inserting 16 bytes (two 8-byte zero words) of alignment padding at 0x30..0x40.
.section .init.rodata.fgkaslr, "aw", @progbits, unique, 1
.balign 32
  .long 0x544b4746
  .short 1, 0
  .quad __site2_start
  .quad __site2_end
  .quad 0
  .long 4
  .short 1, 0
  .short 0
  .byte 1, 2
  .long 0

#--- ro-tables.s
.section .text.head, "ax", @progbits
.globl _start
.type _start, @function
_start:
  .cfi_startproc
  call fn1
  leaq __site_start(%rip), %rax
  ret
  .cfi_endproc

.section .text.1, "ax", @progbits
.globl fn1
.type fn1, @function
fn1:
  .cfi_startproc
  .rept 3000
  nop
  .endr
  ret
  .cfi_endproc

.section .rodata.sites, "a", @progbits
.balign 4
.globl __site_start, __site_end
__site_start:
  .long fn1 - .
__site_end:

.section .init.rodata.fgkaslr, "a", @progbits
.balign 8
  .long 0x544b4746
  .short 1, 0
  .quad __site_start
  .quad __site_end
  .quad 0
  .long 4
  .short 1, 0
  .short 0
  .byte 1, 2
  .long 0

#--- tables.lds
PHDRS {
  text PT_LOAD FLAGS(5);
  ro PT_LOAD FLAGS(4);
  data PT_LOAD FLAGS(6);
  fgk PT_GNU_FGKASLR FLAGS(4);
}
SECTIONS {
  /DISCARD/ : { *(.discard.*) *(.comment) *(.note*) }
  . = 0x100000;
  .text : {
    _text = .;
    *(.text.head)
    __fgkaslr_start = .;
    *(.text .text.*)
    __fgkaslr_end = .;
  } :text
  . = ALIGN(0x1000);
  .rodata : { *(.rodata*) } :ro
  .eh_frame_hdr : { *(.eh_frame_hdr) } :ro
  .eh_frame : { *(.eh_frame) } :ro
  .dynsym : { *(.dynsym) } :ro
  .dynstr : { *(.dynstr) } :ro
  .gnu.hash : { *(.gnu.hash) } :ro
  .hash : { *(.hash) } :ro
  .rela.dyn : { *(.rela.*) } :ro
  . = ALIGN(0x1000);
  .init.data : {
    . = ALIGN(8);
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
    /* Sorted table with ULEB_RECORDS + SAMPLED_OFFSETS + INDEX_REMAP companions */
    LONG(0x544b4746) SHORT(1) SHORT(0)
    QUAD(__ex_start) QUAD(__ex_end) QUAD(0)
    LONG(8) SHORT(2) SHORT(3)
    SHORT(0) BYTE(1) BYTE(3)
    SHORT(4) BYTE(1) BYTE(2)
    QUAD(__uleb_start) QUAD(__uleb_end)
    BYTE(2) BYTE(0) BYTE(0) BYTE(0) SHORT(0) SHORT(0)
    QUAD(__samp_start) QUAD(__samp_end)
    BYTE(3) BYTE(4) BYTE(0) BYTE(1) SHORT(0) SHORT(0)
    QUAD(__remap_start) QUAD(__remap_end)
    BYTE(4) BYTE(3) BYTE(1) BYTE(0) SHORT(0) SHORT(0)

    /* Empty record skipped */
    LONG(0x544b4746) SHORT(1) SHORT(0)
    QUAD(__ex_end) QUAD(__ex_end) QUAD(0)
    LONG(8) SHORT(0) SHORT(0)
    __fgkaslr_tables_end = .;
    *(.init.rodata .init.rodata.*)
  } :data
  .dynamic : { *(.dynamic) } :data
  .got : { *(.got*) } :data
  .gnu.fgkaslr 0 : { *(.gnu.fgkaslr) } :fgk
  .gnu.fgkaslr.rela 0 : { *(.gnu.fgkaslr.rela) } :NONE
  .symtab 0 : { *(.symtab) } :NONE
  .strtab 0 : { *(.strtab) } :NONE
  .shstrtab 0 : { *(.shstrtab) } :NONE
}

#--- tables-relr.lds
PHDRS {
  text PT_LOAD FLAGS(5);
  ro PT_LOAD FLAGS(4);
  data PT_LOAD FLAGS(6);
  fgk PT_GNU_FGKASLR FLAGS(4);
}
SECTIONS {
  /DISCARD/ : { *(.discard.*) *(.comment) *(.note*) *(.relr.auth.dyn) }
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text .text.*)
    __fgkaslr_end = .;
  } :text
  . = ALIGN(0x1000);
  .rodata : { *(.rodata*) } :ro
  .eh_frame_hdr : { *(.eh_frame_hdr) } :ro
  .eh_frame : { *(.eh_frame) } :ro
  .dynsym : { *(.dynsym) } :ro
  .dynstr : { *(.dynstr) } :ro
  .gnu.hash : { *(.gnu.hash) } :ro
  .hash : { *(.hash) } :ro
  .rela.dyn : { *(.rela.*) } :ro
  .relr.dyn : { *(.relr.dyn) } :ro
  . = ALIGN(0x1000);
  .init.data : {
    . = ALIGN(8);
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
    LONG(0x544b4746) SHORT(1) SHORT(0)
    QUAD(__ex_start) QUAD(__ex_end) QUAD(0)
    LONG(8) SHORT(2) SHORT(3)
    SHORT(0) BYTE(1) BYTE(3)
    SHORT(4) BYTE(1) BYTE(2)
    QUAD(__uleb_start) QUAD(__uleb_end)
    BYTE(2) BYTE(0) BYTE(0) BYTE(0) SHORT(0) SHORT(0)
    QUAD(__samp_start) QUAD(__samp_end)
    BYTE(3) BYTE(4) BYTE(0) BYTE(1) SHORT(0) SHORT(0)
    QUAD(__remap_start) QUAD(__remap_end)
    BYTE(4) BYTE(3) BYTE(1) BYTE(0) SHORT(0) SHORT(0)
    __fgkaslr_tables_end = .;
  } :data
  .dynamic : { *(.dynamic) } :data
  .got : { *(.got*) } :data
  .gnu.fgkaslr 0 : { *(.gnu.fgkaslr) } :fgk
  .gnu.fgkaslr.rela 0 : { *(.gnu.fgkaslr.rela) } :NONE
  .symtab 0 : { *(.symtab) } :NONE
  .strtab 0 : { *(.strtab) } :NONE
  .shstrtab 0 : { *(.shstrtab) } :NONE
}

#--- gc.lds
PHDRS {
  text PT_LOAD FLAGS(5);
  ro PT_LOAD FLAGS(4);
  data PT_LOAD FLAGS(6);
  fgk PT_GNU_FGKASLR FLAGS(4);
}
SECTIONS {
  /DISCARD/ : { *(.discard.*) *(.comment) *(.note*) }
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text .text.*)
    __fgkaslr_end = .;
  } :text
  . = ALIGN(0x1000);
  .rodata : { *(.rodata*) } :ro
  .eh_frame_hdr : { *(.eh_frame_hdr) } :ro
  .eh_frame : { *(.eh_frame) } :ro
  .dynsym : { *(.dynsym) } :ro
  .dynstr : { *(.dynstr) } :ro
  .gnu.hash : { *(.gnu.hash) } :ro
  .hash : { *(.hash) } :ro
  .rela.dyn : { *(.rela.*) } :ro
  . = ALIGN(0x1000);
  .init.data : {
    . = ALIGN(8);
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
    __fgkaslr_tables_end = .;
  } :data
  .dynamic : { *(.dynamic) } :data
  .got : { *(.got*) } :data
  .gnu.fgkaslr 0 : { *(.gnu.fgkaslr) } :fgk
  .gnu.fgkaslr.rela 0 : { *(.gnu.fgkaslr.rela) } :NONE
  .symtab 0 : { *(.symtab) } :NONE
  .strtab 0 : { *(.strtab) } :NONE
  .shstrtab 0 : { *(.shstrtab) } :NONE
}

#--- empty-range.lds
SECTIONS {
  /DISCARD/ : { *(.init.rodata.fgkaslr) }
  . = 0x100000;
  .text : { *(.text.head) __fgkaslr_start = .; *(.text.*) __fgkaslr_end = .; }
  .rodata : {
    *(.rodata*)
    __fgkaslr_tables_start = .;
    __fgkaslr_tables_end = .;
  }
  .eh_frame_hdr : { *(.eh_frame_hdr) }
  .eh_frame : { *(.eh_frame) }
}

#--- one-sym.lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.head) __fgkaslr_start = .; *(.text.*) __fgkaslr_end = .; }
  .rodata : { *(.rodata*) }
  .init.data : {
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
  }
}

#--- nobits.lds
SECTIONS {
  /DISCARD/ : { *(.init.rodata.fgkaslr) }
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text.*)
    __fgkaslr_end = .;
  }
  .rodata : { *(.rodata*) }
  .bss (NOLOAD) : {
    __fgkaslr_tables_start = .;
    . += 8;
    __fgkaslr_tables_end = .;
  }
}

#--- bad-magic.lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.head) __fgkaslr_start = .; *(.text.*) __fgkaslr_end = .; }
  .rodata : { *(.rodata*) }
  .init.data : {
    __fgkaslr_tables_start = .;
    LONG(0xdeadbeef) SHORT(1) SHORT(0)
    QUAD(0) QUAD(0) QUAD(0) LONG(8) SHORT(0) SHORT(0)
    __fgkaslr_tables_end = .;
  }
}

#--- trunc-pad.lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.head) __fgkaslr_start = .; *(.text.*) __fgkaslr_end = .; }
  .rodata : { *(.rodata*) }
  .init.data : {
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
    LONG(0)
    __fgkaslr_tables_end = .;
  }
}

#--- interior-sym.s
.section .text.head, "ax", @progbits
.globl _start
_start:
  ret
.section .text.1, "ax", @progbits
.globl fn1
fn1:
  .rept 3000
  nop
  .endr
  ret
.section .rodata.tab, "a", @progbits
.balign 4
.globl t_start, t_end, interior_label
t_start:
  .long fn1 - .
interior_label:
  .long fn1 - .
t_end:

#--- interior-sym.lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.head) __fgkaslr_start = .; *(.text.1) __fgkaslr_end = .; }
  .rodata : { *(.rodata.tab) }
  .init.data : {
    __fgkaslr_tables_start = .;
    LONG(0x544b4746) SHORT(1) SHORT(0)
    QUAD(t_start) QUAD(t_end) QUAD(0)
    LONG(4) SHORT(1) SHORT(0)
    SHORT(0) BYTE(1) BYTE(3)
    LONG(0)
    __fgkaslr_tables_end = .;
  }
}

#--- bad-base.lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.head) __fgkaslr_start = .; *(.text.*) __fgkaslr_end = .; }
  .rodata : { *(.rodata*) }
  .init.data : {
    __fgkaslr_tables_start = .;
    LONG(0x544b4746) SHORT(1) SHORT(0)
    QUAD(__site_start) QUAD(__site_end) QUAD(__fgkaslr_start)
    LONG(4) SHORT(1) SHORT(0)
    SHORT(0) BYTE(2) BYTE(3)
    LONG(0)
    __fgkaslr_tables_end = .;
  }
}

#--- dyn-overlap.s
.section .text.head, "ax", @progbits
.globl _start
_start:
  ret
.section .text.1, "ax", @progbits
.globl fn1
fn1:
  .rept 3000
  nop
  .endr
  ret
.section .data.tab, "aw", @progbits
.balign 8
.globl d_start, d_end
d_start:
  .quad fn1
d_end:

#--- dyn-overlap.lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.head) __fgkaslr_start = .; *(.text.1) __fgkaslr_end = .; }
  . = 0x104000;
  .data : { *(.data.tab) }
  .init.data : {
    __fgkaslr_tables_start = .;
    LONG(0x544b4746) SHORT(1) SHORT(0)
    QUAD(d_start) QUAD(d_end) QUAD(0)
    LONG(8) SHORT(1) SHORT(0)
    SHORT(0) BYTE(5) BYTE(3)
    LONG(0)
    __fgkaslr_tables_end = .;
  }
  .dynamic : { *(.dynamic) }
  .relr.dyn : { *(.relr.dyn) }
  /DISCARD/ : { *(.relr.auth.dyn) }
}
