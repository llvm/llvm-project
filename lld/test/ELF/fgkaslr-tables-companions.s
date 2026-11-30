# REQUIRES: x86
## -z fgkaslr gives an inferred sorted (SHF_LINK_ORDER) table the companions
## that it can infer as well: a run of SHF_LINK_ORDER sections without
## relocations, linked to the same sections with the same number of records
## (as objtool emits .orc_unwind alongside .orc_unwind_ip), becomes a PARALLEL
## companion. A descriptor without fields adds companions to the sorted table
## inferred for its range. desc.py prints the sorted-table descriptors.

# RUN: rm -rf %t && split-file %s %t && cd %t

## .ip is a sorted table and .unw its PARALLEL companion (6-byte entries).
# RUN: llvm-mc -filetype=obj -triple=x86_64 orc.s -o orc.o
# RUN: ld.lld -pie -z fgkaslr -T lds orc.o -o orc
# RUN: llvm-objcopy --dump-section .gnu.fgkaslr=orc.fgk orc
# RUN: %python desc.py orc.fgk | FileCheck %s --check-prefix=ORC
# ORC:      table entsize=4 count=3 fields=1 companions=1
# ORC-NEXT:   companion kind=1 size=18 entsize=6 stream=0
# ORC-NOT:  {{.}}

## A companion that does not line up with the sorted table is an error: here
## f2 has one more .unw record than .ip record.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym EXTRA=1 orc.s -o extra.o
# RUN: not ld.lld -pie -z fgkaslr -T lds extra.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-EXTRA
# ERR-EXTRA: error: -z fgkaslr: cannot describe SHF_LINK_ORDER table extra.o:(.unw): it follows randomized sections, but no sorted table is linked to the same sections

## A descriptor without fields for .ip adds its companions (here, .names as
## ULEB_RECORDS) after the inferred PARALLEL one.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym AUGMENT=1 orc.s -o augment.o
# RUN: ld.lld -pie -z notext -z fgkaslr -T lds augment.o -o augment
# RUN: llvm-objcopy --dump-section .gnu.fgkaslr=augment.fgk augment
# RUN: %python desc.py augment.fgk | FileCheck %s --check-prefix=AUGMENT
# AUGMENT:      table entsize=4 count=3 fields=1 companions=2
# AUGMENT-NEXT:   companion kind=1 size=18 entsize=6 stream=0
# AUGMENT-NEXT:   companion kind=2 size=6 entsize=0 stream=0
# AUGMENT-NOT:  {{.}}

## ... but only if a sorted table is inferred for exactly that range.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym AUGMENT=1 --defsym SHORT=1 orc.s -o short.o
# RUN: not ld.lld -pie -z notext -z fgkaslr -T lds short.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-SHORT
# ERR-SHORT: error: -z fgkaslr: FG-KASLR table descriptor without fields for .ip+0x0 does not match an inferred sorted table

## A descriptor needs fields or companions.
# RUN: llvm-mc -filetype=obj -triple=x86_64 --defsym EMPTY=1 orc.s -o empty.o
# RUN: not ld.lld -pie -z notext -z fgkaslr -T lds empty.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-EMPTY
# ERR-EMPTY: error: -z fgkaslr: FG-KASLR table descriptor has neither fields nor companions

#--- desc.py
import struct, sys
m = open(sys.argv[1], "rb").read()
nsorted, = struct.unpack_from("<I", m, 0x30)
off, = struct.unpack_from("<Q", m, 0x48)
for _ in range(nsorted):
    sr, entsize, toff, count, base, nf, nc = struct.unpack_from("<IIQQQII", m, off)
    print("table entsize=%d count=%d fields=%d companions=%d" % (entsize, count, nf, nc))
    off += 40 + ((4 * nf + 7) & ~7)
    for _ in range(nc):
        c = struct.unpack_from("<IBBBBQQII", m, off)
        print("  companion kind=%d size=%d entsize=%d stream=%d" % (c[1], c[6], c[7], c[8]))
        off += 32

#--- lds
SECTIONS {
  . = 0x100000;
  .text : { *(.text.entry) __fgkaslr_start = .; *(.text.*) __fgkaslr_end = .; }
  . = ALIGN(0x1000);
  .ip : { __start_ip = .; *(.ip) __stop_ip = .; }
  .unw : { *(.unw) }
  .names : { __start_names = .; *(.names) __stop_names = .; }
  .init.data : {
    . = ALIGN(8);
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
    __fgkaslr_tables_end = .;
  }
}

#--- orc.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  ret

## Two chunks, each with one (f1) or two (f2) unwind records.
.irp n, 1, 2
.section .text.f\n, "ax", @progbits
f\n:
  nop
.Lf\n\()_b:
  ret
  .space 3000, 0xcc
.endr

.macro orc fn, at, tag
  .pushsection .ip, "ao", @progbits, 4, \fn
  .long \at - .
  .popsection
  .pushsection .unw, "ao", @progbits, 6, \fn
  .short \tag, 0, 0
  .popsection
.endm

.section .text.f1, "ax", @progbits
orc f1, f1, 1
.section .text.f2, "ax", @progbits
orc f2, f2, 2
orc f2, .Lf2_b, 3
.ifdef EXTRA
  .pushsection .unw, "ao", @progbits, 6, f2
  .short 4, 0, 0
  .popsection
.endif

.section .names, "a", @progbits
  .byte 1, 0x61, 1, 0x62, 1, 0x63

.section .init.rodata.fgkaslr, "a", @progbits
.balign 8
.ifdef AUGMENT
  .4byte 0x544b4746        # FGKT
  .2byte 1, 0
.ifdef SHORT
  .8byte __start_ip, __stop_ip - 4, 0
.else
  .8byte __start_ip, __stop_ip, 0
.endif
  .4byte 4
  .2byte 0, 1              # no fields, one companion
  .8byte __start_names, __stop_names
  .byte 2, 0, 0, 0         # ULEB_RECORDS
  .2byte 0, 0
.endif
.ifdef EMPTY
  .4byte 0x544b4746
  .2byte 1, 0
  .8byte __start_ip, __stop_ip, 0
  .4byte 4
  .2byte 0, 0
.endif
