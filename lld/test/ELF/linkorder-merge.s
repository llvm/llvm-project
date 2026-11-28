# REQUIRES: x86
## A SHF_MERGE section with SHF_LINK_ORDER is not merged: it is kept as a
## regular section, ordered by and discarded with its linked-to section.

# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t.o
# RUN: llvm-readelf -S %t.o | FileCheck %s --check-prefix=OBJ
# OBJ: tbl {{.*}} 08 AML
# RUN: ld.lld %t.o -o %t
# RUN: llvm-readelf -S -x tbl %t | FileCheck %s
## Identical records are not merged, and they follow text order (b, then a).
# CHECK:      Hex dump of section 'tbl':
# CHECK-NEXT: 0x{{[0-9a-f]+}} 02000000 00000000 01000000 00000000

## A record goes away with its garbage-collected linked-to section.
# RUN: ld.lld --gc-sections %t.o -o %t.gc
# RUN: llvm-readelf -x tbl %t.gc | FileCheck %s --check-prefix=GC
# GC:      Hex dump of section 'tbl':
# GC-NEXT: 0x{{[0-9a-f]+}} 01000000 00000000 ........{{$}}

.section .text.b, "ax", @progbits
b:
  ret
.pushsection tbl, "aMo", @progbits, 8, b
  .long 2, 0
.popsection

.section .text.a, "ax", @progbits
.globl _start
_start:
  ret
.pushsection tbl, "aMo", @progbits, 8, _start
  .long 1, 0
.popsection
