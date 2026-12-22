# REQUIRES: x86
## Test the diagnostics for relocations referencing a non-prevailing COMDAT group.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 b.s -o b.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 c.s -o c.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 group.s -o group.o
# RUN: not ld.lld --threads=1 b.o c.o a.o 2>&1 | FileCheck %s --implicit-check-not=error:

## A group without GRP_COMDAT does not compete, even if it comes first.
# RUN: not ld.lld --threads=1 group.o b.o c.o a.o 2>&1 | FileCheck %s --implicit-check-not=error:

# CHECK:      error: relocation refers to a symbol in a discarded section: bar
# CHECK-NEXT: >>> defined in c.o
# CHECK-NEXT: >>> section group signature: foo
# CHECK-NEXT: >>> prevailing definition is in b.o
# CHECK-NEXT: >>> or the symbol in the prevailing group {{.*}}
# CHECK-NEXT: >>> referenced by a.o:(.text+0x1)
# CHECK-NEXT: >>> referenced by a.o:(.text+0x6)
# CHECK-EMPTY:
# CHECK-NEXT: error: relocation refers to a discarded section: .text.foo
# CHECK-NEXT: >>> defined in a.o
# CHECK-NEXT: >>> section group signature: foo
# CHECK-NEXT: >>> prevailing definition is in b.o
# CHECK-NEXT: >>> referenced by a.o:(.data+0x0)
# CHECK-EMPTY:
## Only the first two diagnostics name the prevailing file.
# CHECK-NEXT: error: relocation refers to a symbol in a discarded section: baz
# CHECK-NEXT: >>> defined in c.o
# CHECK-NEXT: >>> section group signature: foo
# CHECK-NEXT: >>> referenced by a.o:(.data+0x8)

#--- a.s
.globl _start
_start:
  jmp bar
  jmp bar

.section .text.foo,"axG",@progbits,foo,comdat
.globl foo
foo:
.data
  .quad .text.foo
  .quad baz

#--- b.s
.section .text.foo,"axG",@progbits,foo,comdat
.globl foo
foo:

#--- c.s
.weak foo
foo:
.section .text.foo,"axG",@progbits,foo,comdat
.globl bar, baz
bar:
baz:

#--- group.s
.section .data.foo,"awG",@progbits,foo
.byte 0
