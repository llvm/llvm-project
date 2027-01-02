# REQUIRES: riscv
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=riscv64 a.s -o a.o
# RUN: ld.lld -Ta.lds a.o -o a.so -shared
# RUN: llvm-readelf -S -l a.so | FileCheck %s

## Ensure that, if we split a continuous run of relro sections between
## PT_LOAD segments, we also split the PT_GNU_RELRO, rather than emitting a
## strange single PT_GNU_RELRO that tries to straddle both (implementations
## like glibc expect to be able to mprotect the whole range, and p_filesz
## becomes quite weird when there are gaps in the address, no longer just
## representing zeroed memory past the end).
##
## Splitting the PT_LOAD segment is done through the use of LMA expressions.

# CHECK:      .text             PROGBITS        0000000000001000 002000 000008 00  AX  0   0  4
# CHECK-NEXT: .got              PROGBITS        0000000000002000 003000 000010 00  WA  0   0  8
# CHECK-NEXT: .data.rel.ro      PROGBITS        0000000000004000 004000 000008 00  WA  0   0  1
# CHECK-NEXT: .dynamic          DYNAMIC         0000000000004008 004008 0000a0 10  WA  4   0  8

# CHECK:      LOAD           0x001000 0x0000000000000000 0x0000000000000000 0x0000a0 0x0000a0 R   0x1000
# CHECK-NEXT: LOAD           0x002000 0x0000000000001000 0x0000000000001000 0x000008 0x000008 R E 0x1000
# CHECK-NEXT: LOAD           0x003000 0x0000000000002000 0x0000000000002000 0x000010 0x000010 RW  0x1000
# CHECK-NEXT: LOAD           0x004000 0x0000000000004000 0x0000000000004000 0x0000a8 0x0000a8 RW  0x1000
# CHECK:      GNU_RELRO      0x003000 0x0000000000002000 0x0000000000002000 0x000010 0x000010 R   0x1
# CHECK-NEXT: GNU_RELRO      0x004000 0x0000000000004000 0x0000000000004000 0x0000a8 0x0000a8 R   0x1

#--- a.s

.global foo
.type foo, %function
foo:
  lga a0, foo

.section .data.rel.ro, "aw", %progbits
bar:
  .dc.a foo

#--- a.lds

SECTIONS {
  . = .;
  . = ALIGN(CONSTANT(MAXPAGESIZE));
  .text : AT(.) {
    *(.text)
  }

  . = .;
  . = ALIGN(CONSTANT(MAXPAGESIZE));
  .got : AT(.) {
    *(.got)
  }

  . = .;
  . = ALIGN(CONSTANT(MAXPAGESIZE));
  . = . + CONSTANT(MAXPAGESIZE);
  .data.rel.ro : AT(.) {
    *(.data.rel.ro)
  }
}
