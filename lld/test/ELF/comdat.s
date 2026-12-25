# REQUIRES: x86
## The first COMDAT group of a signature is kept. A symbol defined in a
## discarded group becomes undefined.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 b.s -o b.o
# RUN: ld.lld -shared a.o b.o -o out
# RUN: llvm-objdump -d out | FileCheck %s
# RUN: llvm-readelf -S -s out | FileCheck %s --check-prefix=READ
# RUN: ld.lld -shared --force-group-allocation a.o b.o -o - | cmp - out

## Check that we don't crash with --gc-sections and that we print a list of
## reclaimed sections on stderr.
# RUN: ld.lld --gc-sections --print-gc-sections -shared a.o a.o b.o -o out.gc 2>&1 | \
# RUN:   FileCheck %s --check-prefix=GC
# GC:      removing unused section a.o:(.text)
# GC-NEXT: removing unused section a.o:(.text3)
# GC-NEXT: removing unused section a.o:(.text)
# GC-NEXT: removing unused section a.o:(bar)
# GC-NEXT: removing unused section b.o:(.text)
# GC-NOT:  {{.}}

# CHECK:      Disassembly of section .text2:
# CHECK-EMPTY:
# CHECK-NEXT: <foo>:
# CHECK-NEXT:   nop
# CHECK-NOT:  nop

# CHECK:      Disassembly of section bar:
# CHECK-EMPTY:
# CHECK-NEXT: <bar>:
# CHECK-NEXT:   callq  {{.*}} <foo@plt>

# READ:       .text2 PROGBITS {{.*}} AX
# READ:       .text3 PROGBITS {{.*}} AX

# READ:       NOTYPE GLOBAL DEFAULT UND abc

#--- a.s
.globl foo
.section .text2,"axG",@progbits,foo,comdat,unique,0
foo:
  nop

.section bar, "ax"
  call foo

.weak zed
zed:
.section .text3,"axG",@progbits,zed,comdat,unique,0

#--- b.s
.weak zed
zed:
.section .text3,"axG",@progbits,zed,comdat,unique,0
.global abc
abc:
