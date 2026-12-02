# REQUIRES: x86
## When two --start-lib objects define the same symbol, a reference to it must
## load only the first.

# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/main.s -o %t/main.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/a.s -o %t/a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos %t/b.s -o %t/b.o
# RUN: %lld -lSystem %t/main.o --start-lib %t/a.o %t/b.o --end-lib \
# RUN:   -why_load -o %t/out | FileCheck %s

# CHECK:     _foo forced load of {{.*}}a.o
# CHECK-NOT: b.o

#--- main.s
.globl _main
_main:
  callq _foo
  ret

#--- a.s
.globl _foo
_foo:
  ret

#--- b.s
.globl _foo
_foo:
  ret
