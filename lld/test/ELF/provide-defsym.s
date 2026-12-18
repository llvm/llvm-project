# REQUIRES: x86

## A constant --defsym overrides PROVIDE in either command-line order.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux a.s -o a.o
# RUN: ld.lld -o t1 a.o -T script.ld --defsym=_a=20
# RUN: ld.lld -o t2 a.o --defsym=_a=20 -T script.ld
# RUN: ld.lld -o t3 a.o -T script.ld
# RUN: ld.lld -o t4 a.o -T script.ld --defsym=_a=_a+5
# RUN: llvm-readelf -s t1 | FileCheck %s --check-prefix=DEFSYM
# RUN: llvm-readelf -s t2 | FileCheck %s --check-prefix=DEFSYM
# RUN: llvm-readelf -W -S t1 | FileCheck %s --check-prefix=DEFSYM-SIZE
# RUN: llvm-readelf -W -S t2 | FileCheck %s --check-prefix=DEFSYM-SIZE
# RUN: llvm-readelf -W -S t3 | FileCheck %s --check-prefix=PROVIDE-SIZE
# RUN: llvm-readelf -WSs t4 | FileCheck %s --check-prefix=UPDATE

# DEFSYM: 0000000000000014     0 NOTYPE  GLOBAL DEFAULT   ABS _a

# DEFSYM-SIZE: .test {{.*}} 005000
# PROVIDE-SIZE: .test {{.*}} 002800

## The section uses the provided value 10 before --defsym adds 5.
# UPDATE: .test {{.*}} 002800
# UPDATE: 000000000000000f     0 NOTYPE  GLOBAL DEFAULT   ABS _a

#--- a.s
.text
.globl _start
_start:
  ret

#--- script.ld
PROVIDE(_a = 10);
SECTIONS
{
  .test :
  {
    . += _a * 1024;
  }
}
