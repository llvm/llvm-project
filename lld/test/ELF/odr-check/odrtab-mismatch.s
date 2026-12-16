# REQUIRES: x86
# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t/loc1.s -o %tloc1.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t/loc1.s -o %tloc1-copy.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %t/loc2.s -o %tloc2.o
# RUN: ld.lld %tloc1.o %tloc1-copy.o %tloc2.o -o %t2 2>&1 | FileCheck %s --check-prefix=CHECK-WARN
# RUN: not ld.lld %tloc1.o %tloc1-copy.o %tloc2.o -o %t2-error --odr-error 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR
# RUN: ld.lld -r %tloc1.o %tloc1-copy.o %tloc2.o -o %t-partial.o 2>&1 | FileCheck %s --check-prefix=CHECK-WARN
# RUN: ld.lld %t-partial.o -o %t-final 2>&1 | FileCheck %s --check-prefix=PARTIAL

# ODR violations are warnings by default; --odr-error promotes them.
# CHECK-WARN: warning: ODR violation detected: Foo [_ZTS3Foo]
# CHECK-ERROR: error: ODR violation detected: Foo [_ZTS3Foo]
# CHECK-WARN-NEXT: >>> hash 16F4ADF4
# CHECK-WARN-NEXT: >>> defined in loc2.cpp:1
# CHECK-WARN-NEXT: {{.*odrtab-mismatch\.s\.tmploc2\.o}}
# CHECK-WARN-NEXT: >>> hash 81347E10
# CHECK-WARN-NEXT: >>> defined in clang/test/CodeGenCXX/odrtab.cpp:4
# CHECK-WARN-NEXT: {{.*odrtab-mismatch\.s\.tmploc1\.o}}
# CHECK-WARN-NEXT: >>> and 1 other file
# CHECK-WARN-NOT: ODR check completed

# PARTIAL: warning: ODR violation detected: Foo [_ZTS3Foo]
# PARTIAL: >>> hash 16F4ADF4
# PARTIAL: >>> hash 81347E10
# PARTIAL: >>> and 1 other file

#--- loc1.s
.section .llvm.odr,"0x2400000",@llvm_odrtab
.byte 0, 0, 0, 1
.byte 0, 0, 0, 32
.ascii "clang/test/CodeGenCXX/odrtab.cpp"
.byte 0, 0, 0, 2
.byte 0, 0, 0, 4
.byte 0x81, 0x34, 0x7e, 0x10
.byte 0, 0, 0, 8
.ascii "_ZTS3Foo"
.byte 0, 0, 0, 0
.byte 0, 0, 0, 9
.byte 0xee, 0x62, 0xba, 0xab
.byte 0, 0, 0, 7
.ascii "_Z3foov"
.byte 0, 0, 0, 7
.ascii "_Z3foov"

#--- loc2.s
.global _start
_start:
  nop
.section .llvm.odr,"0x2400000",@llvm_odrtab
.byte 0, 0, 0, 1
.byte 0, 0, 0, 8
.ascii "loc2.cpp"
.byte 0, 0, 0, 1
.byte 0, 0, 0, 1
.byte 0x16, 0xf4, 0xad, 0xf4
.byte 0, 0, 0, 8
.ascii "_ZTS3Foo"
.byte 0, 0, 0, 0
