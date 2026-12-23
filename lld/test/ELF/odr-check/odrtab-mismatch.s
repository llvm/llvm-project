# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %p/Inputs/loc1.s -o %tloc1.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %p/Inputs/loc1.s -o %tloc1-copy.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %p/Inputs/loc2.s -o %tloc2.o
# RUN: ld.lld %tloc1.o %tloc1-copy.o %tloc2.o -o %t2 2>&1 | FileCheck %s --check-prefix=CHECK-WARN
# RUN: not ld.lld %tloc1.o %tloc1-copy.o %tloc2.o -o %t2-error --odr-error 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR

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
