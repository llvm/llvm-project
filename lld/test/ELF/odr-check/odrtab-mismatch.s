# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %p/Inputs/loc1.s -o %tloc1.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %p/Inputs/loc1.s -o %tloc1-copy.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %p/Inputs/loc2.s -o %tloc2.o
# RUN: ld.lld -shared %tloc1.o -o %t-no-conflict.so --odr-report=%t-no-conflict.json
# RUN: FileCheck --check-prefix=NO-CONFLICT-JSON %s < %t-no-conflict.json
# RUN: ld.lld %tloc1.o %tloc1-copy.o %tloc2.o -o %t2 --odr-report=%t.json 2>&1 | FileCheck %s --check-prefix=CHECK-WARN
# RUN: not ld.lld %tloc1.o %tloc1-copy.o %tloc2.o -o %t2-error --odr-error --odr-report=%t-error.json 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR

# The report groups definitions by hash, retaining every definition in JSON.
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

# RUN: FileCheck --check-prefix=JSON %s < %t.json
# RUN: grep -c '"file":' %t.json | FileCheck --check-prefix=JSON-DEFINITIONS %s
# JSON: "odr_check_performed": true
# JSON: "symbols_checked": 2
# JSON: "violations"
# JSON: "hash": "16F4ADF4"
# JSON: "hash": "81347E10"
# JSON: "mangled": "_ZTS3Foo"
# JSON-DEFINITIONS: 3

# NO-CONFLICT-JSON: "odr_check_performed": true
# NO-CONFLICT-JSON: "symbols_checked": 2
# NO-CONFLICT-JSON: "violations": []
