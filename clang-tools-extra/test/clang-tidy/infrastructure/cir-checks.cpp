// REQUIRES: clang-tidy-cir

// The checks that analyze ClangIR need --experimental-cir-checks.
// RUN: not clang-tidy -checks='-*,cir-use-after-move' --list-checks 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LIST-NO-FLAG
// RUN: not clang-tidy -checks='-*,cir-use-after-move' --verify-config 2>&1 \
// RUN:   | FileCheck %s --check-prefix=VERIFY-NO-FLAG
// LIST-NO-FLAG: No checks enabled.
// VERIFY-NO-FLAG: warning: unknown check 'cir-use-after-move'

// They are listed in order with the other checks.
// RUN: clang-tidy --experimental-cir-checks \
// RUN:   -checks='-*,misc-unused-parameters,cir-*,bugprone-use-after-move' \
// RUN:   --list-checks | FileCheck %s --check-prefix=LIST
// RUN: clang-tidy --experimental-cir-checks -checks='-*,cir-use-after-move' \
// RUN:   --verify-config | FileCheck %s --check-prefix=VERIFY
// LIST: Enabled checks:
// LIST-NEXT: bugprone-use-after-move
// LIST-NEXT: cir-use-after-move
// LIST-NEXT: misc-unused-parameters
// LIST-EMPTY:
// VERIFY: No config errors detected.

// Other checks still run when CIRGen cannot handle the input.
// The CIR check skips C.
// RUN: echo 'int __attribute__((vectorcall)) f(int); int g() { return f(1); } int *p = 0;' > %t.cpp
// RUN: echo 'int __attribute__((vectorcall)) f(int); int g(void) { return f(1); }' > %t.c
// RUN: clang-tidy --experimental-cir-checks -checks='-*,cir-use-after-move,modernize-use-nullptr' \
// RUN:   %t.cpp %t.c -- --target=x86_64-unknown-linux-gnu 2>&1 \
// RUN:   | FileCheck %s --implicit-check-not=remark:
// CHECK-DAG: remark: {{.*}}.tmp.cpp: CIR analysis incomplete: ClangIR code gen Not Yet Implemented
// CHECK-DAG: .tmp.cpp:1:{{[0-9]+}}: warning: use nullptr [modernize-use-nullptr]
