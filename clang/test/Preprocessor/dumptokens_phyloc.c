// RUN: %clang_cc1 -dump-tokens %s 2>&1 | FileCheck %s

#define TESTPHYLOC 10

TESTPHYLOC

// CHECK: Spelling={{.*}}dumptokens_phyloc.c:3:20
