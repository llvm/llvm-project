// A precompiled preamble can start with '#feature on safety', and the feature
// stays on in the rest of the file.
// RUN: %clang_cc1 -std=c++20 -print-preamble %s | FileCheck --check-prefix=PREAMBLE %s
// RUN: env CINDEXTEST_EDITING=1 CINDEXTEST_CREATE_PREAMBLE_ON_FIRST_PARSE=1 c-index-test -test-load-source-reparse 2 local -std=c++20 %s 2>&1 | FileCheck %s --implicit-check-not="unknown\|undeclared"
#feature on safety
#define SIZE 3
#include "Inputs/preamble-safecxx.h"
int borrowed(const int^ p) safe { return *p + SIZE; }
int unborrowed(int *p) safe { return *p; }
#feature off safety
int operators(int a, int b) { return a ^ b; }

// PREAMBLE: #feature on safety
// PREAMBLE: #include "Inputs/preamble-safecxx.h"
// PREAMBLE-NOT: borrowed

// CHECK: preamble-safecxx.cpp:9:38: error: dereferencing a pointer is unsafe in a safe context
// CHECK: FunctionDecl=borrowed
// CHECK: FunctionDecl=operators
