// RUN: %clang_cc1 -fsyntax-only -Wnewline-eof -Wgnu-zero-line-directive %s 2>&1 | FileCheck %s

// CHECK: line-directive-zero-eof.c:[[@LINE+4]]:7: warning: #line directive with zero argument is a GNU extension
// CHECK: line-directive-zero-eof.c:0:8: warning: no newline at end of file

// The following line isn't terminated, don't fix it.
#line 0