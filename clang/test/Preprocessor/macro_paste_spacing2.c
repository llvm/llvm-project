// RUN: %clang_cc1 %s -E | FileCheck %s

// CHECK: movl %eax

// PR4132
#define R1E %eax
#define epilogue(r1) movl r1 ## E;
epilogue(R1)

