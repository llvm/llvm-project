// RUN: split-file %s %t
// RUN: %clang_cc1 -Wsign-compare -emit-pch -o %t/base.pch %t/base.h
// RUN: %clang_cc1 -Wsign-compare -include-pch %t/base.pch -emit-pch -o %t/keep.pch %t/keep.h
// RUN: %clang_cc1 -Wsign-compare -include-pch %t/keep.pch -fsyntax-only -verify %t/use-keep.c
// RUN: %clang_cc1 -Wsign-compare -include-pch %t/base.pch -emit-pch -o %t/pop.pch %t/pop.h
// RUN: %clang_cc1 -Wsign-compare -include-pch %t/pop.pch -fsyntax-only -verify %t/use-pop.c

// A child PCH records the whole diagnostic push stack. Loading it must neither
// duplicate an inherited push nor resurrect a frame popped in the child.

//--- base.h
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wsign-compare"

//--- keep.h
// Keep the inherited stack and current mapping.

//--- use-keep.c
int before_pop(int a, unsigned b) { return a < b; }
#pragma clang diagnostic pop
int after_pop(int a, unsigned b) { return a < b; } // expected-warning {{comparison of integers of different signs}}
#pragma clang diagnostic pop // expected-warning {{no matching push}}

//--- pop.h
#pragma clang diagnostic pop

//--- use-pop.c
int after_child_pop(int a, unsigned b) { return a < b; } // expected-warning {{comparison of integers of different signs}}
#pragma clang diagnostic pop // expected-warning {{no matching push}}
