// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fsyntax-only -verify %t/test.cpp

//--- module.modulemap
module M { header "m.h" }

//--- m.h
#define A 42
#define B 1

//--- test.cpp
// expected-no-diagnostics
#pragma push_macro("B")
#include "m.h"

// The pragma must be the first use of each macro after the import.
#pragma push_macro("A")
#undef A
#pragma pop_macro("A")
#if A != 42
#error expected the imported definition of A
#endif

#pragma pop_macro("B")
#ifdef B
#error expected B to be undefined again
#endif
