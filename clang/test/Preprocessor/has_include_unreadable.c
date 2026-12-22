// Check that __has_include does not diagnose an unreadable file in an
// unevaluated #if operand.

// UNSUPPORTED: system-windows
// REQUIRES: non-root-user

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: chmod 000 %t/unreadable.h
// RUN: %clang_cc1 -Eonly -verify %t/main.c

//--- unreadable.h
//--- main.c
#if 0 && __has_include("unreadable.h")
#endif

#if __has_include("unreadable.h") // expected-error {{cannot open file}}
#endif
