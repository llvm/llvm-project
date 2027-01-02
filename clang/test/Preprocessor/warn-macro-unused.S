// RUN: %clang_cc1 -Eonly -x assembler-with-cpp -Wunused-macros -verify %s

// GH25920: Predefined macros should not trigger -Wunused-macros
// when preprocessing assembly files.

// expected-no-diagnostics
