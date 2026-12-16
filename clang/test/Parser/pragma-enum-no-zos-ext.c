// RUN: %clang_cc1 -triple s390x-ibm-zos -fno-zos-extensions -Wunknown-pragmas -fsyntax-only -verify %s

// With -fno-zos-extensions, '#pragma enum' is not recognized and has no effect.
#pragma enum(small) // expected-warning {{unknown pragma ignored}}
enum E { E_val = 1 };
_Static_assert(sizeof(enum E) == 4, "");
#pragma enum(pop) // expected-warning {{unknown pragma ignored}}
