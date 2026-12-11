// RUN: %clang_cc1 -std=c23 %s -E -verify
// RUN: %clang_cc1 -std=c23 %s -E -verify -MT %t.o -dependency-file %t.d

#embed "nfejfNejAKFe"
// expected-error@-1 {{'nfejfNejAKFe' file not found}}
