// RUN: %clang_cc1 %s -Eonly -verify

#define COMM1 / ## /
COMM1 // expected-error {{pasting formed '//', an invalid preprocessing token}}

