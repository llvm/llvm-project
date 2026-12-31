// RUN: %clang_cc1 -triple s390x-ibm-zos -fzos-extensions -fsyntax-only -verify %s

#pragma enum small // expected-warning {{missing '(' after '#pragma enum' - ignoring}}
#pragma enum // expected-warning {{missing '(' after '#pragma enum' - ignoring}}
#pragma enum( // expected-warning {{unknown action for '#pragma enum' - ignored}}
#pragma enum() // expected-warning {{unknown action for '#pragma enum' - ignored}}
#pragma enum(foo) // expected-warning {{unknown action for '#pragma enum' - ignored}}
#pragma enum(3) // expected-warning {{unknown action for '#pragma enum' - ignored}}
#pragma enum(small // expected-warning {{missing ')' after '#pragma enum' - ignoring}}
#pragma enum(pop // expected-warning {{missing ')' after '#pragma enum' - ignoring}}
#pragma enum(reset // expected-warning {{missing ')' after '#pragma enum' - ignoring}}
#pragma enum(small, pop) // expected-warning {{missing ')' after '#pragma enum' - ignoring}}
#pragma enum(small) extra // expected-warning {{extra tokens at end of '#pragma enum' - ignored}}
#pragma enum(pop) extra // expected-warning {{extra tokens at end of '#pragma enum' - ignored}}
#pragma enum(reset) extra // expected-warning {{extra tokens at end of '#pragma enum' - ignored}}

// Unsupported arguments that produce a specific error
#pragma enum(int) // expected-error {{'#pragma enum(int)' is not supported}}
#pragma enum(1) // expected-error {{'#pragma enum(1)' is not supported}}
#pragma enum(2) // expected-error {{'#pragma enum(2)' is not supported}}
#pragma enum(4) // expected-error {{'#pragma enum(4)' is not supported}}
#pragma enum(8) // expected-error {{'#pragma enum(8)' is not supported}}
#pragma enum(intlong) // expected-error {{'#pragma enum(intlong)' is not supported}}
#pragma enum(INT) // expected-error {{'#pragma enum(INT)' is not supported}}
#pragma enum(IntLong) // expected-error {{'#pragma enum(IntLong)' is not supported}}

// Valid syntax
#pragma enum(small)
#pragma enum(pop)
#pragma enum(small)
#pragma enum(reset)

// Keywords are case insensitive
#pragma enum(SMALL)
#pragma enum(Pop)
#pragma enum(Small)
#pragma enum(RESET)
