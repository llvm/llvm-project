// RUN: %clang_cc1 -std=c++11 -E -verify %s

// expected-error@+1 {{raw string missing terminating delimiter )foo"}}
const char *str = R"foo(abc
def)bar";
