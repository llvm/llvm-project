// RUN: %clang_cc1 -triple x86_64-linux-gnu -emit-llvm-only -debug-info-kind=limited -verify %s

// IRGen used to be the first to lay these records out, with sizes that had
// wrapped around, and asserted. They are now diagnosed at their definition.

// GH63566
struct T { // expected-error {{structure 'T' is too large, which exceeds maximum allowed size of 1152921504606846976 bytes}}
  short a;
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
};
void c(void) { struct T d = {5}; }

// GH116978
union S { // expected-error {{structure 'S' is too large}}
  short a;
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
  long double __added_field__;
};
void bar(union S *);
void foo(void) {
  union S s = {5};
  bar(&s);
}

// GH36427
struct { // expected-error {{structure '' is too large}}
  char a[1200000000000000000];
  char b[1200000000000000000];
} g;
