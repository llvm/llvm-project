// RUN: %clang_cc1 -triple x86_64-linux-gnu -emit-llvm-only -debug-info-kind=limited -verify %s

// GH116978: the layout of 'union S' is first computed while emitting 'foo'. Its
// size in bits used to wrap around to 0 and IRGen asserted on an empty byte array.

union S { // expected-error {{structure 'S' is too large, which exceeds maximum allowed size of 1152921504606846976 bytes}}
  short a;
  char b[~(__SIZE_TYPE__)0 / __CHAR_BIT__ - 1];
  long double __added_field__;
};
void bar(union S *);

void foo(void) {
  union S s = { 5 };
  bar(&s);
}
