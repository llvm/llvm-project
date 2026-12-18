// RUN: not %clang_cc1 -fsyntax-only -fdiagnostics-print-source-range-info -Wcast-function-type-strict %s 2>&1 | FileCheck %s

struct S {
  char a : 12 - 12;
};
// CHECK: misc-source-ranges.cpp:[[@LINE-2]]:8:{[[@LINE-2]]:12-[[@LINE-2]]:19}

using fun = long(*)(int &);
fun foo(){
  long (*f_ptr)(const int &);
  return fun(f_ptr);
}
// CHECK: misc-source-ranges.cpp:[[@LINE-2]]:10:{[[@LINE-2]]:10-[[@LINE-2]]:20}

const char *s = "\x{4g}";
// CHECK: misc-source-ranges.cpp:[[@LINE-1]]:18:{[[@LINE-1]]:18-[[@LINE-1]]:23}: error: invalid digit 'g'

const char *empty = "\N{}";
// CHECK: misc-source-ranges.cpp:[[@LINE-1]]:22:{[[@LINE-1]]:22-[[@LINE-1]]:26}: error: delimited escape sequence cannot be empty

const char *incomplete = "\N{LOTUS";
// CHECK: misc-source-ranges.cpp:[[@LINE-1]]:27:{[[@LINE-1]]:27-[[@LINE-1]]:35}: error: incomplete universal character name

// The invalid digits share a start across a line splice. The next escape
// has its own range on the last line.
#define SPLICE "a\
\x{g\
h}\x"
// CHECK: misc-source-ranges.cpp:[[@LINE-2]]:1:{[[@LINE-2]]:1-[[@LINE-1]]:1}: error: invalid digit 'g'
// CHECK: misc-source-ranges.cpp:[[@LINE-3]]:1:{[[@LINE-3]]:1-[[@LINE-2]]:2}: error: invalid digit 'h'
// CHECK: misc-source-ranges.cpp:[[@LINE-3]]:3:{[[@LINE-3]]:3-[[@LINE-3]]:5}: error: \x used with no following hex digits
