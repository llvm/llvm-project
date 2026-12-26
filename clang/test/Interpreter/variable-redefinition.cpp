// REQUIRES: host-supports-jit
// RUN: cat %s | clang-repl --Xcc=-I%S/Inputs > %t.out 2> %t.err
// RUN: FileCheck %s < %t.out
// RUN: FileCheck %s --check-prefix=ERR --implicit-check-not=error: < %t.err
// RUN: echo 'int x = 1; double x = 2.5;' | not %clang_cc1 -x c++ -fsyntax-only - 2>&1 | FileCheck %s --check-prefix=BATCH
// BATCH: error: redefinition of 'x' with a different type

int x = 10;
int *original = &x;
int read_original() { return x; }

int x = 42;
x
// CHECK: (int) 42
double x = 2.5;
x
// CHECK-NEXT: (double) 2.5000000
::x
// CHECK-NEXT: (double) 2.5000000
*original
// CHECK-NEXT: (int) 10
read_original()
// CHECK-NEXT: (int) 10

struct S { int value; };
S x{7};
x.value
// CHECK-NEXT: (int) 7

double x = 3.5;
%undo
x.value
// CHECK-NEXT: (int) 7

double x = 4.5; int x = 1;
// ERR: error: redefinition of 'x'
// ERR: error: Parsing failed.
x.value
// CHECK-NEXT: (int) 7

int x = missing;
// ERR: error: use of undeclared identifier 'missing'
// ERR: error: Parsing failed.
x.value
// CHECK-NEXT: (int) 7

int x = 9;
extern int x;
x
// CHECK-NEXT: (int) 9
extern int x = 11;
x
// CHECK-NEXT: (int) 11

auto callable = [] { return 4; };
auto callable = [] { return 8; };
callable()
// CHECK-NEXT: (int) 8

int destroyed = 0;
struct Object { ~Object() { ++destroyed; } };
Object object;
int object = 1;
destroyed
// CHECK-NEXT: (int) 0

static int s = 1;
static int s = 2;
s
// CHECK-NEXT: (int) 2

inline int i = 1;
inline int i = 2;
i
// CHECK-NEXT: (int) 2

int uninitialized;
double uninitialized;
uninitialized
// CHECK-NEXT: (double) 0.0

constexpr int c = 1;
constexpr double c = 2.5;
c
// CHECK-NEXT: (const double) 2.5000000

int a = 1, b = 2;
double a = 3.5, b = 4.5;
a + b
// CHECK-NEXT: (double) 8.0

#include "variable-redefinition.h"
int from_header = 8;
// ERR: error: redefinition of 'from_header'
// ERR: error: Parsing failed.
from_header
// CHECK-NEXT: (int) 7

extern "C" int external;
int external = 1;
int external = 2;
// ERR: error: redefinition of 'external'
// ERR: error: Parsing failed.
external
// CHECK-NEXT: (int) 1

%quit
