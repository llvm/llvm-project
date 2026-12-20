// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: split-file %s %t

// RUN: %clang -fsyntax-only -Wall -Wextra -fdiagnostics-format=sarif %t/sarif-diag-in-header.cpp > %t/test-output.json 2>&1 || true
// RUN: cat %t/test-output.json | %normalize_sarif | diff -U1 -b %S/Inputs/expected-sarif/sarif-diag-in-header.cpp.sarif -

//--- header.h
int f() {}

//--- sarif-diag-in-header.cpp
#include "header.h"

int main() {
  return f();
}
