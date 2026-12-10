// RUN: %clang_cc1 -fsyntax-only -fdiagnostics-format sarif %s > %t 2>&1 || true
// RUN: cat %t | %normalize_sarif | diff -U1 -b %S/Inputs/expected-sarif/sarif-target-file-no-diagnostics.cpp.sarif -

void f();
