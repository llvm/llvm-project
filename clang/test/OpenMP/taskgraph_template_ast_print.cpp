// Check no warnings/errors
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -fsyntax-only -verify %s
// expected-no-diagnostics

// Check AST and unparsing
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -ast-dump  %s | FileCheck %s --check-prefix=DUMP
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -ast-print %s | FileCheck %s --check-prefix=PRINT

// Check same results after serialization round-trip
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -emit-pch -o %t %s
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -include-pch %t -ast-dump-all %s | FileCheck %s --check-prefix=DUMP
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -include-pch %t -ast-print    %s | FileCheck %s --check-prefix=PRINT

#ifndef HEADER
#define HEADER

// The directive and its clauses in a template, and again in its instantiation.

// DUMP: FunctionTemplateDecl {{.*}} tmpl
// DUMP: OMPTaskgraphDirective
// DUMP-NEXT: OMPIfClause
// DUMP: OMPNogroupClause
// DUMP: OMPTaskDirective
// PRINT: template <typename T> T tmpl(T c) {
// PRINT: #pragma omp taskgraph if(c) nogroup
// PRINT: #pragma omp task shared(x)

// DUMP: FunctionDecl {{.*}} tmpl 'int (int)'
// DUMP: OMPTaskgraphDirective
// DUMP-NEXT: OMPIfClause
// DUMP: OMPNogroupClause
// DUMP: OMPTaskDirective
// PRINT: template<> int tmpl<int>(int c) {
// PRINT: #pragma omp taskgraph if(c) nogroup
// PRINT: #pragma omp task shared(x)
template <typename T> T tmpl(T c) {
  T x = 0;
#pragma omp taskgraph if(c) nogroup
  {
#pragma omp task shared(x)
    x += c;
  }
  return x;
}

// DUMP: FunctionDecl {{.*}} modifier
// DUMP: OMPTaskgraphDirective
// DUMP-NEXT: OMPIfClause
// PRINT: #pragma omp taskgraph if(taskgraph: n > 0)
int modifier(int n) {
#pragma omp taskgraph if(taskgraph: n > 0)
  {
#pragma omp task
    n++;
  }
  return tmpl(n);
}

#endif
