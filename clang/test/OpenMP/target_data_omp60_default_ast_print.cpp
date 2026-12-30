// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -verify -ast-print %s | FileCheck %s --check-prefix=PRINT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -verify -ast-dump %s | FileCheck %s --check-prefix=DUMP
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -x c++ -emit-pch -o %t %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -include-pch %t -verify -ast-print %s | FileCheck %s --check-prefix=PRINT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -include-pch %t -verify -ast-dump-all %s | FileCheck %s --check-prefix=DUMP
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -include-pch %t -DBAD -verify=bad -fsyntax-only %s

// expected-no-diagnostics

// From OpenMP 6.0, the block of a 'target data' runs in a task. With
// default(private) or default(firstprivate), Sema gives each variable used in
// the block an implicit private or firstprivate clause, structured bindings
// included.

#ifndef HEADER
#define HEADER

void foo(int);

struct S {
  int a, b;
};

// PRINT-LABEL: void dp(int *p, int x) {
// PRINT:       #pragma omp target data map(tofrom: p[0:1]) default(private)
// DUMP-LABEL:  FunctionDecl {{.*}} dp 'void (int *, int)'
// DUMP:        OMPTargetDataDirective
// DUMP:        OMPDefaultClause
// DUMP-NEXT:   OMPPrivateClause {{.*}} <implicit>
// DUMP-NEXT:   DeclRefExpr {{.*}} ParmVar {{.*}} 'x' 'int'
void dp(int *p, int x) {
#pragma omp target data map(tofrom : p[0:1]) default(private)
  foo(x);
}

// The clause is built when the template is instantiated.
// DUMP-LABEL:  FunctionDecl {{.*}} tmpl_fp 'void (T *, T)'
// DUMP:        OMPDefaultClause
// DUMP-NOT:    OMPFirstprivateClause
// DUMP:        FunctionDecl {{.*}} tmpl_fp 'void (int *, int)' implicit_instantiation
// DUMP:        OMPDefaultClause
// DUMP-NEXT:   OMPFirstprivateClause {{.*}} <implicit>
// DUMP-NEXT:   DeclRefExpr {{.*}} ParmVar {{.*}} 'x' 'int'
template <typename T> void tmpl_fp(T *p, T x) {
#pragma omp target data map(tofrom : p[0:1]) default(firstprivate)
  foo(x);
}

void inst(int *p) { tmpl_fp(p, 1); }

// PRINT-LABEL: void bind(int *p) {
// PRINT:       #pragma omp target data map(tofrom: p[0:1]) default(firstprivate)
// DUMP-LABEL:  FunctionDecl {{.*}} bind 'void (int *)'
// DUMP:        OMPTargetDataDirective
// DUMP:        OMPDefaultClause
// DUMP-NEXT:   OMPFirstprivateClause {{.*}} <implicit>
// DUMP-NEXT:   DeclRefExpr {{.*}} Binding {{.*}} 'a' 'int'
// DUMP-NEXT:   DeclRefExpr {{.*}} Binding {{.*}} 'b' 'int'
void bind(int *p) {
  auto [a, b] = S{1, 2};
#pragma omp target data map(tofrom : p[0:1]) default(firstprivate)
  foo(a + b);
}

// Instantiated only after the PCH is imported, with -DBAD.
template <typename T> void tmpl_none(T *p, T x) {
#pragma omp target data map(tofrom : p[0:1]) default(none)
  foo(x);
}

#else

#ifdef BAD
void bad(int *p) {
  // bad-error@* {{variable 'x' must have explicitly specified data sharing attributes}}
  // bad-note@* {{explicit data sharing attribute requested here}}
  tmpl_none(p, 1); // bad-note {{in instantiation of function template specialization 'tmpl_none<int>' requested here}}
}
#endif

#endif // HEADER
