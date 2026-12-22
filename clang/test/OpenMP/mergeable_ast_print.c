// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -ast-dump %s | FileCheck %s --check-prefix=DUMP
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -ast-print %s | FileCheck %s --check-prefix=PRINT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -emit-pch -o %t %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -include-pch %t -ast-dump-all %s | FileCheck %s --check-prefix=DUMP
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -include-pch %t -ast-print %s | FileCheck %s --check-prefix=PRINT

// In C, the can_merge argument of 'mergeable' is converted to _Bool, and the
// clause stores its value (OpenMP 6.0, section 6.1).

#ifndef HEADER
#define HEADER

int g;

// DUMP-LABEL: FunctionDecl {{.*}} mergeable_scalar 'void (void)'
void mergeable_scalar(void) {
  // DUMP: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} '_Bool'
  // DUMP-NEXT: value: Int 1
  // DUMP-NEXT: ImplicitCastExpr {{.*}} '_Bool' <FloatingToBoolean>
  // PRINT: #pragma omp task mergeable(3.14)
  #pragma omp task mergeable(3.14) // expected-warning {{implicit conversion from 'double' to '_Bool' changes value from 3.14 to true}}
  ;
  // DUMP: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} '_Bool'
  // DUMP-NEXT: value: Int 0
  // DUMP-NEXT: ImplicitCastExpr {{.*}} '_Bool' <FloatingToBoolean>
  #pragma omp task mergeable(0.0)
  ;
  // DUMP: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} '_Bool'
  // DUMP-NEXT: value: Int 0
  // DUMP-NEXT: ImplicitCastExpr {{.*}} '_Bool' <PointerToBoolean>
  // PRINT: #pragma omp task mergeable((void *)0)
  #pragma omp task mergeable((void *)0)
  ;
  // DUMP: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} '_Bool'
  // DUMP-NEXT: value: Int 1
  // DUMP-NEXT: ImplicitCastExpr {{.*}} '_Bool' <PointerToBoolean>
  // PRINT: #pragma omp task mergeable(&g)
  #pragma omp task mergeable(&g) // expected-warning {{address of 'g' will always evaluate to 'true'}}
  ;
  // DUMP: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} '_Bool'
  // DUMP-NEXT: value: Int 1
  // DUMP-NEXT: ImplicitCastExpr {{.*}} '_Bool' <IntegralToBoolean>
  #pragma omp task mergeable(1)
  ;
}

#endif
