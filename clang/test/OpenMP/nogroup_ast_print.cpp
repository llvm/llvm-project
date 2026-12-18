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

void nogroup() {
  int A = 1;

  // DUMP: OMPTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // PRINT: #pragma omp taskloop nogroup
  #pragma omp taskloop nogroup
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: CXXBoolLiteralExpr {{.*}} 'bool' false
  // PRINT: #pragma omp taskloop nogroup(false)
  #pragma omp taskloop nogroup(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: CXXBoolLiteralExpr {{.*}} 'bool' true
  // PRINT: #pragma omp taskloop nogroup(true)
  #pragma omp taskloop nogroup(true)
  for (int I = 0; I < 10; ++I) {
  }

  // The argument need not be a constant.
  // DUMP: OMPTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // DUMP-NEXT: ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
  // DUMP-NEXT: DeclRefExpr {{.*}} 'int' lvalue Var {{.*}} 'A' 'int'
  // DUMP-NEXT: IntegerLiteral {{.*}} 'int' 5
  // PRINT: #pragma omp taskloop nogroup(A > 5)
  #pragma omp taskloop nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }
}

// The other directives that allow the clause.
void nogroup_directives() {
  int A = 1;

  // DUMP: OMPTaskLoopSimdDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // PRINT: #pragma omp taskloop simd nogroup(A > 5)
  #pragma omp taskloop simd nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMasterTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // PRINT: #pragma omp master taskloop nogroup(A > 5)
  #pragma omp master taskloop nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMasterTaskLoopSimdDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // PRINT: #pragma omp master taskloop simd nogroup(A > 5)
  #pragma omp master taskloop simd nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // On the four parallel forms, Sema captures the argument, as for 'final'.
  // The clause refers to the helper, and the parallel region captures the
  // helper: it is the last child of the CapturedStmt.
  // DUMP: OMPParallelMasterTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: ImplicitCastExpr {{.*}} 'bool' <LValueToRValue>
  // DUMP-NEXT: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // DUMP: CapturedStmt
  // DUMP: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // PRINT: #pragma omp parallel master taskloop nogroup(A > 5)
  #pragma omp parallel master taskloop nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPParallelMasterTaskLoopSimdDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: ImplicitCastExpr {{.*}} 'bool' <LValueToRValue>
  // DUMP-NEXT: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // DUMP: CapturedStmt
  // DUMP: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // PRINT: #pragma omp parallel master taskloop simd nogroup(A > 5)
  #pragma omp parallel master taskloop simd nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMaskedTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // PRINT: #pragma omp masked taskloop nogroup(A > 5)
  #pragma omp masked taskloop nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMaskedTaskLoopSimdDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // PRINT: #pragma omp masked taskloop simd nogroup(A > 5)
  #pragma omp masked taskloop simd nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPParallelMaskedTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: ImplicitCastExpr {{.*}} 'bool' <LValueToRValue>
  // DUMP-NEXT: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // DUMP: CapturedStmt
  // DUMP: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // PRINT: #pragma omp parallel masked taskloop nogroup(A > 5)
  #pragma omp parallel masked taskloop nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPParallelMaskedTaskLoopSimdDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: ImplicitCastExpr {{.*}} 'bool' <LValueToRValue>
  // DUMP-NEXT: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // DUMP: CapturedStmt
  // DUMP: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
  // PRINT: #pragma omp parallel masked taskloop simd nogroup(A > 5)
  #pragma omp parallel masked taskloop simd nogroup(A > 5)
  for (int I = 0; I < 10; ++I) {
  }
}

// The argument may depend on a template parameter. It is checked when the
// template is instantiated.
template <class T> void nogroup_template(T V) {
  // DUMP: OMPTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: DeclRefExpr {{.*}} 'T' lvalue ParmVar {{.*}} 'V' 'T'
  // PRINT: #pragma omp taskloop nogroup(V)
  #pragma omp taskloop nogroup(V)
  for (int I = 0; I < 10; ++I) {
  }
}

// DUMP: FunctionDecl {{.*}} nogroup_template 'void (int)' implicit_instantiation
// DUMP: OMPTaskLoopDirective
// DUMP-NEXT: OMPNogroupClause
// DUMP-NEXT: ImplicitCastExpr {{.*}} 'bool' <IntegralToBoolean>
// DUMP-NEXT: ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// DUMP-NEXT: DeclRefExpr {{.*}} 'int' lvalue ParmVar {{.*}} 'V' 'int'
// PRINT: template<> void nogroup_template<int>(int V) {
// PRINT-NEXT: #pragma omp taskloop nogroup(V)
void call_nogroup_template() { nogroup_template(1); }

// On a parallel form, the template keeps the dependent argument and has no
// capture. The instantiation captures the argument.
template <class T> void nogroup_parallel_template(T V) {
  // DUMP: OMPParallelMaskedTaskLoopDirective
  // DUMP-NEXT: OMPNogroupClause
  // DUMP-NEXT: DeclRefExpr {{.*}} 'T' lvalue ParmVar {{.*}} 'V' 'T'
  // DUMP-NOT: '.capture_expr.'
  // PRINT: #pragma omp parallel masked taskloop nogroup(V)
  #pragma omp parallel masked taskloop nogroup(V)
  for (int I = 0; I < 10; ++I) {
  }
}

// DUMP: FunctionDecl {{.*}} nogroup_parallel_template 'void (int)' implicit_instantiation
// DUMP: OMPParallelMaskedTaskLoopDirective
// DUMP-NEXT: OMPNogroupClause
// DUMP-NEXT: ImplicitCastExpr {{.*}} 'bool' <LValueToRValue>
// DUMP-NEXT: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
// DUMP: CapturedStmt
// DUMP: DeclRefExpr {{.*}} 'bool' lvalue OMPCapturedExpr {{.*}} '.capture_expr.' 'bool'
// PRINT: template<> void nogroup_parallel_template<int>(int V) {
// PRINT-NEXT: #pragma omp parallel masked taskloop nogroup(V)
void call_nogroup_parallel_template() { nogroup_parallel_template(1); }

#endif
