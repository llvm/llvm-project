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

void taskgraph_clauses() {
  int A = 1;

  // --- graph_id clause ---

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_idClause
  // DUMP-NEXT: IntegerLiteral {{.*}} 'int' 0
  // PRINT: #pragma omp taskgraph graph_id(0)
  #pragma omp taskgraph graph_id(0)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_idClause
  // DUMP-NEXT: IntegerLiteral {{.*}} 'int' 42
  // PRINT: #pragma omp taskgraph graph_id(42)
  #pragma omp taskgraph graph_id(42)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_idClause
  // DUMP: BinaryOperator {{.*}} 'int' '+'
  // DUMP-NEXT: ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
  // DUMP-NEXT: DeclRefExpr {{.*}} 'int' lvalue Var {{.*}} 'A' 'int'
  // DUMP-NEXT: IntegerLiteral {{.*}} 'int' 10
  // PRINT: #pragma omp taskgraph graph_id(A + 10)
  #pragma omp taskgraph graph_id(A + 10)
  {}

  // --- graph_reset clause ---

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_resetClause
  // DUMP-NEXT: CXXBoolLiteralExpr {{.*}} 'bool' false
  // PRINT: #pragma omp taskgraph graph_reset(false)
  #pragma omp taskgraph graph_reset(false)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_resetClause
  // DUMP-NEXT: CXXBoolLiteralExpr {{.*}} 'bool' true
  // PRINT: #pragma omp taskgraph graph_reset(true)
  #pragma omp taskgraph graph_reset(true)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_resetClause
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // DUMP-NEXT: ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
  // DUMP-NEXT: DeclRefExpr {{.*}} 'int' lvalue Var {{.*}} 'A' 'int'
  // DUMP-NEXT: IntegerLiteral {{.*}} 'int' 5
  // PRINT: #pragma omp taskgraph graph_reset(A > 5)
  #pragma omp taskgraph graph_reset(A > 5)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_resetClause
  // PRINT: #pragma omp taskgraph graph_reset
  #pragma omp taskgraph graph_reset
  {}

  // --- Combinations using both clauses ---

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_idClause
  // DUMP: OMPGraph_resetClause
  // PRINT: #pragma omp taskgraph graph_id(1) graph_reset(true)
  #pragma omp taskgraph graph_id(1) graph_reset(true)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_resetClause
  // DUMP: OMPGraph_idClause
  // PRINT: #pragma omp taskgraph graph_reset(false) graph_id(2)
  #pragma omp taskgraph graph_reset(false) graph_id(2)
  {}
}

// --- Clauses with template-dependent arguments ---

// DUMP: FunctionTemplateDecl {{.*}} taskgraph_clauses_template
// PRINT: template <typename T, int N, bool B> void taskgraph_clauses_template(T Arg) {
template <typename T, int N, bool B>
void taskgraph_clauses_template(T Arg) {
  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_idClause
  // DUMP-NEXT: DeclRefExpr {{.*}} 'int' NonTypeTemplateParm {{.*}} 'N' 'int'
  // PRINT: #pragma omp taskgraph graph_id(N)
  #pragma omp taskgraph graph_id(N)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_idClause
  // DUMP-NEXT: BinaryOperator {{.*}} '<dependent type>' '+'
  // DUMP-NEXT: DeclRefExpr {{.*}} 'T' lvalue ParmVar {{.*}} 'Arg' 'T'
  // DUMP-NEXT: DeclRefExpr {{.*}} 'int' NonTypeTemplateParm {{.*}} 'N' 'int'
  // DUMP: OMPGraph_resetClause
  // DUMP-NEXT: DeclRefExpr {{.*}} 'bool' NonTypeTemplateParm {{.*}} 'B' 'bool'
  // PRINT: #pragma omp taskgraph graph_id(Arg + N) graph_reset(B)
  #pragma omp taskgraph graph_id(Arg + N) graph_reset(B)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_resetClause
  // DUMP-NEXT: BinaryOperator {{.*}} '<dependent type>' '>'
  // DUMP-NEXT: DeclRefExpr {{.*}} 'T' lvalue ParmVar {{.*}} 'Arg' 'T'
  // DUMP-NEXT: DeclRefExpr {{.*}} 'int' NonTypeTemplateParm {{.*}} 'N' 'int'
  // PRINT: #pragma omp taskgraph graph_reset(Arg > N)
  #pragma omp taskgraph graph_reset(Arg > N)
  {}

  // DUMP: OMPTaskgraphDirective
  // DUMP: OMPGraph_resetClause
  // PRINT: #pragma omp taskgraph graph_reset
  #pragma omp taskgraph graph_reset
  {}
}

// The instantiation, with the template arguments substituted.

// DUMP: FunctionDecl {{.*}} taskgraph_clauses_template 'void (int)' implicit_instantiation
// PRINT: template<> void taskgraph_clauses_template<int, 7, true>(int Arg) {

// DUMP: OMPTaskgraphDirective
// DUMP: OMPGraph_idClause
// DUMP-NEXT: SubstNonTypeTemplateParmExpr {{.*}} 'int'
// DUMP-NEXT: NonTypeTemplateParmDecl {{.*}} 'int' depth 0 index 1 N
// DUMP-NEXT: IntegerLiteral {{.*}} 'int' 7
// PRINT: #pragma omp taskgraph graph_id(7)

// DUMP: OMPTaskgraphDirective
// DUMP: OMPGraph_idClause
// DUMP-NEXT: BinaryOperator {{.*}} 'int' '+'
// DUMP-NEXT: ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// DUMP-NEXT: DeclRefExpr {{.*}} 'int' lvalue ParmVar {{.*}} 'Arg' 'int'
// DUMP: IntegerLiteral {{.*}} 'int' 7
// DUMP: OMPGraph_resetClause
// DUMP-NEXT: SubstNonTypeTemplateParmExpr {{.*}} 'bool'
// DUMP-NEXT: NonTypeTemplateParmDecl {{.*}} 'bool' depth 0 index 2 B
// DUMP-NEXT: CXXBoolLiteralExpr {{.*}} 'bool' true
// PRINT: #pragma omp taskgraph graph_id(Arg + 7) graph_reset(true)

// DUMP: OMPTaskgraphDirective
// DUMP: OMPGraph_resetClause
// DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
// DUMP-NEXT: ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// DUMP-NEXT: DeclRefExpr {{.*}} 'int' lvalue ParmVar {{.*}} 'Arg' 'int'
// DUMP: IntegerLiteral {{.*}} 'int' 7
// PRINT: #pragma omp taskgraph graph_reset(Arg > 7)

// DUMP: OMPTaskgraphDirective
// DUMP: OMPGraph_resetClause
// PRINT: #pragma omp taskgraph graph_reset

void taskgraph_clauses_instantiate() {
  taskgraph_clauses_template<int, 7, true>(3);
}
#endif
