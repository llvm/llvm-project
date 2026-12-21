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

// Check a class temporary with a destructor in the argument (C++20)
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -ast-dump  %s | FileCheck %s --check-prefix=DUMP20
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -ast-print %s | FileCheck %s --check-prefix=PRINT20
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -emit-pch -o %t.cxx20 %s
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -include-pch %t.cxx20 -ast-dump-all %s | FileCheck %s --check-prefix=DUMP20
// RUN: %clang_cc1 -triple x86_64-pc-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -include-pch %t.cxx20 -ast-print    %s | FileCheck %s --check-prefix=PRINT20

#ifndef HEADER
#define HEADER

void mergeable() {
  constexpr int C = 10;

  // DUMP: OMPTaskDirective
  // DUMP-NEXT: OMPMergeableClause
  // PRINT: #pragma omp task mergeable
  #pragma omp task mergeable
  {
  }

  // DUMP: OMPTaskDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // DUMP-NEXT: value: Int 0
  // DUMP-NEXT: CXXBoolLiteralExpr {{.*}} 'bool' false
  // PRINT: #pragma omp task mergeable(false)
  #pragma omp task mergeable(false)
  {
  }

  // DUMP: OMPTaskDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // DUMP-NEXT: value: Int 1
  // DUMP-NEXT: CXXBoolLiteralExpr {{.*}} 'bool' true
  // PRINT: #pragma omp task mergeable(true)
  #pragma omp task mergeable(true)
  {
  }

  // DUMP: OMPTaskDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // DUMP-NEXT: value: Int 1
  // DUMP-NEXT: BinaryOperator {{.*}} 'bool' '>'
  // PRINT: #pragma omp task mergeable(C > 5)
  #pragma omp task mergeable(C > 5)
  {
  }

  // DUMP: OMPTaskLoopDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // DUMP-NEXT: value: Int 0
  // PRINT: #pragma omp taskloop mergeable(false)
  #pragma omp taskloop mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }
}

// The other directives that allow the clause.
void mergeable_directives() {
  // DUMP: OMPTaskLoopSimdDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp taskloop simd mergeable(false)
  #pragma omp taskloop simd mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMasterTaskLoopDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp master taskloop mergeable(false)
  #pragma omp master taskloop mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMasterTaskLoopSimdDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp master taskloop simd mergeable(false)
  #pragma omp master taskloop simd mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPParallelMasterTaskLoopDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp parallel master taskloop mergeable(false)
  #pragma omp parallel master taskloop mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPParallelMasterTaskLoopSimdDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp parallel master taskloop simd mergeable(false)
  #pragma omp parallel master taskloop simd mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMaskedTaskLoopDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp masked taskloop mergeable(false)
  #pragma omp masked taskloop mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPMaskedTaskLoopSimdDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp masked taskloop simd mergeable(false)
  #pragma omp masked taskloop simd mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPParallelMaskedTaskLoopDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp parallel masked taskloop mergeable(false)
  #pragma omp parallel masked taskloop mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }

  // DUMP: OMPParallelMaskedTaskLoopSimdDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: ConstantExpr {{.*}} 'bool'
  // PRINT: #pragma omp parallel masked taskloop simd mergeable(false)
  #pragma omp parallel masked taskloop simd mergeable(false)
  for (int I = 0; I < 10; ++I) {
  }
}

// The argument may depend on a template parameter. It is checked when the
// template is instantiated.
template <bool B> void mergeable_template() {
  // DUMP: OMPTaskDirective
  // DUMP-NEXT: OMPMergeableClause
  // DUMP-NEXT: DeclRefExpr {{.*}} 'bool' NonTypeTemplateParm {{.*}} 'B' 'bool'
  // PRINT: #pragma omp task mergeable(B)
  #pragma omp task mergeable(B)
  {
  }
}

// DUMP: FunctionDecl {{.*}} mergeable_template 'void ()' implicit_instantiation
// DUMP: OMPTaskDirective
// DUMP-NEXT: OMPMergeableClause
// DUMP-NEXT: ConstantExpr {{.*}} 'bool'
// DUMP-NEXT: value: Int 1
// DUMP-NEXT: SubstNonTypeTemplateParmExpr {{.*}} 'bool'
// PRINT: template<> void mergeable_template<true>() {
// PRINT-NEXT: #pragma omp task mergeable(true)
void call_mergeable_template() { mergeable_template<true>(); }

#if __cplusplus >= 202002L
// The argument converts a class temporary with a destructor to bool. Sema
// finishes it as a full expression, so the clause keeps the cleanups.
struct Flag {
  bool Call;
  constexpr explicit operator bool() const { return true; }
  constexpr ~Flag() {}
};

// DUMP20-LABEL: FunctionDecl {{.*}} mergeable_temporary 'void ()'
// DUMP20: OMPTaskDirective
// DUMP20-NEXT: OMPMergeableClause
// DUMP20-NEXT: ConstantExpr {{.*}} 'bool'
// DUMP20-NEXT: value: Int 1
// DUMP20-NEXT: ExprWithCleanups {{.*}} 'bool'
// DUMP20: OMPParallelMaskedTaskLoopDirective
// DUMP20-NEXT: OMPMergeableClause
// DUMP20-NEXT: ConstantExpr {{.*}} 'bool'
// DUMP20-NEXT: value: Int 1
// DUMP20-NEXT: ExprWithCleanups {{.*}} 'bool'
// PRINT20: void mergeable_temporary() {
// PRINT20-NEXT: #pragma omp task mergeable(Flag{false})
// PRINT20: #pragma omp parallel masked taskloop mergeable(Flag{false})
void mergeable_temporary() {
  #pragma omp task mergeable(Flag{false})
  {
  }
  #pragma omp parallel masked taskloop mergeable(Flag{false})
  for (int I = 0; I < 10; ++I) {
  }
}

// PRINT20: #pragma omp task mergeable(Flag{Call})
template <bool Call> void mergeable_temporary_template() {
  #pragma omp task mergeable(Flag{Call})
  {
  }
}

// DUMP20: FunctionDecl {{.*}} mergeable_temporary_template 'void ()' implicit_instantiation
// DUMP20: OMPTaskDirective
// DUMP20-NEXT: OMPMergeableClause
// DUMP20-NEXT: ConstantExpr {{.*}} 'bool'
// DUMP20-NEXT: value: Int 1
// DUMP20-NEXT: ExprWithCleanups {{.*}} 'bool'
// PRINT20: template<> void mergeable_temporary_template<false>() {
// PRINT20-NEXT: #pragma omp task mergeable(Flag{false})
void call_mergeable_temporary_template() { mergeable_temporary_template<false>(); }
#endif

#endif
