// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -std=c++11 -ast-dump %s | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -std=c++11 -ast-dump %s | FileCheck %s

// expected-no-diagnostics

struct Count {
  operator int() const;
};

void test_parallel(Count threads) {
#pragma omp parallel num_threads(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_parallel 'void (Count)'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>

void test_parallel_dims(Count first, Count second) {
#pragma omp parallel num_threads(dims(2): first, second)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_parallel_dims 'void (Count, Count)'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>
// CHECK: ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>

void test_teams(Count teams, Count threads) {
#pragma omp teams num_teams(teams) thread_limit(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_teams 'void (Count, Count)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>

void test_teams_dims(Count first, Count second) {
#pragma omp teams num_teams(dims(2): first, second) thread_limit(dims(2): first, second)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_teams_dims 'void (Count, Count)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>
// CHECK: ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>
// CHECK: ImplicitCastExpr {{.*}} 'int' <UserDefinedConversion>

void test_target(Count threads) {
#pragma omp target thread_limit(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_target 'void (Count)'
// CHECK: OMPTargetDirective
// CHECK-NEXT: {{.*}}OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr

void test_target_dims(Count first, Count second) {
#pragma omp target thread_limit(dims(2): first, second)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_target_dims 'void (Count, Count)'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr

void test_target_teams(Count teams, Count threads) {
#pragma omp target teams num_teams(teams) thread_limit(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_target_teams 'void (Count, Count)'
// CHECK: OMPTargetTeamsDirective
// CHECK-NEXT: {{.*}}OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr

void test_target_teams_dims(Count first, Count second) {
#pragma omp target teams num_teams(dims(2): first, second) thread_limit(dims(2): first, second)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} test_target_teams_dims 'void (Count, Count)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'int' lvalue OMPCapturedExpr
