// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -triple x86_64-unknown-linux-gnu -ast-dump -ast-dump-filter=ast_ %s | FileCheck %s
// RUN: %clang_cc1 -fopenmp -triple x86_64-unknown-linux-gnu -DCAPTURE_TEST -ast-dump -ast-dump-filter=.capture_expr. %s | FileCheck %s --check-prefix=CAPTURE

#ifndef CAPTURE_TEST

// Keep the test independent of system headers when run with %clang_cc1.
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;

// CHECK-LABEL: FunctionDecl {{.*}} ast_int_teams 'void (int, int)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'int'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'int'
void ast_int_teams(int teams, int limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_int_parallel 'void (int)'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'threads' 'int'
void ast_int_parallel(int threads) {
#pragma omp parallel num_threads(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_unsigned_int_teams 'void (unsigned int, unsigned int)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'unsigned int'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'unsigned int'
void ast_unsigned_int_teams(unsigned int teams, unsigned int limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_unsigned_int_parallel 'void (unsigned int)'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned int' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'threads' 'unsigned int'
void ast_unsigned_int_parallel(unsigned int threads) {
#pragma omp parallel num_threads(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_unsigned_teams 'void (unsigned char, unsigned short)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'unsigned char'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned short' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'unsigned short'
void ast_unsigned_teams(unsigned char teams, unsigned short limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_signed_teams 'void (signed char, short)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'signed char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'signed char'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'short' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'short'
void ast_signed_teams(signed char teams, short limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_wide_teams 'void (unsigned long long, long long)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'unsigned long long'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'long long' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'long long'
void ast_wide_teams(unsigned long long teams, long long limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_alias_teams
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int64_t'{{.*}} <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'int64_t'{{.*}}
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'size_t'{{.*}} <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'size_t'{{.*}}
void ast_alias_teams(int64_t teams, size_t limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_ptrdiff_teams
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'ptrdiff_t'{{.*}} <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'ptrdiff_t'{{.*}}
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'size_t'{{.*}} <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'size_t'{{.*}}
void ast_ptrdiff_teams(ptrdiff_t teams, size_t limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_unsigned_parallel 'void (unsigned char)'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'threads' 'unsigned char'
void ast_unsigned_parallel(unsigned char threads) {
#pragma omp parallel num_threads(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_signed_parallel 'void (signed char)'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'signed char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'threads' 'signed char'
void ast_signed_parallel(signed char threads) {
#pragma omp parallel num_threads(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_wide_parallel 'void (unsigned long long)'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'threads' 'unsigned long long'
void ast_wide_parallel(unsigned long long threads) {
#pragma omp parallel num_threads(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_alias_parallel
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'uint64_t'{{.*}} <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'threads' 'uint64_t'{{.*}}
void ast_alias_parallel(uint64_t threads) {
#pragma omp parallel num_threads(threads)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_int_target 'void (int, int)'
// CHECK: OMPTargetTeamsDirective
// CHECK-NEXT: {{.*}}OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
void ast_int_target(int teams, int limit) {
#pragma omp target teams num_teams(teams) thread_limit(limit)
  {}
}

// CHECK-LABEL: FunctionDecl {{.*}} ast_unsigned_int_target 'void (unsigned int, unsigned int)'
// CHECK: OMPTargetTeamsDirective
// CHECK-NEXT: {{.*}}OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <LValueToRValue>
void ast_unsigned_int_target(unsigned int teams, unsigned int limit) {
#pragma omp target teams num_teams(teams) thread_limit(limit)
  {}
}

// A dependent count is converted only when its type is known. Exercise all
// three clauses, including thread_limit rather than only num_teams.
// CHECK-LABEL: FunctionTemplateDecl {{.*}} ast_template
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'T' lvalue ParmVar {{.*}} 'count' 'T'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'T' lvalue ParmVar {{.*}} 'count' 'T'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} 'T' lvalue ParmVar {{.*}} 'count' 'T'
// CHECK: FunctionDecl {{.*}} ast_template 'void (unsigned long long)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
template <typename T> void ast_template(T count) {
#pragma omp teams num_teams(count) thread_limit(count)
  {}
#pragma omp parallel num_threads(count)
  {}
}
template void ast_template<unsigned long long>(unsigned long long);

enum Count : unsigned char { One = 1 };
struct CountClass {
  operator unsigned short() const;
};

// CHECK-LABEL: FunctionDecl {{.*}} ast_enum_and_class
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'Count'{{.*}} <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'Count'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned short' <UserDefinedConversion>
// CHECK-NEXT: {{.*}}CXXMemberCallExpr {{.*}} 'unsigned short'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned short' <UserDefinedConversion>
// CHECK-NEXT: {{.*}}CXXMemberCallExpr {{.*}} 'unsigned short'
void ast_enum_and_class(Count teams, CountClass limit) {
#pragma omp teams num_teams(teams) thread_limit(limit)
  {}
#pragma omp parallel num_threads(limit)
  {}
}

// Every list element must be converted, including elements after the first.
// CHECK-LABEL: FunctionDecl {{.*}} ast_dims
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'small' 'unsigned char'
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'wide' 'unsigned long long'
// CHECK: OMPThread_limitClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'small' 'unsigned char'
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'wide' 'unsigned long long'
// CHECK: OMPNum_threadsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'small' 'unsigned char'
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'wide' 'unsigned long long'
void ast_dims(unsigned char small, unsigned long long wide) {
#pragma omp teams num_teams(dims(2): small, wide) thread_limit(dims(2): small, wide)
  {}
#pragma omp parallel num_threads(dims(2): small, wide)
  {}
}

// The lower bound is a modifier expression, separate from the upper-bound list.
// Check that both are converted, with the upper bound dumped first.
// CHECK-LABEL: FunctionDecl {{.*}} ast_bounded_teams 'void (unsigned char, unsigned short)'
// CHECK: OMPNum_teamsClause
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned short' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'upper' 'unsigned short'
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned char' <LValueToRValue>
// CHECK-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'lower' 'unsigned char'
void ast_bounded_teams(unsigned char lower, unsigned short upper) {
#pragma omp teams num_teams(lower : upper)
  {}
}

#else

// Clause children refer to captures; their initializers are not included in a
// function's AST dump. Dump the captured declarations separately to verify the
// conversions happen before capture, with the correct source expressions.
// CAPTURE-LABEL: OMPCapturedExprDecl {{.*}} .capture_expr. 'int'
// CAPTURE-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CAPTURE-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned char' <LValueToRValue>
// CAPTURE-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'teams' 'unsigned char'
// CAPTURE-LABEL: OMPCapturedExprDecl {{.*}} .capture_expr. 'int'
// CAPTURE-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CAPTURE-NEXT: {{.*}}ImplicitCastExpr {{.*}} 'unsigned long long' <LValueToRValue>
// CAPTURE-NEXT: {{.*}}DeclRefExpr {{.*}} ParmVar {{.*}} 'limit' 'unsigned long long'
void capture_counts(unsigned char teams, unsigned long long limit) {
#pragma omp target teams num_teams(teams) thread_limit(limit)
  {}
}

#endif
