// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c17 -ast-dump %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,C --implicit-check-not=NonNullIfNonZeroAttr
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x c++ -ast-dump %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,CXX --implicit-check-not=NonNullIfNonZeroAttr

// The buffer of snprintf and vsnprintf is marked NonNullIfNonZero in
// Builtins.td. Check that a declaration gets the implicit attribute for it
// once, however many times it is redeclared, and that a declaration which
// already has the attribute for the buffer does not get another one.

typedef __SIZE_TYPE__ size_t;

#ifdef __cplusplus
extern "C" {
#endif

// In C, the first declaration follows an implicit declaration of the builtin.
// C: FunctionDecl {{.*}} implicit snprintf
// C: NonNullIfNonZeroAttr {{.*}} Implicit 1 2
// C: FunctionDecl {{.*}} prev {{.*}} snprintf
// C: NonNullIfNonZeroAttr {{.*}} Inherited Implicit 1 2
// CXX: FunctionDecl {{.*}} snprintf
// CXX: NonNullIfNonZeroAttr {{.*}} Implicit 1 2
int snprintf(char *, size_t, const char *, ...);

// CHECK: FunctionDecl {{.*}} prev {{.*}} snprintf
// CHECK: NonNullIfNonZeroAttr {{.*}} Inherited Implicit 1 2
int snprintf(char *, size_t, const char *, ...);

// C: FunctionDecl {{.*}} implicit vsnprintf
// C: NonNullIfNonZeroAttr {{.*}} Implicit 1 2
// C: FunctionDecl {{.*}} prev {{.*}} vsnprintf
// C-DAG: NonNullIfNonZeroAttr {{.*}} Inherited Implicit 1 2
// C-DAG: NonNullIfNonZeroAttr {{.*}} <line:[[@LINE+4]]:{{.*}}> 1 2
// CXX: FunctionDecl {{.*}} vsnprintf
// CXX: NonNullIfNonZeroAttr {{.*}} <line:[[@LINE+2]]:{{.*}}> 1 2
int vsnprintf(char *, size_t, const char *, __builtin_va_list)
    __attribute__((nonnull_if_nonzero(1, 2)));

// CHECK: FunctionDecl {{.*}} prev {{.*}} vsnprintf
// C-DAG: NonNullIfNonZeroAttr {{.*}} Inherited Implicit 1 2
// C-DAG: NonNullIfNonZeroAttr {{.*}} Inherited 1 2
// CXX: NonNullIfNonZeroAttr {{.*}} Inherited 1 2
int vsnprintf(char *, size_t, const char *, __builtin_va_list);

#ifndef __cplusplus
// A declaration without a prototype takes its parameters from the builtin.
// C: FunctionDecl {{.*}} prev {{.*}} vsnprintf
// C-DAG: NonNullIfNonZeroAttr {{.*}} Inherited Implicit 1 2
// C-DAG: NonNullIfNonZeroAttr {{.*}} Inherited 1 2
int vsnprintf();
#endif

#ifdef __cplusplus
}
#endif
