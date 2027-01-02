// RUN: %clang_cc1 -DA -DB -E %s | FileCheck --check-prefix=IF %s
// RUN: %clang_cc1 -DA -E %s | FileCheck --check-prefix=ELSE %s
// RUN: %clang_cc1 -DB -E %s | FileCheck --check-prefix=ELSE %s
// RUN: %clang_cc1 -E %s | FileCheck --check-prefix=ELSE %s

// IF: int a = 37 == 37

// ELSE: int a = 927 == 927

#if defined(A) and defined(B)
#define X 37
#else
#define X 927
#endif

#if defined(A) && defined(B)
#define Y 37
#else
#define Y 927
#endif

int a = X == Y;
