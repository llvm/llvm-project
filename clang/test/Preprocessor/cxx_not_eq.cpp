// RUN: %clang_cc1 -DA=1 -DB=1 -E %s | FileCheck --check-prefix=ELSE %s
// RUN: %clang_cc1 -E %s | FileCheck --check-prefix=ELSE %s
// RUN: %clang_cc1 -DA=1 -DB=2 -E %s | FileCheck --check-prefix=IF %s

// ELSE: int a = 927 == 927

// IF: int a = 37 == 37

#if A not_eq B
#define X 37
#else
#define X 927
#endif

#if A != B
#define Y 37
#else
#define Y 927
#endif

int a = X == Y;
