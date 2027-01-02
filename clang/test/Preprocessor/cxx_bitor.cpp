// RUN: %clang_cc1 -DA=1 -DB=1 -E %s | FileCheck --check-prefix=IF %s
// RUN: %clang_cc1 -DA=0 -DB=1 -E %s | FileCheck --check-prefix=IF %s
// RUN: %clang_cc1 -DA=1 -DB=0 -E %s | FileCheck --check-prefix=IF %s
// RUN: %clang_cc1 -DA=0 -DB=0 -E %s | FileCheck --check-prefix=ELSE %s
// RUN: %clang_cc1 -E %s | FileCheck --check-prefix=ELSE %s

// IF: int a = 37 == 37

// ELSE: int a = 927 == 927

#if A bitor B
#define X 37
#else
#define X 927
#endif

#if A | B
#define Y 37
#else
#define Y 927
#endif

int a = X == Y;
