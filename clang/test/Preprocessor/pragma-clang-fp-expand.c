// RUN: %clang_cc1 -E %s | FileCheck --check-prefixes=CHECK,NOMS %s
// RUN: %clang_cc1 -E -fms-extensions %s | FileCheck --check-prefixes=CHECK,MS %s
// RUN: %clang_cc1 -E %s | %clang_cc1 -x cpp-output -fsyntax-only -Werror -

// The parser expands macros in the options of '#pragma clang fp', so the
// preprocessed output has to as well.

#define MODE on
#define OPTIONS reassociate(MODE) contract(fast)

// The pragma is recognized before macro expansion, so fp is printed as written.
#define fp not_fp

// CHECK: #pragma clang fp contract(on)
#pragma clang fp contract(MODE)

// CHECK: #pragma clang fp reassociate(on) contract(fast)
#pragma clang fp OPTIONS

// Other clang pragmas are only expanded with -fms-extensions.
// NOMS: #pragma clang not_a_pragma MODE
// MS: #pragma clang not_a_pragma on
#pragma clang not_a_pragma MODE
