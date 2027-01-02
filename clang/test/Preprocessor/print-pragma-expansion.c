// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,NOACC,STRICTFP %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fms-extensions -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,NOACC,STRICTFP %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenacc -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,ACC,STRICTFP %s
// RUN: %clang_cc1 -triple armv7-unknown-linux-gnueabihf -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,NOACC,NOSTRICTFP %s
// RUN: %clang_cc1 -triple armv7-unknown-linux-gnueabihf -fexperimental-strict-floating-point -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,NOACC,STRICTFP %s

#define SYMBOL_NAME(x) x
#define N 4
#define SYM wsym
#define SWITCH ON
#define RM FE_UPWARD

#pragma redefine_extname foo_c SYMBOL_NAME(foo)
// CHECK: {{^}}#pragma redefine_extname foo_c foo{{$}}

#define redefine_extname BAD
#pragma redefine_extname bar_c bar
// CHECK: {{^}}#pragma redefine_extname bar_c bar{{$}}
#undef redefine_extname

#pragma weak SYM
// CHECK: {{^}}#pragma weak wsym{{$}}

#pragma pack(N)
// CHECK: {{^}}#pragma pack(4){{$}}

#pragma acc parallel num_gangs(N)
// NOACC: {{^}}#pragma acc parallel num_gangs(N){{$}}
// ACC: {{^}}#pragma acc parallel num_gangs(4){{$}}

#pragma STDC FP_CONTRACT SWITCH
// CHECK: {{^}}#pragma STDC FP_CONTRACT SWITCH{{$}}

#pragma STDC FLOAT_CONST_DECIMAL64 SWITCH
// CHECK: {{^}}#pragma STDC FLOAT_CONST_DECIMAL64 SWITCH{{$}}

#pragma STDC FENV_ROUND RM
// STRICTFP: {{^}}#pragma STDC FENV_ROUND FE_UPWARD{{$}}
// NOSTRICTFP: {{^}}#pragma STDC FENV_ROUND RM{{$}}
