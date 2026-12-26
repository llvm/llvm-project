// RUN: %clang_cc1 -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,NOACC %s
// RUN: %clang_cc1 -fms-extensions -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,NOACC %s
// RUN: %clang_cc1 -fopenacc -E %s | FileCheck --strict-whitespace --check-prefixes=CHECK,ACC %s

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
// CHECK: {{^}}#pragma STDC FENV_ROUND FE_UPWARD{{$}}
