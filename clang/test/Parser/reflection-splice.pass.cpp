// RUN: %clang_cc1 %s -std=c++26 -freflection -fsyntax-only -verify
// RUN: %clang_cc1 %s -std=c++26 -freflection -fexperimental-new-constant-interpreter -fsyntax-only -verify
// expected-no-diagnostics

using info = decltype(^^int);

using T0 = [:^^int:];
using T1 = [:^^void:];
using T2 = [:^^bool:];
using T3 = [:^^char:];
using T4 = [:^^signed char:];
using T5 = [:^^unsigned char:];
using T6 = [:^^short:];
using T7 = [:^^unsigned short:];
using T8 = [:^^unsigned int:];
using T9 = [:^^long:];
using T10 = [:^^unsigned long:];
using T11 = [:^^long long:];
using T12 = [:^^unsigned long long:];
using T13 = [:^^float:];
using T14 = [:^^double:];
using T15 = [:^^decltype(nullptr):];
using T16 = typename [:^^int:];
using T17 = typename [:^^float:];
using T18 = [:^^info:];
