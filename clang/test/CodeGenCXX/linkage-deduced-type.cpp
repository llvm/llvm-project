// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu -emit-llvm -o - %s -verify | FileCheck %s

// Whether a variable has C language linkage, and so whether these pragmas
// apply to it, is decided once its type is deduced: a decltype(auto) variable
// initialized from a const lvalue is const, and has internal linkage. 'x' and
// 'y' must be treated alike.

const int ci = 1;

#pragma weak wx // expected-warning {{weak identifier 'wx' never declared}}
#pragma weak wy // expected-warning {{weak identifier 'wy' never declared}}
extern "C" { decltype(auto) wx = ci; }
extern "C" { const int wy = ci; }
const int *pwx = &wx, *pwy = &wy;
// CHECK-DAG: @_ZL2wx = internal constant i32 1
// CHECK-DAG: @_ZL2wy = internal constant i32 1

#pragma redefine_extname rx rxx
#pragma redefine_extname ry ryy
extern "C" { decltype(auto) rx = ci; } // expected-warning {{#pragma redefine_extname is applicable to external C declarations only; not applied to variable 'rx'}}
extern "C" { const int ry = ci; } // expected-warning {{#pragma redefine_extname is applicable to external C declarations only; not applied to variable 'ry'}}
const int *prx = &rx, *pry = &ry;
// CHECK-DAG: @_ZL2rx = internal constant i32 1
// CHECK-DAG: @_ZL2ry = internal constant i32 1

// A non-const 'decltype(auto)' variable keeps its C language linkage.
#pragma weak ew
#pragma redefine_extname er err
extern "C" { decltype(auto) ew = 1; }
extern "C" { decltype(auto) er = 1; }
// CHECK-DAG: @ew = weak global i32 1
// CHECK-DAG: @err = global i32 1
