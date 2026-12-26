// RUN: %clang_cc1 -std=c++26 -freflection -ast-print %s | FileCheck %s

using info = decltype(^^int);
// CHECK: using info = decltype(^^int);

using A = [:^^int:];
// CHECK: using A = typename [: ^^int :];

const [:^^int:] x = 1;
// CHECK: const typename [: ^^int :] x = 1;

void f(typename [:^^int:] x, typename [:^^double:] y);
// CHECK: void f(typename [: ^^int :] x, typename [: ^^double :] y);
