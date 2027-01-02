// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -fsyntax-only -code-completion-macros -I%t -code-completion-at=%t/main.c:6:1 %t/main.c | FileCheck %s

// CHECK-NOT: OBJ_GUARD_H
// CHECK-DAG: FUNC_GUARD(<#x#>)
// CHECK-DAG: OTHER_MACRO
// CHECK-DAG: va_arg(<#ap#>, <#type#>)

//--- obj_guard.h
#ifndef OBJ_GUARD_H
#define OBJ_GUARD_H
#define OTHER_MACRO 1
#endif

//--- func_guard.h
#ifndef FUNC_GUARD
#define FUNC_GUARD(x) (x)
#endif

//--- main.c
#include "obj_guard.h"
#include "func_guard.h"
#include <stdarg.h>

void test(void) {

}
