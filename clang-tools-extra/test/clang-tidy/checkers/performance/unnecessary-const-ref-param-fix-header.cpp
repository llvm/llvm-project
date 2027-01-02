// The fix-it rewrites the declarations in a header together with the
// definition.

// RUN: rm -rf %t && mkdir -p %t
// RUN: cp %S/Inputs/unnecessary-const-ref-param/declarations.h \
// RUN:   %S/Inputs/unnecessary-const-ref-param/view.h %t
// RUN: cp %s %t/main.cpp
// RUN: clang-tidy %t/main.cpp -fix \
// RUN:   -checks='-*,performance-unnecessary-const-ref-param' \
// RUN:   -header-filter='.*' \
// RUN:   -config="{CheckOptions: {performance-unnecessary-const-ref-param.ValueTypes: '^::View$'}}" \
// RUN:   -- -I %t | FileCheck %s -check-prefix=MESSAGES \
// RUN:   -implicit-check-not='{{warning|error}}:'
// RUN: FileCheck %s -input-file=%t/declarations.h -check-prefix=HEADER
// RUN: FileCheck %s -input-file=%t/main.cpp -check-prefix=MAIN

#include "declarations.h"

// MESSAGES-DAG: declarations.h:9:40: warning: the parameter 'V' of type 'View'
// MESSAGES-DAG: main.cpp:[[@LINE+7]]:27: warning: the parameter 'V' of type 'View'
// MESSAGES-DAG: main.cpp:[[@LINE+7]]:32: warning: the parameter 'V' of type 'View'

// HEADER: void function(View V);
// HEADER: void method(View V) const;
// HEADER: static void inlineMethod(View V) {}

void function(const View &V) {}
void Class::method(const View &V) const {}

// MAIN: {{^}}void function(View V) {}
// MAIN: {{^}}void Class::method(View V) const {}
