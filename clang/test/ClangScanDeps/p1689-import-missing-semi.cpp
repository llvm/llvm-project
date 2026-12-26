// A missing ';' after a header-unit import is diagnosed during parsing, not
// preprocessing; dependency scanning ignores the directive-scanner error and
// falls back to scanning the original source without crashing.
//
// RUN: rm -rf %t
// RUN: split-file %s %t
//
// RUN: clang-scan-deps -format=p1689 --mode=preprocess-dependency-directives \
// RUN:   -- %clang++ -std=c++20 -I%t -c %t/test.cpp -o %t/test.o \
// RUN:      -MT %t/test.o.ddi -MD -MF %t/test.d \
// RUN:   | FileCheck %s
// RUN: cat %t/test.d | sed 's:\\\\\?:/:g' | FileCheck %s -DPREFIX=%/t --check-prefix=CHECK-MAKE
//
// CHECK:      "requires": [
// CHECK-NEXT:   {
// CHECK-NEXT:     "logical-name": "std.compat"
//
// CHECK-MAKE: [[PREFIX]]/test.o.ddi:
// CHECK-MAKE:   [[PREFIX]]/test.cpp
// CHECK-MAKE:   [[PREFIX]]/b.h
//
//--- a.h
//--- b.h
//--- test.cpp
import std.compat;
import <a.h>

#include <b.h>
