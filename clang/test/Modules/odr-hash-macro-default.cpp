// RUN: rm -rf %t && split-file %s %t
// RUN: not %clang_cc1 -std=c++17 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache -I%t %t/use.cpp -fsyntax-only \
// RUN:   2>&1 | FileCheck %s

// Macro filtering in the opt-in linker checker must not change the default
// module ODR hash. These macro-expanded member initializers still differ.
// CHECK: 'MacroDefinition' has different definitions in different modules
// CHECK: field 'value'

//--- module.modulemap
module First { header "first.h" }
module Second { header "second.h" }

//--- first.h
#define ODR_VALUE 1
struct MacroDefinition { int value = ODR_VALUE; };
#undef ODR_VALUE

//--- second.h
#define ODR_VALUE 2
struct MacroDefinition { int value = ODR_VALUE; };
#undef ODR_VALUE

//--- use.cpp
#include "first.h"
#include "second.h"
int use() { return MacroDefinition{}.value; }
