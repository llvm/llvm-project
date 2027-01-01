// RUN: rm -rf %t
// RUN: split-file %s %t

// Explicit modules: a module compiled with -stack-protector 2 (strong) can be
// loaded by a TU compiled with -stack-protector 0 (none) and vice versa.
// RUN: %clang_cc1 -x c++ -fmodules -emit-module -fmodule-name=Mod \
// RUN:   -stack-protector 2 %t/module.modulemap -o %t/Mod_ssp.pcm
// RUN: %clang_cc1 -x c++ -fmodules \
// RUN:   -fmodule-map-file=%t/module.modulemap \
// RUN:   -fmodule-file=Mod=%t/Mod_ssp.pcm \
// RUN:   -stack-protector 0 -fsyntax-only -verify %t/use.cpp

// RUN: %clang_cc1 -x c++ -fmodules -emit-module -fmodule-name=Mod \
// RUN:   -stack-protector 0 %t/module.modulemap -o %t/Mod_nossp.pcm
// RUN: %clang_cc1 -x c++ -fmodules \
// RUN:   -fmodule-map-file=%t/module.modulemap \
// RUN:   -fmodule-file=Mod=%t/Mod_nossp.pcm \
// RUN:   -stack-protector 2 -fsyntax-only -verify %t/use.cpp

// Implicit modules: StackProtector is Compatible (not Benign), so differing
// stack-protector levels still produce distinct module cache hashes and
// preserve __SSP_STRONG__ inside the module.
// RUN: %clang_cc1 -x c++ -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache -I%t \
// RUN:   -stack-protector 2 -fsyntax-only %t/implicit.cpp
// RUN: %clang_cc1 -x c++ -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache -I%t \
// RUN:   -stack-protector 0 -fsyntax-only %t/implicit.cpp

//--- module.modulemap
module Mod { header "mod.h" }

//--- mod.h
constexpr int get_ssp_mode() {
#ifdef __SSP_STRONG__
  return 2;
#else
  return 0;
#endif
}

//--- use.cpp
// expected-no-diagnostics
#include "mod.h"
int f() { return get_ssp_mode(); }

//--- implicit.cpp
#include "mod.h"
#ifdef __SSP_STRONG__
static_assert(get_ssp_mode() == 2, "");
#else
static_assert(get_ssp_mode() == 0, "");
#endif
