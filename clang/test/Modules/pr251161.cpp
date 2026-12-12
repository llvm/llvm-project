// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: split-file %s %t
// RUN: cd %t
//
// RUN: %clang_cc1 -std=c++20 -triple %itanium_abi_triple -xc++-user-header \
// RUN:   -emit-header-unit -fmodule-name=imported.h imported.h -o imported.pcm
// RUN: %clang_cc1 -std=c++20 -triple %itanium_abi_triple \
// RUN:   -Wno-experimental-header-units -fmodule-map-file=module.modulemap \
// RUN:   -fmodule-file=imported.h=imported.pcm use-header-unit.cpp \
// RUN:   -emit-llvm -o - | FileCheck %s
//
// RUN: %clang_cc1 -std=c++20 -triple %itanium_abi_triple -fmodules \
// RUN:   -fno-implicit-modules -xc++ -emit-module -fmodule-name=imported.h \
// RUN:   module.modulemap -o clang-module.pcm
// RUN: %clang_cc1 -std=c++20 -triple %itanium_abi_triple -fmodules \
// RUN:   -fno-implicit-modules -fmodule-map-file=module.modulemap \
// RUN:   -fmodule-file=imported.h=clang-module.pcm use-clang-module.cpp \
// RUN:   -emit-llvm -o - | FileCheck %s

// A variable with a deduced type gets its definition when it is instantiated,
// before anything requires that definition. When the same definition is later
// loaded from a header-like module, the imported definition is demoted, and the
// local one must still be emitted for the module's code that uses it.

//--- header.h
#pragma once

template <int N> constexpr auto v = N;

template <int N>
struct S {
  static constexpr auto x = N;
  const int &get() { return x; }
  const int &getv() { return v<N>; }
};

inline int use() { return S<0>().get() + S<0>().getv(); }

//--- imported.h
#pragma once
#include "header.h"

//--- module.modulemap
module "imported.h" {
  header "imported.h"
  export *
}

//--- use-header-unit.cpp
#include "header.h"
using T = decltype(v<0>);
import "imported.h";

int main() { return use(); }

//--- use-clang-module.cpp
#include "header.h"
using T = decltype(v<0>);
#include "imported.h"

int main() { return use(); }

// CHECK-DAG: @_ZN1SILi0EE1xE = linkonce_odr {{.*}}constant i32 0
// CHECK-DAG: @_Z1vILi0EE = linkonce_odr {{.*}}constant i32 0
