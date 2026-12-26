// RUN: rm -rf %t
// RUN: split-file %s %t

// A preloaded module that is never imported.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -x c++ -fms-extensions \
// RUN:   -fmodules -fno-implicit-modules \
// RUN:   -emit-module -fmodule-name=RO %t/module.modulemap -o %t/RO.pcm
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -fmodule-file=%t/RO.pcm \
// RUN:   -emit-llvm %t/unimported.cpp -o - | FileCheck %t/unimported.cpp

// A submodule that is not included.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/submodule.cpp -o - | FileCheck %t/submodule.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fsyntax-only -verify %t/visible-later.cpp

// Modules that disagree must not make a mutable variable constant.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/conflict.cpp -o - | FileCheck %t/conflict.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -DREVERSE \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/conflict.cpp -o - | FileCheck %t/conflict.cpp

// A writable section in a submodule that is not included.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/hidden-write.cpp -o - | FileCheck %t/hidden-write.cpp

// Submodules that see each other while building the module.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/siblings.cpp -o - | FileCheck %t/siblings.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -DINCLUDE_B \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/siblings.cpp -o - \
// RUN:   | FileCheck --check-prefix=CHECK-B %t/siblings.cpp

// The global module fragment and non-exported variables of a named module.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -emit-module-interface %t/N.cppm -o %t/N.pcm
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -fmodule-file=N=%t/N.pcm -emit-llvm %t/named.cpp -o - \
// RUN:   | FileCheck %t/named.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -emit-reduced-module-interface %t/N.cppm -o %t/N.reduced.pcm
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -fmodule-file=N=%t/N.reduced.pcm -emit-llvm %t/named.cpp -o - \
// RUN:   | FileCheck %t/named.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -fmodule-file=N=%t/N.pcm -fsyntax-only -verify=full %t/N_impl.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -fmodule-file=N=%t/N.reduced.pcm -fsyntax-only -verify=reduced %t/N_impl.cpp

//--- module.modulemap
module RO { header "ro.h" }
module RW { header "rw.h" }
module Sub {
  module X { header "x.h" }
  module Y { header "y.h" }
  module Z { header "z.h" }
}
module Siblings {
  module A { header "sib_a.h" }
  module B { header "sib_b.h" }
}

//--- ro.h
#pragma section("sec", read)
#pragma section("sec2", read)

//--- rw.h
#pragma section("sec", read, write)

//--- x.h
inline int x;

//--- y.h
#pragma section("sec", read)

//--- z.h
#pragma section("z", read, write)

//--- sib_a.h
__declspec(allocate("implicit")) int implicit = 1;
#pragma section("same", read, write)

//--- sib_b.h
#pragma section("implicit", read)
#pragma section("same", read, write)
inline int sib_b;

//--- unimported.cpp
__declspec(allocate("sec")) int a = 1;
__attribute__((section("sec2"))) int b = 2;
// CHECK-DAG: global i32 1, section "sec"
// CHECK-DAG: global i32 2, section "sec2"

//--- submodule.cpp
#include "x.h"
__declspec(allocate("sec")) int a = 1;
// CHECK: global i32 1, section "sec"

//--- visible-later.cpp
#include "x.h"
#include "y.h"
__attribute__((section("sec"))) int a = 1; // expected-error {{'a' causes a section type conflict with a prior #pragma section}}
// expected-note@y.h:1 {{#pragma entered here}}

//--- conflict.cpp
#ifdef REVERSE
#include "rw.h"
#include "ro.h"
#else
#include "ro.h"
#include "rw.h"
#endif
__declspec(allocate("sec")) int a = 1;
// CHECK: global i32 1, section "sec"

//--- hidden-write.cpp
#include "x.h"
#pragma section("z", read)
__declspec(allocate("z")) int a = 1;
// CHECK: constant i32 1, section "z"

//--- siblings.cpp
#ifdef INCLUDE_B
#include "sib_b.h"
__declspec(allocate("same")) extern const int a = 2;
__declspec(allocate("same")) int b = 3;
#else
#include "sib_a.h"
#endif
// CHECK: global i32 1, section "implicit"
// CHECK-B-DAG: constant i32 2, section "same"
// CHECK-B-DAG: global i32 3, section "same"

//--- N.cppm
module;
#pragma section("sec", read)
export module N;
static int priv __attribute__((section("priv"))) = 1;
export int &get() { return priv; }

//--- named.cpp
import N;
__declspec(allocate("sec")) int a = 1;
__attribute__((section("priv"))) extern const int b = 2;
// CHECK-DAG: global i32 1, section "sec"
// CHECK-DAG: constant i32 2, section "priv"

//--- N_impl.cpp
module N;
// full-note@N.cppm:4 {{declared here}}
const int bad __attribute__((section("priv"))) = 2; // full-error {{'bad' causes a section type conflict with 'priv'}} reduced-error {{'bad' causes a section type conflict with a prior declaration}}
