// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/test.cpp -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fsyntax-only %t/test_rev.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fms-extensions \
// RUN:   -fmodules -fimplicit-module-maps -fmodule-name=M17 \
// RUN:   -fmodules-cache-path=%t/cache17 -emit-llvm %t/impl17.cpp -o - \
// RUN:   | FileCheck --check-prefix=CHECK-IMPL %t/impl17.cpp
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -x c++ -std=c++20 -fms-extensions \
// RUN:   -fmodules -fno-implicit-modules \
// RUN:   -emit-module -fmodule-name=M %t/module.modulemap -o %t/M.pcm
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -x c++ -std=c++20 -fms-extensions \
// RUN:   -fmodules -fno-implicit-modules \
// RUN:   -emit-module -fmodule-name=Imp %t/module.modulemap -o %t/Imp.pcm
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -x c++ -std=c++20 -fms-extensions \
// RUN:   -fmodules -fno-implicit-modules \
// RUN:   -emit-module -fmodule-name=Exp %t/module.modulemap -o %t/Exp.pcm
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -x c++ -std=c++20 -fms-extensions \
// RUN:   -fmodules -fno-implicit-modules -fmodule-file=M=%t/M.pcm \
// RUN:   -emit-module -fmodule-name=Def %t/module.modulemap -o %t/Def.pcm
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fms-extensions \
// RUN:   -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap \
// RUN:   -fmodule-file=M=%t/M.pcm -fmodule-file=Imp=%t/Imp.pcm \
// RUN:   -fmodule-file=Exp=%t/Exp.pcm -fmodule-file=Def=%t/Def.pcm \
// RUN:   -emit-llvm %t/test.cpp -o - | FileCheck %s

//--- module.modulemap
module M { header "m.h" }
module Imp { header "imp.h" }
module Exp { header "exp.h" }
module M17 { header "m17.h" }
module Def { header "def.h" }

//--- m.h
template <typename T>
__attribute__((section(".data$custom"))) inline constinit int var = 1;

#pragma section("rw", read, write)
__declspec(allocate("rw")) int writable = 2;
#pragma section("ro", read)
__declspec(allocate("ro")) int readonly = 3;

#pragma section("prag_rw", read, write)
#pragma section("prag_ro", read)

template <typename T>
extern __attribute__((section(".data$fwd"))) int fwd;
template <typename T>
struct Outer {
  template <typename U>
  static int mv;
};
template <typename T>
extern int part;
template <typename T>
extern __attribute__((section(".data$part"))) int part<T *>;
template <typename T>
extern __attribute__((section(".data$xmod"))) int xmod;

//--- imp.h
__declspec(allocate("merge_sec")) extern const int m_a = 10;

//--- exp.h
#pragma section("merge_sec", read, write)

//--- def.h
#include "m.h"
template <typename T>
inline int xmod = 7;

//--- m17.h
#pragma section("rw17", read, write)
__declspec(allocate("rw17")) int writable17 = 1;
__attribute__((section(".data$attr17"))) int attr17 = 2;

//--- test.cpp
#include "m.h"
#include "imp.h"
#include "exp.h"

// Reference fwd<int> and xmod<int> before their definitions so
// getTemplateInstantiationPattern() resolves to the declaration in M.
using FwdT = decltype(fwd<int>);
using XModT = decltype(xmod<int>);
#include "def.h"
template <typename T>
__attribute__((section(".data$fwd"))) int fwd = 8;
template <typename T>
template <typename U>
__attribute__((section(".data$mv"))) int Outer<T>::mv = 9;
template <typename T>
int part<T *> = 10;

int *get() { return &var<int>; }
void touch(FwdT v, XModT w) {
  fwd<int> = v;
  xmod<int> = w;
  Outer<int>::mv<double> = 1;
  part<int *> = 2;
}
__declspec(allocate("prag_rw")) int p_mut = 4;
__declspec(allocate("prag_rw")) extern const int p_const = 5;
__declspec(allocate("prag_ro")) int p_ro = 6;
// The pragma in exp.h supersedes the implicit read-only section from imp.h.
__declspec(allocate("merge_sec")) int m_c = 11;

// CHECK-DAG: global i32 1, section ".data$custom"
// CHECK-DAG: global i32 2, section "rw"
// CHECK-DAG: constant i32 3, section "ro"
// CHECK-DAG: global i32 4, section "prag_rw"
// CHECK-DAG: constant i32 5, section "prag_rw"
// CHECK-DAG: constant i32 6, section "prag_ro"
// CHECK-DAG: global i32 7, section ".data$xmod"
// CHECK-DAG: global i32 8, section ".data$fwd"
// CHECK-DAG: global i32 9, section ".data$mv"
// CHECK-DAG: global i32 10, section ".data$part"
// CHECK-DAG: global i32 11, section "merge_sec"

//--- impl17.cpp
#include "m17.h"
void set17(int v) { writable17 = v; attr17 = v; }
// CHECK-IMPL-DAG: global i32 1, section "rw17"
// CHECK-IMPL-DAG: global i32 2, section ".data$attr17"

//--- test_rev.cpp
#include "exp.h"
#include "imp.h"
__declspec(allocate("merge_sec")) int m_c = 11;
