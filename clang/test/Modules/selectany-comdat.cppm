// Check that an imported selectany variable is not in a COMDAT.

// RUN: split-file %s %t
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc -fdeclspec \
// RUN:   %t/m.cppm -emit-module-interface -o %t/m.pcm
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc -fdeclspec \
// RUN:   %t/m.pcm -emit-llvm -o - | FileCheck %t/m.cppm
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc -fdeclspec \
// RUN:   %t/use.cpp -fmodule-file=m=%t/m.pcm -emit-llvm -o - \
// RUN:   | FileCheck %t/use.cpp

//--- m.cppm
module;
__declspec(selectany) extern const int value = 42;
export module m;
export inline const int *get() { return &value; }

// CHECK: @"?value@@3HB" = weak_odr dso_local constant i32 42, comdat, align 4

//--- use.cpp
import m;
const int *use() { return get(); }

// CHECK: @"?value@@3HB" = available_externally dso_local constant i32 42, align 4
