// RUN: %clang_cc1 -std=c++23 -triple arm64-apple-darwin10 -emit-llvm -o - %s | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -std=c++23 -triple arm64-apple-darwin10 -emit-llvm -o - %s | FileCheck %s %}
// RUN: %clang_cc1 -std=c++23 -triple arm64-linux-elf -emit-llvm -o - %s | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -std=c++23 -triple arm64-linux-elf -emit-llvm -o - %s | FileCheck %s %}

// Mangling in a dependent expression
template<class T> void imag_decltype(decltype(__imag__ T()));
template<class T> void real_decltype(decltype(__real__ T()));
template<class T> void extension_decltype(decltype(__extension__ T()));

// Mangling in a non-dependent expression
template<class T> void imag_requires(int) requires (__real__ 1.0 > 0) {}
template<class T> void real_requires(int) requires (__imag__ 1.0i == 1) {}
template<class T> void extension_requires(int) requires (__extension__ 1.0 > 0) {}

auto imag_decltype_ptr = &imag_decltype<int>;
// CHECK: @imag_decltype_ptr = global ptr @_Z13imag_decltypeIiEvDTv18__imag__cvT__EE
auto real_decltype_ptr = &real_decltype<int>;
// CHECK: @real_decltype_ptr = global ptr @_Z13real_decltypeIiEvDTv18__real__cvT__EE
auto extension_decltype_ptr = &extension_decltype<int>;
// CHECK: @extension_decltype_ptr = global ptr @_Z18extension_decltypeIiEvDTcvT__EE
auto imag_requires_ptr = &imag_requires<int>;
// CHECK: @imag_requires_ptr = global ptr @_Z13imag_requiresIiEviQgtv18__real__Ld3ff0000000000000ELi0E
auto real_requires_ptr = &real_requires<int>;
// CHECK: @real_requires_ptr = global ptr @_Z13real_requiresIiEviQeqv18__imag__LCd0000000000000000_3ff0000000000000ELi1E
auto extension_requires_ptr = &extension_requires<int>;
// CHECK: @extension_requires_ptr = global ptr @_Z18extension_requiresIiEviQgtLd3ff0000000000000ELi0E

 
