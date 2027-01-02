// Test this without pch.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -O2 -disable-llvm-passes -include %s -verify -emit-llvm -o - %s | FileCheck %s

// Test with pch.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -O2 -emit-pch -o %t %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -O2 -disable-llvm-passes -include-pch %t -verify -emit-llvm -o - %s | FileCheck %s

// expected-no-diagnostics

#ifndef HEADER
#define HEADER

#pragma optimize("", off)

#else

int a(int x) { return x; }
// CHECK: define {{.*}}@a({{.*}} [[OFF:#[0-9]+]]

#pragma optimize("", on)

int b(int x) { return x; }
// CHECK: define {{.*}}@b({{.*}} [[ON:#[0-9]+]]

// CHECK: attributes [[OFF]] = {{{.*}}noinline{{.*}}optnone{{.*}}}
// CHECK-NOT: attributes [[ON]] = {{{.*}}optnone{{.*}}}

#endif
