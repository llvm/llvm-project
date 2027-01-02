// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-pch -x c-header %t/h.h -o %t/h.pch
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -include-pch %t/h.pch -emit-llvm %t/use.c -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache -include %t/h.h -emit-llvm %t/use.c -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fmodules -fimplicit-module-maps -fmodule-name=h -fmodules-cache-path=%t/cache -include %t/h.h -emit-llvm %t/use.c -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -include-pch %t/h.pch -fsyntax-only -verify %t/conflict.c

//--- module.modulemap
module h { header "h.h" }

//--- h.h
int a __attribute__((section("foo"))) = 1;
int tent __attribute__((section("tent")));

//--- use.c
int b __attribute__((section("foo"))) = 2;
void set(int v) { a = v; tent = v; }

// CHECK-DAG: @a = {{.*}}global i32 1, section "foo"
// CHECK-DAG: @b = {{.*}}global i32 2, section "foo"
// CHECK-DAG: @tent = {{.*}}global i32 0, section "tent"

//--- conflict.c
// expected-note@h.h:1 {{declared here}}
const int c __attribute__((section("foo"))) = 3; // expected-error {{'c' causes a section type conflict with 'a'}}
