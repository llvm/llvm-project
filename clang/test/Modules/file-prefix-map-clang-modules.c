// Test that -fmodule-serialization-prefix-map (derived by the driver from
// -ffile-prefix-map) does not affect Clang modules, whose relative paths are
// resolved against the module directory, and that it is never applied to the
// paths of imported module files.
//
// UNSUPPORTED: system-windows
//
// RUN: rm -rf %t && split-file %s %t/src && mkdir %t/build && cd %t/build

// Implicit modules, with the module cache under a remapped directory.
// RUN: %clang -fsyntax-only -fmodules -fmodules-cache-path=%t/build/cache \
// RUN:   -I %t/src/mods -I %t/src/inc -ffile-prefix-map=%t/build=. \
// RUN:   %t/src/tu.c

// An explicitly built module that includes a header from outside of its
// directory.
// RUN: cd %t/src && %clang_cc1 -fmodules -emit-module mods/module.modulemap \
// RUN:   -fmodule-name=B -I %t/src/mods -I %t/src/inc \
// RUN:   -fmodule-serialization-prefix-map=%t=. -o %t/build/B.pcm
// RUN: cd %t/src && %clang_cc1 -fmodules -emit-module mods/module.modulemap \
// RUN:   -fmodule-name=A -I %t/src/mods -I %t/src/inc \
// RUN:   -fmodule-file=%t/build/B.pcm \
// RUN:   -fmodule-serialization-prefix-map=%t=. -o %t/build/A.pcm
// RUN: llvm-bcanalyzer -dump -disable-histogram %t/build/A.pcm \
// RUN:   | FileCheck %s --check-prefix=MODULE -DPREFIX=%t
// MODULE-DAG: <INPUT_FILE{{.*}}> blob data = 'a.h'
// MODULE-DAG: <INPUT_FILE{{.*}}> blob data = '[[PREFIX]]/src/inc/outside.h'
// RUN: cd %t/src && %clang_cc1 -fmodules -fmodule-file=%t/build/A.pcm \
// RUN:   -I %t/src/mods -I %t/src/inc \
// RUN:   -fmodule-serialization-prefix-map=%t=. -fsyntax-only tu.c

// A precompiled header that imports implicitly built modules: the paths of its
// source files are remapped, but the paths of the imported module files are
// not, so they are still found.
// RUN: cd %t/build && %clang_cc1 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/build/cache-pch -I %t/src/mods -I %t/src/inc \
// RUN:   -fmodule-serialization-prefix-map=%t=. -emit-pch -o pch.h.pch \
// RUN:   %t/src/pch.h
// RUN: llvm-bcanalyzer -dump -disable-histogram %t/build/pch.h.pch \
// RUN:   | FileCheck %s --check-prefix=PCH
// PCH: <INPUT_FILE{{.*}}> blob data = './src/pch.h'
// RUN: cd %t && %clang_cc1 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/build/cache-pch -I %t/src/mods -I %t/src/inc \
// RUN:   -include-pch build/pch.h.pch -fsyntax-only src/use-pch.c

//--- mods/module.modulemap
module A { header "a.h" export * }
module B { header "b.h" export * }
//--- mods/a.h
#include "b.h"
#include "outside.h"
//--- mods/b.h
int b(void);
//--- inc/outside.h
#ifndef OUTSIDE_H
#define OUTSIDE_H
int outside(void);
#endif
//--- tu.c
#include "a.h"
#include "outside.h" // Triggers deserialization of the header file info.
int x(void) { return b() + outside(); }
//--- pch.h
#include "a.h"
//--- use-pch.c
int y(void) { return b() + outside(); }
