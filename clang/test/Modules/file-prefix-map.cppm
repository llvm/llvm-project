// Test that -fmodule-serialization-prefix-map (derived by the driver from
// -ffile-prefix-map) remaps the paths serialized into module files,
// making them independent of the build directory.
//
// RUN: rm -rf %t
// RUN: split-file %s %t/a
// RUN: split-file %s %t/b

// Without a prefix map, absolute paths are stored.
// RUN: cd %t/a && %clang_cc1 -std=c++20 -emit-module-interface src/dep.cppm \
// RUN:   -I %t/a/src/inc -o dep-abs.pcm
// RUN: llvm-bcanalyzer -dump -disable-histogram %t/a/dep-abs.pcm \
// RUN:   | FileCheck %s --check-prefix=ABS -DPREFIX=%t
// ABS: <ORIGINAL_FILE{{.*}}> blob data = '[[PREFIX]]{{[/\\]}}a{{[/\\]}}src{{[/\\]}}dep.cppm'
// ABS: <INPUT_FILE{{.*}}> blob data = '[[PREFIX]]{{[/\\]}}a{{[/\\]}}src{{[/\\]}}dep.cppm'
// ABS: <INPUT_FILE{{.*}}> blob data = '[[PREFIX]]{{[/\\]}}a{{[/\\]}}src{{[/\\]}}inc{{[/\\]}}h.h'

// Build the same modules in two directories, mapping each to the same prefix.
// RUN: cd %t/a && %clang_cc1 -std=c++20 -emit-module-interface src/dep.cppm \
// RUN:   -I %t/a/src/inc \
// RUN:   -fmodule-serialization-prefix-map=%t/a=/build -o dep.pcm
// RUN: cd %t/a && %clang_cc1 -std=c++20 -emit-module-interface src/m.cppm \
// RUN:   -fmodule-file=dep=%t/a/dep.pcm \
// RUN:   -fmodule-serialization-prefix-map=%t/a=/build -o m.pcm
// RUN: cd %t/b && %clang_cc1 -std=c++20 -emit-module-interface src/dep.cppm \
// RUN:   -I %t/b/src/inc \
// RUN:   -fmodule-serialization-prefix-map=%t/b=/build -o dep.pcm
// RUN: cd %t/b && %clang_cc1 -std=c++20 -emit-module-interface src/m.cppm \
// RUN:   -fmodule-file=dep=%t/b/dep.pcm \
// RUN:   -fmodule-serialization-prefix-map=%t/b=/build -o m.pcm
// RUN: cmp %t/a/dep.pcm %t/b/dep.pcm
// RUN: cmp %t/a/m.pcm %t/b/m.pcm

// -show-binary-blobs escapes backslashes, doubling Windows path separators.
// RUN: llvm-bcanalyzer -dump -disable-histogram -show-binary-blobs %t/a/dep.pcm > %t/dep.dump
// RUN: FileCheck %s --check-prefix=MAPPED --input-file=%t/dep.dump
// MAPPED: <ORIGINAL_FILE{{.*}}> blob data = '/build{{[/\\]+}}src{{[/\\]+}}dep.cppm'
// MAPPED: <INPUT_FILE{{.*}}> blob data = '/build{{[/\\]+}}src{{[/\\]+}}dep.cppm'
// MAPPED: <INPUT_FILE{{.*}}> blob data = '/build{{[/\\]+}}src{{[/\\]+}}inc{{[/\\]+}}h.h'
// RUN: FileCheck %s --check-prefix=NO-ABS --input-file=%t/dep.dump
// NO-ABS-NOT: blob data = '{{[^']*}}file-prefix-map.cppm.tmp

// RUN: llvm-bcanalyzer -dump -disable-histogram -show-binary-blobs %t/a/m.pcm > %t/m.dump
// RUN: FileCheck %s --check-prefix=NO-ABS --input-file=%t/m.dump

// If multiple mappings match, the last one wins.
// RUN: cd %t/a && %clang_cc1 -std=c++20 -emit-module-interface src/dep.cppm \
// RUN:   -I %t/a/src/inc -fmodule-serialization-prefix-map=%t/a=/first \
// RUN:   -fmodule-serialization-prefix-map=%t/a/src=/second -o dep-last.pcm
// RUN: llvm-bcanalyzer -dump -disable-histogram %t/a/dep-last.pcm \
// RUN:   | FileCheck %s --check-prefix=LAST
// LAST: <INPUT_FILE{{.*}}> blob data = '/second{{[/\\]}}dep.cppm'

// Map the build directory to '.' so that paths are resolved relative to the
// importer's working directory, then use the modules from another directory.
// RUN: cd %t/a && %clang_cc1 -std=c++20 -emit-module-interface src/dep.cppm \
// RUN:   -I %t/a/src/inc \
// RUN:   -fmodule-serialization-prefix-map=%t/a=. -o dep-rel.pcm
// RUN: cd %t/a && %clang_cc1 -std=c++20 -emit-module-interface src/m.cppm \
// RUN:   -fmodule-file=dep=dep-rel.pcm \
// RUN:   -fmodule-serialization-prefix-map=%t/a=. -o m-rel.pcm
// RUN: llvm-bcanalyzer -dump -disable-histogram %t/a/dep-rel.pcm \
// RUN:   | FileCheck %s --check-prefix=REL
// REL: <INPUT_FILE{{.*}}> blob data = '.{{[/\\]}}src{{[/\\]}}dep.cppm'
// REL: <INPUT_FILE{{.*}}> blob data = '.{{[/\\]}}src{{[/\\]}}inc{{[/\\]}}h.h'
// RUN: mv %t/a/dep-rel.pcm %t/a/m-rel.pcm %t/b/
// RUN: rm -rf %t/a
// RUN: cd %t/b && %clang_cc1 -std=c++20 -fsyntax-only -verify src/use.cpp \
// RUN:   -fmodule-file=dep=dep-rel.pcm -fmodule-file=m=m-rel.pcm

// The driver translates -ffile-prefix-map to -fmodule-serialization-prefix-map.
// RUN: %clang -### -std=c++20 --precompile %t/b/src/m.cppm \
// RUN:   -ffile-prefix-map=/old=/new -o %t/driver.pcm 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DRIVER
// DRIVER: "-cc1"
// DRIVER-SAME: "-fmodule-serialization-prefix-map=/old=/new"
// DRIVER-NOT: "-ffile-prefix-map=

//--- src/inc/h.h
#pragma once
inline int h() { return 1; }

//--- src/dep.cppm
module;
#include "h.h"
export module dep;
export int dep_f() { return h(); }
export void deprecated_f() __attribute__((deprecated));

//--- src/m.cppm
export module m;
export import dep;
export int m_f() { return dep_f(); }

//--- src/use.cpp
import m;
int x = m_f() + dep_f();
void g() { deprecated_f(); } // expected-warning {{'deprecated_f' is deprecated}}
// The note points into the module source, found relative to the working directory.
// expected-note@dep.cppm:5 {{'deprecated_f' has been explicitly marked deprecated here}}
