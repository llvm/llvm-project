// Test that -fmodule-serialization-prefix-map (derived by the driver from
// -ffile-prefix-map) does not affect precompiled headers and header units. The
// reader requires their source files to exist at the recorded paths, so they
// would fail to load if those paths were remapped.
//
// RUN: rm -rf %t && split-file %s %t && cd %t

// A precompiled header.
// RUN: %clang_cc1 -emit-pch -x c-header a.h -o a.pch \
// RUN:   -fmodule-serialization-prefix-map=%t=/nonexistent
// RUN: llvm-bcanalyzer -dump -disable-histogram a.pch \
// RUN:   | FileCheck %s --check-prefix=PCH -DPREFIX=%t
// PCH: <INPUT_FILE{{.*}}> blob data = '[[PREFIX]]{{[/\\]}}a.h'
// RUN: %clang_cc1 -include-pch a.pch -fsyntax-only -x c use.c \
// RUN:   -fmodule-serialization-prefix-map=%t=/nonexistent

// A header unit.
// RUN: %clang_cc1 -std=c++20 -emit-header-unit -xc++-user-header b.h -o b.pcm \
// RUN:   -fmodule-serialization-prefix-map=%t=/nonexistent
// RUN: llvm-bcanalyzer -dump -disable-histogram b.pcm \
// RUN:   | FileCheck %s --check-prefix=HU -DPREFIX=%t
// HU: <INPUT_FILE{{.*}}> blob data = '[[PREFIX]]{{[/\\]}}b.h'
// RUN: %clang_cc1 -std=c++20 -fmodule-file=b.pcm -fsyntax-only use.cpp \
// RUN:   -Wno-experimental-header-units \
// RUN:   -fmodule-serialization-prefix-map=%t=/nonexistent

//--- a.h
int a(void);
//--- use.c
int x(void) { return a(); }
//--- b.h
inline int b() { return 1; }
//--- use.cpp
import "b.h";
int y = b();
