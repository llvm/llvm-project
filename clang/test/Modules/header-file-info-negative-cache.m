// Verify that negative caching in ASTReader::GetHeaderFileInfo is properly
// invalidated when subsequent module files with HeaderFileInfo tables are
// loaded (both in normal compilation and preprocessor-only -E mode).

// RUN: rm -rf %t
// RUN: split-file %s %t

// Build module A (does not touch shared_once.h or textual_guard.h) and
// module B (which #imports shared_once.h and includes textual_guard.h).
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=A %t/module.modulemap -o %t/A.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=B %t/module.modulemap -o %t/B.pcm

// Explicit lazy -fmodule-file=Name=Path: A loads first, triggering negative
// GetHeaderFileInfo lookups for shared_once.h and textual_guard.h; then B
// loads and supplies their HeaderFileInfo.
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   -fsyntax-only -verify %t/tu.m

// Also test preprocessor-only mode (-E), where ASTReader has no ASTContext and
// its AST generation counter is not incremented.
// RUN: %clang_cc1 -E -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   %t/tu.m | FileCheck %s --implicit-check-not="int shared_once_body"

// Also test with implicit modules.
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -x objective-c \
// RUN:   -fmodules-cache-path=%t/cache -I %t \
// RUN:   -fsyntax-only -verify %t/tu.m

// Verify neither shared_once.h nor textual_guard.h is re-entered before a_val:
// shared_once.h is suppressed by B's #import bit and textual_guard.h is skipped
// via B's LazyControllingMacro without emitting a line marker.
// CHECK-NOT: int shared_once_body
// CHECK-NOT: textual_guard.h
// CHECK: int a_val = 1;
// CHECK: int b_val = 2;

//--- module.modulemap
module A {
  header "a.h"
  export *
}
module B {
  header "b.h"
  export *
}

//--- a.h
extern int a_val;

//--- shared_once.h
// No include guard or #pragma once: relies solely on B's #import bit in B's
// HeaderFileInfo table to prevent re-entry after B is imported.
int shared_once_body = 1;

//--- textual_guard.h
#ifndef TEXTUAL_GUARD_H
#define TEXTUAL_GUARD_H
extern int textual_guard_val;
#endif

//--- b.h
#import "shared_once.h"
#include "textual_guard.h"
extern int b_val;

//--- tu.m
// expected-no-diagnostics
#include "a.h"

// Populate ASTReader's negative HeaderFileInfo cache while only A is loaded.
#if !__has_include("shared_once.h") || !__has_include("textual_guard.h")
#error "expected headers to exist"
#endif

// Repeat the lookups to exercise negative cache hits before loading B.
#if !__has_include("shared_once.h") || !__has_include("textual_guard.h")
#error "expected headers to exist on repeat lookup"
#endif

// Now load B, which must invalidate the negative cache so B's HeaderFileInfo
// for shared_once.h (isImport + Included) and textual_guard.h is observed.
#include "b.h"

// If shared_once.h's negative cache entry survived loading B, this #include
// would re-enter shared_once.h and fail with a redefinition of shared_once_body.
#include "shared_once.h"
#include "textual_guard.h"

int a_val = 1;
int b_val = 2;
int use_all(void) { return a_val + b_val + shared_once_body; }
