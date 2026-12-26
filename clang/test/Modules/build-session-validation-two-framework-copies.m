// Check that Clang stops loading modules after reading one fails. It used to
// keep going and crash while reading a module whose offset map refers to the
// module that failed, which wasn't loaded completely.
// This can happen when two copies of the same frameworks, are used within one
// build session, as from two installs of the same SDK at different paths.

// RUN: rm -rf %t
// RUN: split-file %s %t

//--- frameworks/Base.framework/Modules/module.modulemap
framework module Base { umbrella header "Base.h" export * module * { export * } }
//--- frameworks/Base.framework/Headers/Base.h
int base_fn(int);

//--- frameworks/Top.framework/Modules/module.modulemap
framework module Top { umbrella header "Top.h" export * module * { export * } }
//--- frameworks/Top.framework/Headers/Top.h
#include <Base/Base.h>
int top_fn(int);

//--- frameworks/Leaf.framework/Modules/module.modulemap
framework module Leaf { umbrella header "Leaf.h" export * module * { export * } }
//--- frameworks/Leaf.framework/Headers/Leaf.h
int leaf_fn(int);

//--- frameworks/Other.framework/Modules/module.modulemap
framework module Other { umbrella header "Other.h" export * module * { export * } }
//--- frameworks/Other.framework/Headers/Other.h
#include <Base/Base.h>
#include <Top/Top.h>
#include <Leaf/Leaf.h>
int other_fn(int);

//--- project/module.modulemap
module X { header "x.h" export * }
//--- project/x.h
#include <Base/Base.h>
int x_fn(int);

// RUN: cp -R %t/frameworks %t/D1
// RUN: cp -R %t/frameworks %t/D2

// Module X and its dependency Base are built against search path D2 only:
// RUN: %clang_cc1 -fsyntax-only -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache \
// RUN:   -fmodules-validate-once-per-build-session -fbuild-session-timestamp=1293840000 \
// RUN:   -I %t/project -F %t/D2 %t/warm.m
//--- warm.m
@import X;

// We don't use strict context hash, so importing X and Base with D1 specified
// still loads them compiled from D2 and is trusted within the same build session
// without a relocation check.
// Then, Clang compiles Top from D1. That needs Base too, but since it's now
// found in D1, its copy previously built from D2 isn't picked up. Therefore,
// Base gets recompiled again.
// Loading the resulting Top PCM file in the root compiler instance fails,
// because Base would be defined in two different PCM files. Top's module file
// stays loaded, but its AST block is never read, so the module object is never
// assigned the module file.
// Clang then stops instead of importing Other, whose offset map refers to Top.
// Unlike `not --crash`, `not` fails if clang crashes.
// RUN: not %clang_cc1 -fsyntax-only -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache \
// RUN:   -fmodules-validate-once-per-build-session -fbuild-session-timestamp=1293840000 \
// RUN:   -I %t/project -F %t/D1 -F %t/D2 %t/tu.m 2>&1 | FileCheck %s
// CHECK: fatal error: module 'Base' is defined in both
// Diagnostics after the fatal error are suppressed, so check that Other wasn't
// built directly.
// RUN: find %t/cache -name 'Other-*.pcm' | count 0

// Preprocessing alone doesn't run the parser, which also stops at a failed
// import, so check that too, with a fresh module cache.
// RUN: %clang_cc1 -fsyntax-only -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache-E \
// RUN:   -fmodules-validate-once-per-build-session -fbuild-session-timestamp=1293840000 \
// RUN:   -I %t/project -F %t/D2 %t/warm.m
// RUN: not %clang_cc1 -E -o %t/tu.i -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache-E \
// RUN:   -fmodules-validate-once-per-build-session -fbuild-session-timestamp=1293840000 \
// RUN:   -I %t/project -F %t/D1 -F %t/D2 %t/tu.m 2>&1 | FileCheck %s
// RUN: find %t/cache-E -name 'Other-*.pcm' | count 0

//--- tu.m
@import X;
@import Top;
@import Other;
