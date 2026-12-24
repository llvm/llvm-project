// Verify ASTReader's unified (Size, ModTime) HeaderFileInfo index (> 4 loaded
// non-empty HEADER_SEARCH_TABLEs): positive hits, zero-candidate misses,
// same-size collision misses & hits, DAG ordering/pruning across imports,
// incremental indexing + negative-cache invalidation on later module loads,
// and mixed timestamped/untimestamped PCMs.

// RUN: rm -rf %t
// RUN: split-file %s %t

// Verify that the intentionally size-colliding headers have identical byte
// sizes (using FileCheck captures so both LF and CRLF checkouts match).
// RUN: wc -c %t/m1.h %t/collide_miss.h %t/late_collide_once.h \
// RUN:       %t/sibling_shared.h | FileCheck --check-prefix=CHECK-SIZE-A %s
// CHECK-SIZE-A:      {{^ *}}[[SIZE:[0-9]+]] {{.*}}m1.h{{$}}
// CHECK-SIZE-A-NEXT: {{^ *}}[[SIZE]] {{.*}}collide_miss.h{{$}}
// CHECK-SIZE-A-NEXT: {{^ *}}[[SIZE]] {{.*}}late_collide_once.h{{$}}
// CHECK-SIZE-A-NEXT: {{^ *}}[[SIZE]] {{.*}}sibling_shared.h{{$}}
//
// RUN: wc -c %t/dag_shared.h %t/top_same_size.h \
// RUN:   | FileCheck --check-prefix=CHECK-SIZE-B %s
// CHECK-SIZE-B:      {{^ *}}[[SIZE:[0-9]+]] {{.*}}dag_shared.h{{$}}
// CHECK-SIZE-B-NEXT: {{^ *}}[[SIZE]] {{.*}}top_same_size.h{{$}}

// 1) Explicit PCMs without timestamps (-fno-pch-timestamp): exercises {Size, 0}.
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=M1 %t/module.modulemap -o %t/M1.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=M2 %t/module.modulemap -o %t/M2.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=M3 %t/module.modulemap -o %t/M3.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=M4 %t/module.modulemap -o %t/M4.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=Base %t/module.modulemap -o %t/Base.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=Base=%t/Base.pcm \
// RUN:   -emit-module -fmodule-name=Top %t/module.modulemap -o %t/Top.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=Sibling %t/module.modulemap -o %t/Sibling.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fno-pch-timestamp \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=Late %t/module.modulemap -o %t/Late.pcm

// RUN: %clang_cc1 -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=M1=%t/M1.pcm -fmodule-file=M2=%t/M2.pcm \
// RUN:   -fmodule-file=M3=%t/M3.pcm -fmodule-file=M4=%t/M4.pcm \
// RUN:   -fmodule-file=Base=%t/Base.pcm -fmodule-file=Top=%t/Top.pcm \
// RUN:   -fmodule-file=Sibling=%t/Sibling.pcm -fmodule-file=Late=%t/Late.pcm \
// RUN:   -fsyntax-only -verify %t/tu.m

// Also verify preprocessor-only (-E) mode with untimestamped PCMs:
// collide_miss.h and unseen.h must expand twice each, while dag_shared.h,
// sibling_shared.h, late_once.h, and late_collide_once.h must never re-enter.
// RUN: %clang_cc1 -E -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=M1=%t/M1.pcm -fmodule-file=M2=%t/M2.pcm \
// RUN:   -fmodule-file=M3=%t/M3.pcm -fmodule-file=M4=%t/M4.pcm \
// RUN:   -fmodule-file=Base=%t/Base.pcm -fmodule-file=Top=%t/Top.pcm \
// RUN:   -fmodule-file=Sibling=%t/Sibling.pcm -fmodule-file=Late=%t/Late.pcm \
// RUN:   %t/tu.m | FileCheck %s \
// RUN:     --implicit-check-not="int dag_shared_body" \
// RUN:     --implicit-check-not="int sibling_shared_body" \
// RUN:     --implicit-check-not="int late_once_body" \
// RUN:     --implicit-check-not="int late_collide_body"

// 2) Mixed PCMs: M1..M4/Base/Sibling without timestamps, Top and Late WITH
// timestamps (default). Exercises merging {Size, 0} and {Size, ModTime}.
// RUN: %clang_cc1 -fmodules -fno-implicit-modules \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=Base=%t/Base.pcm \
// RUN:   -emit-module -fmodule-name=Top %t/module.modulemap -o %t/Top_ts.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules \
// RUN:   -x objective-c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=Late %t/module.modulemap -o %t/Late_ts.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=M1=%t/M1.pcm -fmodule-file=M2=%t/M2.pcm \
// RUN:   -fmodule-file=M3=%t/M3.pcm -fmodule-file=M4=%t/M4.pcm \
// RUN:   -fmodule-file=Base=%t/Base.pcm -fmodule-file=Top=%t/Top_ts.pcm \
// RUN:   -fmodule-file=Sibling=%t/Sibling.pcm -fmodule-file=Late=%t/Late_ts.pcm \
// RUN:   -fsyntax-only -verify %t/tu.m
// RUN: %clang_cc1 -E -fmodules -fno-implicit-modules -x objective-c \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=M1=%t/M1.pcm -fmodule-file=M2=%t/M2.pcm \
// RUN:   -fmodule-file=M3=%t/M3.pcm -fmodule-file=M4=%t/M4.pcm \
// RUN:   -fmodule-file=Base=%t/Base.pcm -fmodule-file=Top=%t/Top_ts.pcm \
// RUN:   -fmodule-file=Sibling=%t/Sibling.pcm -fmodule-file=Late=%t/Late_ts.pcm \
// RUN:   %t/tu.m | FileCheck %s \
// RUN:     --implicit-check-not="int dag_shared_body" \
// RUN:     --implicit-check-not="int sibling_shared_body" \
// RUN:     --implicit-check-not="int late_once_body" \
// RUN:     --implicit-check-not="int late_collide_body"

// 3) Implicit modules (all timestamped).
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -x objective-c \
// RUN:   -fmodules-cache-path=%t/cache -I %t \
// RUN:   -fsyntax-only -verify %t/tu.m

// CHECK: ++cm_includes;
// CHECK: ++cm_includes;
// CHECK: ++unseen_includes;
// CHECK: ++unseen_includes;
// CHECK: int use_all(void)

//--- module.modulemap
module M1 { header "m1.h" export * }
module M2 { header "m2.h" export * }
module M3 { header "m3.h" export * }
module M4 { header "m4.h" export * }
module Base { header "base.h" export * }
module Top { header "top.h" header "top_same_size.h" export * }
module Sibling { header "sibling.h" export * }
module Late { header "late.h" export * }

// WARNING: The six headers below are intentionally padded to exact equal byte
// sizes so they collide on (Size, ModTime) in HeaderFileInfoIndex:
//   - Group A (36 bytes each): m1.h, collide_miss.h, late_collide_once.h,
//     sibling_shared.h
//   - Group B (40 bytes each): dag_shared.h, top_same_size.h
// Do NOT reformat, remove padding comments, or insert blank lines in these
// split-file sections (enforced by the `wc -c` checks above).
//--- m1.h
extern int m1_val_0000000000000001;
//--- collide_miss.h
++cm_includes;/*collide_miss_pad1*/
//--- late_collide_once.h
int late_collide_body = 1;/*pad01*/
//--- sibling_shared.h
int sibling_shared_body = 1;/*p01*/
//--- dag_shared.h
int dag_shared_body = 1;/*dag_pad0001*/
//--- top_same_size.h
extern int top_same_size_val_000000001;
//--- m2.h
// (End of size-sensitive headers.)
extern int m2_val;
//--- m3.h
extern int m3_val;
//--- m4.h
extern int m4_val;
//--- base.h
#import "dag_shared.h"
extern int base_val;
//--- top.h
#include "base.h"
extern int top_val;
//--- sibling.h
#import "sibling_shared.h"
extern int sibling_val;
//--- late_once.h
int late_once_body = 1;
//--- late.h
#import "late_once.h"
#import "late_collide_once.h"
extern int late_val;
//--- unseen.h
++unseen_includes;
//--- tu.m
// expected-no-diagnostics
// Load 7 modules (> HeaderFileInfoIndexThreshold = 4) before lookup.
#include "m1.h"
#include "m2.h"
#include "m3.h"
#include "m4.h"
#include "top.h"
#include "sibling.h"

// Multi-candidate DAG lookup (Top imports Base; top_same_size.h and
// dag_shared.h share the same 40-byte size): Top is visited first and misses
// dag_shared.h without pruning Base, so Base's #import bit suppresses re-entry.
#include "dag_shared.h"
#include "top_same_size.h"

// Multi-candidate sibling collision (m1.h and sibling_shared.h share the same
// 36-byte size): M1 misses and Sibling hits.
#include "sibling_shared.h"

// Same-size collision miss (collide_miss.h matches m1.h's 36-byte size) and
// zero-candidate miss (unseen.h): both must be included twice, proving neither
// picks up another header's HeaderFileInfo.
int count_misses(void) {
  int cm_includes = 0;
  int unseen_includes = 0;
#include "collide_miss.h"
#include "collide_miss.h"
#include "unseen.h"
#include "unseen.h"
  return cm_includes + unseen_includes;
}

// Query late_once.h (0 candidates) and late_collide_once.h (36-byte collision
// with M1/Sibling -> inserted into NegativeHeaderFileInfoCache) while index is
// already built and Late is not yet loaded.
#if !__has_include("late_once.h") || !__has_include("late_collide_once.h")
#error "expected late headers to exist"
#endif
#if !__has_include("late_once.h") || !__has_include("late_collide_once.h")
#error "expected late headers to exist on repeat lookup"
#endif

// Now load Late: must incrementally index Late into HeaderFileInfoIndex and
// clear NegativeHeaderFileInfoCache so neither header re-enters below.
#include "late.h"
#include "late_once.h"
#include "late_collide_once.h"

int use_all(void) {
  return m1_val_0000000000000001 + m2_val + m3_val + m4_val + base_val +
         top_val + sibling_val + late_val + dag_shared_body +
         sibling_shared_body + late_once_body + late_collide_body +
         top_same_size_val_000000001 + count_misses();
}
