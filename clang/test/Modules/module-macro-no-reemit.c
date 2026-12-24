// Verify that PCMs do not re-emit imported ModuleMacros from dependency PCMs,
// while preserving macro override chains (including multi-submodule intra-module
// chains and skipped-hop transitive overrides), diamond sibling order,
// incremental loads, poisoned identifiers and declarations sharing imported
// macro names, non-LSV C modules, C++ modules, and PCH interoperability.

// RUN: rm -rf %t
// RUN: split-file %s %t

// 1. C with local submodule visibility (-fmodules-local-submodule-visibility).
// Build A -> B (with submodules Sub1 -> Sub2) -> C, plus sibling D -> A.
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=A %t/module.modulemap -o %t/A.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm \
// RUN:   -emit-module -fmodule-name=B %t/module.modulemap -o %t/B.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   -emit-module -fmodule-name=C %t/module.modulemap -o %t/C.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm \
// RUN:   -emit-module -fmodule-name=D %t/module.modulemap -o %t/D.pcm

// Check B.pcm only emits PP_MODULE_MACRO records for B's own macros (5 total:
// B.Sub1::{OVERRIDE_ME, UNDEF_ME, B_ONLY, CHAIN_SUB} and B.Sub2::{CHAIN_SUB}),
// and does NOT re-emit A's imported ModuleMacros (A_ONLY, OVERRIDE_ME,
// UNDEF_ME, TOUCHED_IN_B, CHAIN_SUB, SKIP_HOP, FUNC_MAC).
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/B.pcm | FileCheck %s --check-prefix=CHECK-B-PCM

// CHECK-B-PCM:      <PREPROCESSOR_BLOCK
// CHECK-B-PCM:        <PP_MODULE_MACRO
// CHECK-B-PCM:        <PP_MODULE_MACRO
// CHECK-B-PCM:        <PP_MODULE_MACRO
// CHECK-B-PCM:        <PP_MODULE_MACRO
// CHECK-B-PCM:        <PP_MODULE_MACRO
// CHECK-B-PCM-NOT:    <PP_MODULE_MACRO
// CHECK-B-PCM:      </PREPROCESSOR_BLOCK>

// Check C.pcm only emits PP_MODULE_MACRO records for C's own macros (3 total:
// C::{OVERRIDE_ME, UNDEF_ME, SKIP_HOP}), not A's or B's.
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/C.pcm | FileCheck %s --check-prefix=CHECK-C-PCM

// CHECK-C-PCM:      <PREPROCESSOR_BLOCK
// CHECK-C-PCM:        <PP_MODULE_MACRO
// CHECK-C-PCM:        <PP_MODULE_MACRO
// CHECK-C-PCM:        <PP_MODULE_MACRO
// CHECK-C-PCM-NOT:    <PP_MODULE_MACRO
// CHECK-C-PCM:      </PREPROCESSOR_BLOCK>

// Test full override chain, multi-submodule chain, skipped-hop override,
// function-like macro with same-named decl, poisoned identifier, and diamond
// sibling ambiguity order.
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   -fmodule-file=C=%t/C.pcm -fmodule-file=D=%t/D.pcm \
// RUN:   -fsyntax-only -verify %t/tu_chain.c

// Test incremental loading order: resolve A's macros first, then import B and C.
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   -fmodule-file=C=%t/C.pcm \
// RUN:   -fsyntax-only -verify %t/tu_incremental.c

// Test PCH importing C and consumed alongside sibling D.
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   -fmodule-file=C=%t/C.pcm \
// RUN:   -emit-pch %t/prefix.h -o %t/prefix.pch
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A.pcm -fmodule-file=B=%t/B.pcm \
// RUN:   -fmodule-file=C=%t/C.pcm -fmodule-file=D=%t/D.pcm \
// RUN:   -include-pch %t/prefix.pch -fsyntax-only -verify %t/tu_pch.c

// 2. C without local submodule visibility (!ModulesLocalVisibility).
// RUN: %clang_cc1 -fmodules -fno-implicit-modules \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=A %t/module.modulemap -o %t/A_nolsv.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_nolsv.pcm \
// RUN:   -emit-module -fmodule-name=B %t/module.modulemap -o %t/B_nolsv.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_nolsv.pcm -fmodule-file=B=%t/B_nolsv.pcm \
// RUN:   -emit-module -fmodule-name=C %t/module.modulemap -o %t/C_nolsv.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_nolsv.pcm \
// RUN:   -emit-module -fmodule-name=D %t/module.modulemap -o %t/D_nolsv.pcm
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/B_nolsv.pcm | FileCheck %s --check-prefix=CHECK-B-PCM
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/C_nolsv.pcm | FileCheck %s --check-prefix=CHECK-C-PCM
// RUN: %clang_cc1 -fmodules -fno-implicit-modules \
// RUN:   -x c -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_nolsv.pcm -fmodule-file=B=%t/B_nolsv.pcm \
// RUN:   -fmodule-file=C=%t/C_nolsv.pcm -fmodule-file=D=%t/D_nolsv.pcm \
// RUN:   -fsyntax-only -verify %t/tu_chain.c

// 3. C++ with local submodule visibility (exercises PreloadIdentifierOffsets
// and NeedDecls = false).
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c++ -std=c++17 -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=A %t/module.modulemap -o %t/A_cxx.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c++ -std=c++17 -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_cxx.pcm \
// RUN:   -emit-module -fmodule-name=B %t/module.modulemap -o %t/B_cxx.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c++ -std=c++17 -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_cxx.pcm -fmodule-file=B=%t/B_cxx.pcm \
// RUN:   -emit-module -fmodule-name=C %t/module.modulemap -o %t/C_cxx.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c++ -std=c++17 -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_cxx.pcm \
// RUN:   -emit-module -fmodule-name=D %t/module.modulemap -o %t/D_cxx.pcm
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/B_cxx.pcm | FileCheck %s --check-prefix=CHECK-B-PCM
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/C_cxx.pcm | FileCheck %s --check-prefix=CHECK-C-PCM
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodules-local-submodule-visibility \
// RUN:   -x c++ -std=c++17 -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=A=%t/A_cxx.pcm -fmodule-file=B=%t/B_cxx.pcm \
// RUN:   -fmodule-file=C=%t/C_cxx.pcm -fmodule-file=D=%t/D_cxx.pcm \
// RUN:   -fsyntax-only -verify %t/tu_chain.c

//--- module.modulemap
module A {
  header "a.h"
  export *
}
module B {
  module Sub1 {
    header "b1.h"
    export *
  }
  module Sub2 {
    header "b2.h"
    export *
  }
}
module C {
  header "c.h"
  export *
}
module D {
  header "d.h"
  export *
}

//--- a.h
#pragma once
#define A_ONLY 10
#define OVERRIDE_ME 1
#define UNDEF_ME 100
#define TOUCHED_IN_B 42
#define CHAIN_SUB 10
#define SKIP_HOP 1
#define FUNC_MAC(x) ((x) + 1)

//--- b1.h
#pragma once
#include "a.h"
// Reference A_ONLY without redefining it.
static const int use_a_only = A_ONLY;
// Redefine OVERRIDE_ME, undef UNDEF_ME, and start an intra-module override chain.
#undef OVERRIDE_ME
#define OVERRIDE_ME 2
#undef UNDEF_ME
#define B_ONLY 20
#undef CHAIN_SUB
#define CHAIN_SUB 20
// Declare a variable sharing the name of an imported function-like macro.
extern int FUNC_MAC;
// Reference TOUCHED_IN_B (so its out-of-date preloaded IdentifierInfo in C++
// is updated from A before poisoning), then poison it so B marks it
// changed-since-deserialization without defining a local macro.
#ifndef TOUCHED_IN_B
#error "expected TOUCHED_IN_B from A"
#endif
#pragma GCC poison TOUCHED_IN_B

//--- b2.h
#pragma once
#include "b1.h"
// Second submodule in B overriding B.Sub1's CHAIN_SUB (exercises local
// override worklist accounting in ASTWriter::WritePreprocessor).
#undef CHAIN_SUB
#define CHAIN_SUB 30

//--- c.h
#pragma once
#include "b2.h"
#undef OVERRIDE_ME
#define OVERRIDE_ME 3
#define UNDEF_ME 300
// Override SKIP_HOP directly from A (untouched in B) to exercise
// TransitiveImports ordering when B has no pending macro entry for SKIP_HOP.
#undef SKIP_HOP
#define SKIP_HOP 3

//--- d.h
#pragma once
#include "a.h"
#undef OVERRIDE_ME
#define OVERRIDE_ME 4

//--- tu_chain.c
#include "c.h"
_Static_assert(A_ONLY == 10, "");
_Static_assert(B_ONLY == 20, "");
_Static_assert(OVERRIDE_ME == 3, "");
_Static_assert(UNDEF_ME == 300, "");
_Static_assert(CHAIN_SUB == 30, "");
_Static_assert(SKIP_HOP == 3, "");
_Static_assert(FUNC_MAC(4) == 5, "");
// TOUCHED_IN_B is poisoned by B (so referencing it diagnoses poisoning), AND
// its macro definition from A must still be loaded because ASTReader does not
// prune dependency lookups on a module identifier without a macro block (so
// #ifndef does not trigger #error and expansion yields 42).
#ifndef TOUCHED_IN_B // expected-error {{attempt to use a poisoned identifier}}
#error "expected TOUCHED_IN_B macro from A to remain visible via B"
#endif
_Static_assert(TOUCHED_IN_B == 42, ""); // expected-error {{attempt to use a poisoned identifier}}

// Now import sibling D (which also overrides A's OVERRIDE_ME to 4): C vs D
// must be diagnosed as ambiguous in sibling order.
#include "d.h"
int conflict_val = OVERRIDE_ME; // expected-warning {{ambiguous expansion of macro 'OVERRIDE_ME'}}
// expected-note@d.h:4 {{expanding this definition of 'OVERRIDE_ME'}}
// expected-note@c.h:4 {{other definition of 'OVERRIDE_ME'}}

//--- tu_incremental.c
// expected-no-diagnostics
#include "a.h"
_Static_assert(OVERRIDE_ME == 1, "");
_Static_assert(UNDEF_ME == 100, "");
_Static_assert(CHAIN_SUB == 10, "");
_Static_assert(SKIP_HOP == 1, "");

#include "b1.h"
_Static_assert(OVERRIDE_ME == 2, "");
_Static_assert(CHAIN_SUB == 20, "");
#ifdef UNDEF_ME
#error "UNDEF_ME should be undefined after importing B.Sub1"
#endif

#include "b2.h"
_Static_assert(CHAIN_SUB == 30, "");

#include "c.h"
_Static_assert(OVERRIDE_ME == 3, "");
_Static_assert(UNDEF_ME == 300, "");
_Static_assert(SKIP_HOP == 3, "");

//--- prefix.h
#include "c.h"

//--- tu_pch.c
_Static_assert(A_ONLY == 10, "");
_Static_assert(B_ONLY == 20, "");
_Static_assert(OVERRIDE_ME == 3, "");
_Static_assert(UNDEF_ME == 300, "");
_Static_assert(CHAIN_SUB == 30, "");
_Static_assert(SKIP_HOP == 3, "");
_Static_assert(FUNC_MAC(4) == 5, "");
#ifndef TOUCHED_IN_B // expected-error {{attempt to use a poisoned identifier}}
#error "expected TOUCHED_IN_B macro from A to remain visible via PCH"
#endif
_Static_assert(TOUCHED_IN_B == 42, ""); // expected-error {{attempt to use a poisoned identifier}}

// Combine PCH (which imported C) with sibling module D.
#include "d.h"
int pch_conflict = OVERRIDE_ME; // expected-warning {{ambiguous expansion of macro 'OVERRIDE_ME'}}
// expected-note@d.h:4 {{expanding this definition of 'OVERRIDE_ME'}}
// expected-note@c.h:4 {{other definition of 'OVERRIDE_ME'}}
