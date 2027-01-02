// RUN: rm -rf %t
// RUN: split-file %s %t
//
// Build ModB from two different importers whose unhashed control block sizes
// (header search paths) and FileIDs (non-affecting module maps) differ.
// Verify that ModB emits DECL_UPDATE_OFFSETS, STMT_REF_PTR, and multi-file
// COMMENTS_BLOCK records, that UNHASHED_CONTROL_BLOCK sizes actually differ,
// that both AST_BLOCK_HASH and SIGNATURE match identically across importers,
// and that the resulting PCM deserializes cleanly.
//
// RUN: %clang_cc1 -x c++ -std=c++17 -fsyntax-only -fmodules \
// RUN:   -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fdisable-module-hash -I%t/inc %t/use.cpp
// RUN: cp %t/cache/ModB.pcm %t/ModB1.pcm
// RUN: rm %t/cache/ModB.pcm
//
// RUN: %clang_cc1 -x c++ -std=c++17 -fsyntax-only -fmodules \
// RUN:   -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fdisable-module-hash -I%t/inc -I%t/extra1 -I%t/extra2 \
// RUN:   -fmodule-map-file=%t/extra1/module.modulemap \
// RUN:   -fmodule-map-file=%t/extra2/module.modulemap \
// RUN:   %t/use.cpp
// RUN: cp %t/cache/ModB.pcm %t/ModB2.pcm
//
// RUN: llvm-bcanalyzer --dump --disable-histogram --show-binary-blobs \
// RUN:   %t/ModB1.pcm > %t/dump1.txt
// RUN: llvm-bcanalyzer --dump --disable-histogram --show-binary-blobs \
// RUN:   %t/ModB2.pcm > %t/dump2.txt
// RUN: FileCheck %s --check-prefix=RECORDS < %t/dump1.txt
// RUN: cat %t/dump1.txt %t/dump2.txt | FileCheck %s --check-prefix=SIG
//
// Verify deserialization of ModB built by importer 2 (including decl updates,
// shared statement references, and comments).
// RUN: %clang_cc1 -x c++ -std=c++17 -fsyntax-only -fmodules \
// RUN:   -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fdisable-module-hash -I%t/inc %t/verify.cpp

// RECORDS-DAG: <DECL_UPDATE_OFFSETS
// RECORDS-DAG: <STMT_REF_PTR
// RECORDS-DAG: <COMMENTS_BLOCK

// SIG: <UNHASHED_CONTROL_BLOCK NumWords=[[W1:[0-9]+]]
// SIG: <AST_BLOCK_HASH abbrevid={{[0-9]+}}/> blob data = '[[AST_BLOCK_HASH:.*]]'
// SIG: <SIGNATURE abbrevid={{[0-9]+}}/> blob data = '[[SIGNATURE:.*]]'
// SIG: <UNHASHED_CONTROL_BLOCK NumWords={{[0-9]+}}
// SIG-NOT: NumWords=[[W1]]
// SIG: <AST_BLOCK_HASH abbrevid={{[0-9]+}}/> blob data = '[[AST_BLOCK_HASH]]'
// SIG: <SIGNATURE abbrevid={{[0-9]+}}/> blob data = '[[SIGNATURE]]'

//--- inc/module.modulemap
module ModA {
  header "moda.h"
  export *
}
module ModB {
  header "modb1.h"
  header "modb2.h"
  export *
}

//--- inc/moda.h
#pragma once
/// Doc comment in ModA.
struct Holder {
  int x = 42;
};

//--- inc/modb1.h
#pragma once
#include "moda.h"
/// First comment in modb1.h.
inline int make_holder() {
  Holder a;
  Holder b = a;
  return b.x;
}

//--- inc/modb2.h
#pragma once
/// Second comment in modb2.h.
inline int shared_subexpr(int x, int y) {
  return x ?: y;
}

//--- extra1/module.modulemap
module Extra1 { header "e1.h" }
//--- extra1/e1.h
int extra1_unused();

//--- extra2/module.modulemap
module Extra2 { header "e2.h" }
//--- extra2/e2.h
int extra2_unused();

//--- use.cpp
#include "modb1.h"
#include "modb2.h"
int use_it(int a, int b) { return make_holder() + shared_subexpr(a, b); }

//--- verify.cpp
#include "modb1.h"
#include "modb2.h"
int check(int a, int b) { return make_holder() + shared_subexpr(a, b); }
