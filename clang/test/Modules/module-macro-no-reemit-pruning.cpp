// Verify that ASTReader does not prune dependency module lookups when a module
// file serializes an identifier without a macro block (reverted keyword,
// poisoned identifier, C++20 named module entry) or when a C++20 header unit
// redefines an imported macro, so overridden ModuleMacros in dependency PCMs
// are always loaded.

// RUN: rm -rf %t
// RUN: split-file %s %t

// 1. Reverted keyword (__is_pod) in sibling submodule before importing A.
// Run tu_is_pod_cb.cpp twice to exercise both building modules.idx and reading
// the populated global module index, and also with -fno-modules-global-index:
//   (a) C + B override (exact diamond crash regression),
//   (b) C alone (macro from A must remain visible),
//   (c) two-generation lookup (C first, then B),
//   (d) multi-hop transitive import C.Sub2 -> D -> A.
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -fsyntax-only -verify %t/tu_is_pod_cb.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -fsyntax-only -verify %t/tu_is_pod_cb.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -fno-modules-global-index -fsyntax-only -verify %t/tu_is_pod_cb.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -fsyntax-only -verify %t/tu_is_pod_c_only.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -fsyntax-only -verify %t/tu_is_pod_twogen.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -fsyntax-only -verify %t/tu_is_pod_transitive.cpp

// 2. Out-of-date #pragma GCC poison in both submodule orders (poison before
// importing A, and importing A before poisoning without lexing the macro).
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache2 -I %t \
// RUN:   -fsyntax-only -verify %t/tu_poison_before.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache2 -I %t \
// RUN:   -fsyntax-only -verify %t/tu_poison_after.cpp

// 3. C++20 named module referencing a macro-named struct in its GMF alongside
// an imported Clang module (emits an uninteresting identifier entry).
// RUN: %clang_cc1 -x c++ -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=ANamed %t/module.modulemap -o %t/ANamed.pcm
// RUN: %clang_cc1 -x c++ -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=ANamed=%t/ANamed.pcm \
// RUN:   -emit-module -fmodule-name=BNamed %t/module.modulemap -o %t/BNamed.pcm
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=ANamed=%t/ANamed.pcm \
// RUN:   -emit-module-interface %t/named_c.cppm -o %t/NamedC.pcm
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=ANamed=%t/ANamed.pcm -fmodule-file=BNamed=%t/BNamed.pcm \
// RUN:   -fmodule-file=NamedC=%t/NamedC.pcm \
// RUN:   -fsyntax-only -verify %t/tu_named.cpp

// 4. C++20 header units importing a Clang module and redefining (after or
// before importing AHU) or undefining an imported macro alongside a sibling
// Clang module override.
// RUN: %clang_cc1 -x c++ -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -emit-module -fmodule-name=AHU %t/module.modulemap -o %t/AHU.pcm
// RUN: %clang_cc1 -x c++ -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm \
// RUN:   -emit-module -fmodule-name=BHU %t/module.modulemap -o %t/BHU.pcm
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -Wno-experimental-header-units \
// RUN:   -emit-header-unit -xc++-user-header %t/hu_redef.h -o %t/hu_redef.pcm
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -Wno-experimental-header-units \
// RUN:   -emit-header-unit -xc++-user-header %t/hu_redef_before.h -o %t/hu_redef_before.pcm
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -Wno-experimental-header-units \
// RUN:   -emit-header-unit -xc++-user-header %t/hu_undef.h -o %t/hu_undef.pcm
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -Wno-experimental-header-units \
// RUN:   -emit-header-unit -xc++-user-header %t/hu_undef_only.h -o %t/hu_undef_only.pcm
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -fmodule-file=BHU=%t/BHU.pcm \
// RUN:   -fmodule-file=%t/hu_redef.pcm -Wno-experimental-header-units \
// RUN:   -fsyntax-only -verify %t/tu_hu_redef.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -fmodule-file=BHU=%t/BHU.pcm \
// RUN:   -fmodule-file=%t/hu_redef_before.pcm -Wno-experimental-header-units \
// RUN:   -fsyntax-only -verify %t/tu_hu_redef_before.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -fmodule-file=BHU=%t/BHU.pcm \
// RUN:   -fmodule-file=%t/hu_undef.pcm -Wno-experimental-header-units \
// RUN:   -fsyntax-only -verify %t/tu_hu_undef.cpp
// RUN: %clang_cc1 -std=c++20 -fmodules -fno-implicit-modules \
// RUN:   -fmodule-map-file=%t/module.modulemap -I %t \
// RUN:   -fmodule-file=AHU=%t/AHU.pcm -fmodule-file=BHU=%t/BHU.pcm \
// RUN:   -fmodule-file=%t/hu_undef_only.pcm -Wno-experimental-header-units \
// RUN:   -fsyntax-only -verify %t/tu_hu_undef_only.cpp

// 5. PCH reverting __is_pod before importing A, consumed alongside B.
// RUN: %clang_cc1 -x c++-header -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -emit-pch %t/pch_is_pod.h -o %t/pch_is_pod.pch
// RUN: %clang_cc1 -std=c++20 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache1 -I %t -Wno-keyword-compat \
// RUN:   -include-pch %t/pch_is_pod.pch -fsyntax-only -verify %t/tu_pch_is_pod.cpp

//--- module.modulemap
module A {
  header "a.h"
  export *
}
module B {
  header "b.h"
  export *
}
module D {
  header "d.h"
  export *
}
module C {
  module Sub1 {
    header "c1.h"
    export *
  }
  module Sub2 {
    header "c2.h"
    export *
  }
}
module CTrans {
  module Sub1 {
    header "ct1.h"
    export *
  }
  module Sub2 {
    header "ct2.h"
    export *
  }
}
module APois {
  header "a_pois.h"
  export *
}
module BPois {
  header "b_pois.h"
  export *
}
module PBefore {
  module Sub1 {
    header "pb1.h"
    export *
  }
  module Sub2 {
    header "pb2.h"
    export *
  }
}
module PAfter {
  module Sub1 {
    header "pa1.h"
    export *
  }
  module Sub2 {
    header "pa2.h"
    export *
  }
}
module ANamed {
  header "a_named.h"
  export *
}
module BNamed {
  header "b_named.h"
  export *
}
module AHU {
  header "a_hu.h"
  export *
}
module BHU {
  header "b_hu.h"
  export *
}

//--- a.h
#define __is_pod 1

//--- b.h
#include "a.h"
#undef __is_pod
#define __is_pod 2

//--- d.h
#include "a.h"

//--- c1.h
template <typename T> struct __is_pod {};

//--- c2.h
#include "a.h"

//--- ct1.h
template <typename T> struct __is_pod {};

//--- ct2.h
#include "d.h"

//--- tu_is_pod_cb.cpp
// expected-no-diagnostics
#include "c2.h"
#include "b.h"
static_assert(__is_pod == 2, "");

//--- tu_is_pod_c_only.cpp
// expected-no-diagnostics
#include "c2.h"
static_assert(__is_pod == 1, "");

//--- tu_is_pod_twogen.cpp
// expected-no-diagnostics
#include "c2.h"
#if __is_pod != 1
#error "expected __is_pod == 1 before importing B"
#endif
#include "b.h"
static_assert(__is_pod == 2, "");

//--- tu_is_pod_transitive.cpp
// expected-no-diagnostics
#include "ct2.h"
#include "b.h"
static_assert(__is_pod == 2, "");

//--- a_pois.h
#define POIS_BEFORE 1
#define POIS_AFTER 1

//--- b_pois.h
#include "a_pois.h"
#undef POIS_BEFORE
#define POIS_BEFORE 2
#undef POIS_AFTER
#define POIS_AFTER 2

//--- pb1.h
#pragma GCC poison POIS_BEFORE

//--- pb2.h
#include "a_pois.h"

//--- pa1.h
#include "a_pois.h"

//--- pa2.h
#pragma GCC poison POIS_AFTER

//--- tu_poison_before.cpp
#include "pb2.h"
#include "b_pois.h"
#if POIS_BEFORE != 2 // expected-error {{attempt to use a poisoned identifier}}
#error "expected POIS_BEFORE == 2 from B"
#endif

//--- tu_poison_after.cpp
#include "pa1.h"
#include "b_pois.h"
#if POIS_AFTER != 2 // expected-error {{attempt to use a poisoned identifier}}
#error "expected POIS_AFTER == 2 from B"
#endif

//--- a_named.h
struct FromA {};
#define NAMED_MAC(x) (x)

//--- b_named.h
#include "a_named.h"
#undef NAMED_MAC
#define NAMED_MAC(x) ((x) + 1)

//--- named_c.cppm
module;
struct NAMED_MAC {};
#include "a_named.h"
export module NamedC;
export FromA fa;
export NAMED_MAC nm;

//--- tu_named.cpp
// expected-no-diagnostics
import NamedC;
#include "b_named.h"
static_assert(NAMED_MAC(1) == 2, "");

//--- a_hu.h
#define HU_MAC 1
#define HU_MAC_BEFORE 1
#define HU_UNDEF 1
#define HU_UNDEF_ONLY 1

//--- b_hu.h
#include "a_hu.h"
#undef HU_MAC
#define HU_MAC 2
#undef HU_MAC_BEFORE
#define HU_MAC_BEFORE 2
#undef HU_UNDEF
#define HU_UNDEF 2
#undef HU_UNDEF_ONLY
#define HU_UNDEF_ONLY 2

//--- hu_redef.h
#include "a_hu.h"
#undef HU_MAC
#define HU_MAC 3

//--- hu_redef_before.h
#define HU_MAC_BEFORE 3
#include "a_hu.h"

//--- hu_undef.h
#include "a_hu.h"
#undef HU_UNDEF
#pragma GCC poison HU_UNDEF

//--- hu_undef_only.h
#include "a_hu.h"
#undef HU_UNDEF_ONLY

//--- tu_hu_redef.cpp
import "hu_redef.h";
#include "b_hu.h"
static_assert(HU_MAC == 2, ""); // expected-warning {{ambiguous expansion of macro 'HU_MAC'}}
// expected-note@b_hu.h:3 {{expanding this definition of 'HU_MAC'}}
// expected-note@hu_redef.h:3 {{other definition of 'HU_MAC'}}

//--- tu_hu_redef_before.cpp
import "hu_redef_before.h";
#include "b_hu.h"
static_assert(HU_MAC_BEFORE == 2, ""); // expected-warning {{ambiguous expansion of macro 'HU_MAC_BEFORE'}}
// expected-note@b_hu.h:5 {{expanding this definition of 'HU_MAC_BEFORE'}}
// expected-note@hu_redef_before.h:1 {{other definition of 'HU_MAC_BEFORE'}}

//--- tu_hu_undef.cpp
import "hu_undef.h";
#include "b_hu.h"
#if HU_UNDEF != 2 // expected-error {{attempt to use a poisoned identifier}}
#error "expected HU_UNDEF == 2 from BHU"
#endif

//--- tu_hu_undef_only.cpp
// expected-no-diagnostics
import "hu_undef_only.h";
#include "b_hu.h"
static_assert(HU_UNDEF_ONLY == 2, "");

//--- pch_is_pod.h
template <typename T> struct __is_pod {};
#include "a.h"

//--- tu_pch_is_pod.cpp
// expected-no-diagnostics
#include "b.h"
static_assert(__is_pod == 2, "");
