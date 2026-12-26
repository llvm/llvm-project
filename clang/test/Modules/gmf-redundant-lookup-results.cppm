// Test that looking up a name finds one declaration of an entity that the global
// module fragments of several modules declare, unless it matters which of the
// declarations is found.
//
// RUN: rm -rf %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 %t/a.cppm -emit-reduced-module-interface -o %t/a.pcm
// RUN: %clang_cc1 -std=c++20 %t/b.cppm -emit-reduced-module-interface -o %t/b.pcm
// RUN: %clang_cc1 -std=c++20 %t/c.cppm -emit-reduced-module-interface -o %t/c.pcm
//
// RUN: %clang_cc1 -std=c++20 %t/use.cpp -fprebuilt-module-path=%t -fsyntax-only -verify
//
// Look names up one at a time.
// RUN: %clang_cc1 -std=c++20 %t/use.cpp -fprebuilt-module-path=%t -fsyntax-only \
// RUN:   -ast-dump-lookups -ast-dump-filter=ns > %t/lookups.txt
// RUN: FileCheck %t/use.cpp --check-prefix=SAME --input-file=%t/lookups.txt
// RUN: FileCheck %t/use.cpp --check-prefix=DEFAULTED --input-file=%t/lookups.txt
//
// Load all of the names in the namespace.
// RUN: %clang_cc1 -std=c++20 %t/use.cpp -fprebuilt-module-path=%t -fsyntax-only \
// RUN:   -ast-dump-all -ast-dump-lookups -ast-dump-filter=ns > %t/all.txt
// RUN: FileCheck %t/use.cpp --check-prefix=SAME --input-file=%t/all.txt
// RUN: FileCheck %t/use.cpp --check-prefix=DEFAULTED --input-file=%t/all.txt
// RUN: FileCheck %t/use.cpp --check-prefix=ARRAY --input-file=%t/all.txt
// RUN: FileCheck %t/use.cpp --check-prefix=SAME-TEMPLATE --input-file=%t/all.txt
// RUN: FileCheck %t/use.cpp --check-prefix=DEFAULTED-TEMPLATE --input-file=%t/all.txt
// RUN: FileCheck %t/use.cpp --check-prefix=TYPEDEF --input-file=%t/all.txt
// RUN: FileCheck %t/use.cpp --check-prefix=FRIEND --input-file=%t/all.txt

//--- decls.h
#pragma once
namespace ns {
struct type {};
int same(type, int);
int defaulted(type, int);
extern int array[];
template <class T, class U> struct same_template;
template <class T, class U> struct defaulted_template;
typedef int same_typedef;
struct befriender {
  friend int befriended(type);
  friend struct befriended_struct;
};
inline auto deduced = [] {};
}

//--- defaults.h
#pragma once
#include "decls.h"
// Only argument-dependent lookup finds ns::defaulted, when this is instantiated.
template <class T> int call_defaulted(T t) { return defaulted(t); }
template <class T> int call_same(T t) { return same(t, 1); }

namespace ns {
int defaulted(type, int = 1);
extern int array[2];
template <class T, class U = int> struct defaulted_template;
int befriended(type);
struct befriended_struct {};
}

//--- a.cppm
module;
#include "defaults.h"
export module a;
export using ::call_defaulted;
export using ::call_same;
export namespace ns { using ns::type; }
export inline int use_a() {
  ns::deduced();
  ns::same_template<int, int> *st = nullptr;
  ns::defaulted_template<int, int> *dt = nullptr;
  ns::befriender *bf = nullptr;
  ns::same_typedef i = 0;
  return defaulted(ns::type{}) + same(ns::type{}, 1) + ns::array[0];
}

//--- b.cppm
module;
#include "decls.h"
export module b;
export inline int use_b() {
  ns::deduced();
  ns::same_template<int, int> *st = nullptr;
  ns::defaulted_template<int, int> *dt = nullptr;
  ns::befriender *bf = nullptr;
  ns::same_typedef i = 0;
  return defaulted(ns::type{}, 1) + same(ns::type{}, 1) + ns::array[0];
}

//--- c.cppm
module;
#include "decls.h"
export module c;
export inline int use_c() {
  ns::deduced();
  ns::same_template<int, int> *st = nullptr;
  ns::defaulted_template<int, int> *dt = nullptr;
  ns::befriender *bf = nullptr;
  ns::same_typedef i = 0;
  return defaulted(ns::type{}, 1) + same(ns::type{}, 1) + ns::array[0];
}

//--- use.cpp
// expected-no-diagnostics
import a;
import b;
import c;

int x = call_same(ns::type{});
int y = call_defaulted(ns::type{});

// SAME: DeclarationName 'same'
// SAME-NEXT: Function 0x{{[^ ]*}} 'same'
// SAME-NOT: Function 0x{{[^ ]*}} 'same'

// Only one of these has the default argument, so all of them are kept.
// DEFAULTED: DeclarationName 'defaulted'
// DEFAULTED: Function 0x{{[^ ]*}} 'defaulted'
// DEFAULTED: Function 0x{{[^ ]*}} 'defaulted'
// DEFAULTED: Function 0x{{[^ ]*}} 'defaulted'

// These have different types.
// ARRAY: DeclarationName 'array'
// ARRAY: Var 0x{{[^ ]*}} 'array'
// ARRAY: Var 0x{{[^ ]*}} 'array'
// ARRAY: Var 0x{{[^ ]*}} 'array'

// SAME-TEMPLATE: DeclarationName 'same_template'
// SAME-TEMPLATE: ClassTemplate 0x{{[^ ]*}} 'same_template'
// SAME-TEMPLATE-NOT: ClassTemplate 0x{{[^ ]*}} 'same_template'

// Only one of these has the default template argument.
// DEFAULTED-TEMPLATE: DeclarationName 'defaulted_template'
// DEFAULTED-TEMPLATE: ClassTemplate 0x{{[^ ]*}} 'defaulted_template'
// DEFAULTED-TEMPLATE: ClassTemplate 0x{{[^ ]*}} 'defaulted_template'
// DEFAULTED-TEMPLATE: ClassTemplate 0x{{[^ ]*}} 'defaulted_template'

// TYPEDEF: DeclarationName 'same_typedef'
// TYPEDEF: Typedef 0x{{[^ ]*}} 'same_typedef'
// TYPEDEF-NOT: Typedef 0x{{[^ ]*}} 'same_typedef'

// Ordinary name lookup only finds the one that is not just a friend declaration.
// FRIEND: DeclarationName 'befriended'
// FRIEND: Function 0x{{[^ ]*}} 'befriended'
// FRIEND: Function 0x{{[^ ]*}} 'befriended'
// FRIEND: Function 0x{{[^ ]*}} 'befriended'
