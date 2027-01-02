// Check that "inline declaration of X follows non-inline definition" isn't
// diagnosed when an inline declaration precedes the definition, even if the
// most recent redeclaration (merged from modules) is non-inline.
//
// RUN: rm -rf %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 %t/a.cppm -emit-module-interface -o %t/a.pcm
// RUN: %clang_cc1 -std=c++20 %t/b.cppm -emit-module-interface -o %t/b.pcm
// RUN: %clang_cc1 -std=c++20 %t/use-ab.cpp -fprebuilt-module-path=%t -fsyntax-only -verify
// RUN: %clang_cc1 -std=c++20 %t/use-ba.cpp -fprebuilt-module-path=%t -fsyntax-only -verify
//
// RUN: %clang_cc1 -std=c++20 %t/a.cppm -emit-reduced-module-interface -o %t/a.pcm
// RUN: %clang_cc1 -std=c++20 %t/b.cppm -emit-reduced-module-interface -o %t/b.pcm
// RUN: %clang_cc1 -std=c++20 %t/use-ab.cpp -fprebuilt-module-path=%t -fsyntax-only -verify
// RUN: %clang_cc1 -std=c++20 %t/use-ba.cpp -fprebuilt-module-path=%t -fsyntax-only -verify

//--- fwd.h
void f();
template <class T> void g(T);
extern int v;
template <class T> extern int vt;

//--- def.h
inline void f() {}
template <class T> inline void g(T) {}
inline int v = 0;
template <class T> inline int vt = 0;

//--- a.cppm
module;
#include "fwd.h"
export module a;
export using ::f;
export using ::g;
export using ::v;
export using ::vt;

//--- b.cppm
module;
#include "fwd.h"
#include "def.h"
export module b;
export using ::f;
export using ::g;
export using ::v;
export using ::vt;

//--- use-ab.cpp
// expected-no-diagnostics
import a;
import b;
#include "fwd.h"
#include "def.h"
int use() { f(); g(0); return v + vt<int>; }

//--- use-ba.cpp
// expected-no-diagnostics
import b;
import a;
#include "fwd.h"
#include "def.h"
int use() { f(); g(0); return v + vt<int>; }
