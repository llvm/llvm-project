// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Fn.cppm -o %t/Fn.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Ty.cppm -o %t/Ty.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Tmpl.cppm -o %t/Tmpl.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Var.cppm -o %t/Var.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/OpT.cppm -o %t/OpT.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Op.cppm -o %t/Op.pcm \
// RUN:   -fmodule-file=OpT=%t/OpT.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/NsOnly.cppm -o %t/NsOnly.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Unused.cppm -o %t/Unused.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Reexport.cppm -o %t/Reexport.pcm \
// RUN:   -fmodule-file=Ty=%t/Ty.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Src.cppm -o %t/Src.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/Usg.cppm -o %t/Usg.pcm \
// RUN:   -fmodule-file=Src=%t/Src.pcm
//
// RUN: %clang_cc1 -std=c++20 -fsyntax-only %t/use.cpp -fprebuilt-module-path=%t \
// RUN:   -Wunused-module-import -verify
// The warning is off by default.
// RUN: %clang_cc1 -std=c++20 -fsyntax-only %t/use.cpp -fprebuilt-module-path=%t \
// RUN:   -verify=off
//
// Partitions.
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/M-used.cppm -o %t/M-used.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/M-unused.cppm -o %t/M-unused.pcm
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/M-exported.cppm -o %t/M-exported.pcm
// RUN: %clang_cc1 -std=c++20 -fsyntax-only %t/M.cppm -Wunused-module-import -verify \
// RUN:   -fmodule-file=M:used=%t/M-used.pcm -fmodule-file=M:unused=%t/M-unused.pcm \
// RUN:   -fmodule-file=M:exported=%t/M-exported.pcm -fmodule-file=Unused=%t/Unused.pcm

//--- Fn.cppm
export module Fn;
export int fn();
export namespace shared { int fn2(); }

//--- Ty.cppm
export module Ty;
export struct Ty { int x; };

//--- Tmpl.cppm
export module Tmpl;
export template <class T> struct Box { T t; };

//--- Var.cppm
export module Var;
export int var;

//--- OpT.cppm
export module OpT;
export namespace n { struct S {}; }

//--- Op.cppm
export module Op;
import OpT;
export namespace n { S operator+(S, S); }

//--- NsOnly.cppm
export module NsOnly;
export namespace shared { int nsonly(); }

//--- Unused.cppm
export module Unused;
export int unused();

//--- Reexport.cppm
export module Reexport;
export import Ty;

//--- Src.cppm
export module Src;
export int src();

//--- Usg.cppm
export module Usg;
import Src;
export using ::src;

//--- hdr.h
import Unused; // expected-warning {{import of module 'Unused' is not used}}

//--- use.cpp
// off-no-diagnostics
import Fn;
import Tmpl;
import Var;
import OpT;
import Op;
import NsOnly; // expected-warning {{import of module 'NsOnly' is not used}}
#include "hdr.h"
import Reexport;
import Usg;

int f() {
  Box<Ty> b;           // Tmpl, and Ty through Reexport
  n::S s;
  (void)(s + s);       // Op, found only by ADL
  return fn() + var + shared::fn2() + src();
}

//--- M-used.cppm
export module M:used;
export int used();

//--- M-unused.cppm
export module M:unused;
export int unused_part();

//--- M-exported.cppm
export module M:exported;
export int exported();

//--- M.cppm
export module M;
import :used;
import :unused; // expected-warning {{import of module partition 'M:unused' is not used}}
export import :exported;
export import Unused;

export int g() { return used(); }
