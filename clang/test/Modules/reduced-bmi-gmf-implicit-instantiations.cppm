// Test that a reduced BMI doesn't write the implicit instantiations of global
// module fragment templates that only the module unit's own code needs, and
// that an importer instantiates them itself when it needs them.
//
// RUN: rm -rf %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/unused.cppm -emit-module-interface -o %t/unused-full.pcm
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/unused-full.pcm | FileCheck %t/unused.cppm --check-prefix=FULL
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/unused.cppm -emit-reduced-module-interface -o %t/unused.pcm
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/unused.pcm | FileCheck %t/unused.cppm
//
// The elision can be disabled, and importers can use the resulting BMI without
// passing the flag themselves.
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/unused.cppm -emit-reduced-module-interface \
// RUN:   -fno-modules-elide-unused-gmf-instantiations -o %t/unused-keep.pcm
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/unused-keep.pcm | FileCheck %t/unused.cppm --check-prefix=FULL
//
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/used.cppm -emit-reduced-module-interface -o %t/used.pcm
// RUN: llvm-bcanalyzer --dump --disable-histogram %t/used.pcm | FileCheck %t/used.cppm
//
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/use.cpp -fmodule-file=unused=%t/unused.pcm \
// RUN:   -fmodule-file=used=%t/used.pcm -emit-llvm -o - | FileCheck %t/use.cpp
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/use.cpp -fmodule-file=unused=%t/unused-keep.pcm \
// RUN:   -fmodule-file=used=%t/used.pcm -emit-llvm -o - | FileCheck %t/use.cpp

//--- box.h
template <typename T>
struct box {
  T value;
  T get() const { return value; }
};

//--- unused.cppm
module;
#include "box.h"
export module unused;
export using ::box;

// box<int> is only needed by the body of a non-inline function, which the
// reduced BMI doesn't contain.
export int unused_get(int v) { return box<int>{v}.get(); }

// FULL: <DECL_CLASS_TEMPLATE_SPECIALIZATION
// CHECK-NOT: <DECL_CLASS_TEMPLATE_SPECIALIZATION

//--- used.cppm
module;
#include "box.h"
export module used;

// box<long> is needed by an inline function, which importers can use.
export inline long used_get(long v) { return box<long>{v}.get(); }

// CHECK: <DECL_CLASS_TEMPLATE_SPECIALIZATION

//--- use.cpp
import unused;
import used;

int f(int v) { return box<int>{v}.get() + unused_get(v) + used_get(v); }

// CHECK-DAG: define {{.*}} @_ZNK3boxIiE3getEv(
// CHECK-DAG: define {{.*}} @_ZNK3boxIlE3getEv(
