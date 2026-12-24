// RUN: split-file %s %t
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -emit-pch -x c++-header %t/cache.h -o %t/cache.pch
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -emit-llvm %t/text.cpp -o %t/text.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -include-pch %t/cache.pch -emit-llvm %t/pch.cpp -o %t/pch.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -DDELTA=1 -emit-llvm %t/text.cpp -o %t/changed.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -DEARLY -emit-llvm %t/lexical.cpp -o %t/early.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -emit-llvm %t/lexical.cpp -o %t/late.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -emit-llvm %t/default.cpp -o %t/explicit.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -DUSE_DEFAULT -emit-llvm %t/default.cpp -o %t/default.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fodr-check -DDEFAULT=1 -emit-llvm %t/default.cpp -o %t/default-changed.ll
// RUN: %python %S/Inputs/check-odr-function-hash-state.py %t/text.ll %t/pch.ll %t/changed.ll %t/early.ll %t/late.ll %t/explicit.ll %t/default.ll %t/default-changed.ll

// Member function-template instantiations are compared through their primary
// class or function template definition. PCH serialization retains those
// native hashes, while genuine body and default-argument changes are detected.

//--- cache.h
#ifndef DELTA
#define DELTA 0
#endif
struct CacheBox {
  template <class T> static T sample(T value) { return value + DELTA; }
};
extern template int CacheBox::sample<int>(int);

//--- text.cpp
#include "cache.h"
template int CacheBox::sample<int>(int);

//--- pch.cpp
template int CacheBox::sample<int>(int);

//--- lexical.cpp
struct Owner {
  template <class T> static void run(T *);
};

// Instantiating before the out-of-line definition is seen gives the
// specialization the in-class declaration's lexical context. The primary
// out-of-line member template is collected with the same hash in both cases.
#ifdef EARLY
void first_call() { Owner::run<int>(nullptr); }
#endif
template <class T> void Owner::run(T *) {}
void second_call() { Owner::run<int>(nullptr); }

//--- default.cpp
#ifndef DEFAULT
#define DEFAULT 0
#endif
struct DefaultBox {
  template <class T> static int sample(int value = DEFAULT) { return value; }
};
int call() {
#ifdef USE_DEFAULT
  return DefaultBox::sample<long>();
#else
  return DefaultBox::sample<long>(0);
#endif
}
