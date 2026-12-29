// A global module fragment ends inside the PCH, and the end of the fragment is
// not the end of the translation unit.

// RUN: %clang_cc1 -std=c++20 -emit-pch -o %t.plain.pch %s
// RUN: %clang_cc1 -std=c++20 -emit-pch -fpch-instantiate-templates -o %t.inst.pch %s
// RUN: %clang_cc1 -std=c++20 -emit-pch -fpch-instantiate-templates -Wundefined-func-template -Wundefined-var-template -verify -o %t.warn.pch %s

// expected-no-diagnostics

module;

template <class T> T inner(T x) { return x; }
template <class T> T twice(T x) { return inner(x) + inner(x); }
inline int fromFragment() { return twice(1); }

export module M;

export int f() { return fromFragment() + twice(2); }
