// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -std=c++26 -freflection -x c++-header %t/header.h -emit-pch -o %t/header.pch
// RUN: %clang_cc1 -std=c++26 -freflection -include-pch %t/header.pch -verify %t/main.cpp

//--- header.h
using info = decltype(^^int);
consteval int plus1(int x) { return x + 1; }
constexpr auto p = plus1;
constexpr info r = ^^int;
struct S { static constexpr auto sp = plus1; };
constexpr auto q = plus1;
template <class T> constexpr bool reflects() { info x = ^^int; return true; }
static_assert(reflects<int>());
struct Base { consteval int twice(int x) const { return 2 * x; } };
struct Derived : Base {};
template <int (Derived::*M)(int) const> constexpr int call_mp(int x) { return (Derived{}.*M)(x); }
static_assert(call_mp<static_cast<int (Derived::*)(int) const>(&Base::twice)>(21) == 42);

//--- main.cpp
static_assert(p(1) == 2 && (r == ^^int) && S::sp(1) == 2);
auto use1() { return p; }        // expected-error {{cannot use variable 'p' holding a consteval-only value outside of an immediate function context}}
                                 // expected-note@header.h:3 {{declared here}}
                                 // expected-note@header.h:2 {{the address of consteval function 'plus1' is a consteval-only value}}
bool use2() { return r == info(); } // expected-error {{cannot use variable 'r' holding a consteval-only value outside of an immediate function context}}
                                    // expected-note@header.h:4 {{declared here}}
                                    // expected-note@header.h:4 {{a reflection is a consteval-only value}}
auto use3() { return S::sp; }        // expected-error {{cannot use variable 'sp' holding a consteval-only value outside of an immediate function context}}
                                     // expected-note@header.h:5 {{declared here}}
                                     // expected-note@header.h:2 {{the address of consteval function 'plus1' is a consteval-only value}}
constexpr const auto *pq = &q; // #pq
auto use4() { return *pq; }          // expected-error {{cannot use variable 'pq' holding a consteval-only value outside of an immediate function context}}
                                     // expected-note@#pq {{declared here}}
                                     // expected-note@header.h:6 {{the address of 'q' is a consteval-only value}}
auto pr = &reflects<int>; // expected-error {{non-constexpr variable 'pr' cannot be initialized with a consteval-only value}}
                          // expected-note@header.h:7 {{the address of immediate function 'reflects<int>' is a consteval-only value}}
                          // expected-note@header.h:7 {{'reflects<int>' is an immediate function because its body contains a reflection}}
auto pc = &call_mp<static_cast<int (Derived::*)(int) const>(&Base::twice)>; // expected-error {{non-constexpr variable 'pc' cannot be initialized with a consteval-only value}}
                                                                            // expected-note@header.h:11 {{the address of immediate function 'call_mp<&Base::twice>' is a consteval-only value}}
                                                                            // expected-note@header.h:11 {{'call_mp<&Base::twice>' is an immediate function because its body uses 'M', which holds a consteval-only value}}
