// RUN: %clang_cc1 -std=c++20 -emit-pch %s -o %t
// RUN: %clang_cc1 -std=c++20 -include-pch %t -verify %s

#ifndef HEADER_INCLUDED

#define HEADER_INCLUDED

struct [[clang::structural_type]] Annotated {
  constexpr Annotated(int n) : n(n) {}
private:
  int n;
};

struct NotAnnotated {
  constexpr NotAnnotated(int n) : n(n) {}
private:
  int n;
};

#else

template <auto> struct Id {};
static_assert(__is_same(Id<Annotated{1}>, Id<Annotated{1}>));
static_assert(!__is_same(Id<Annotated{1}>, Id<Annotated{2}>));

template <NotAnnotated> struct Use; // expected-error {{is not a structural type}}
// expected-note@17 {{'NotAnnotated' is not a structural type because it has a non-static data member that is not public}}

#endif
