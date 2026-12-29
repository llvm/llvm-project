// RUN: %clang_cc1 -std=c++14 -fsyntax-only -verify -Wno-c++17-extensions %s
// RUN: %clang_cc1 -std=c++17 -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s

struct Num {
  int n;
  constexpr operator int() const { return n; }
};

struct S {
  int add = Num{1} + Num{2};
  int negate = -Num{1};
};

constexpr S before{};

constexpr int operator+(const Num &, const Num &) {
  return 9;
}

constexpr int operator-(const Num &) {
  return 9;
}

constexpr S after{};
constexpr S paren = S();

static_assert(before.add == 3);
static_assert(before.negate == -1);
static_assert(after.add == 3);
static_assert(after.negate == -1);
static_assert(paren.add == 3);
static_assert(paren.negate == -1);
