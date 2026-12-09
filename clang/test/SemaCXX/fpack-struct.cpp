// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fsyntax-only \
// RUN:   -fpack-struct -verify %s
// expected-no-diagnostics

// -fpack-struct packs every class, as if declared with
// __attribute__((packed)), as GCC does.
struct s {
  char c;
  int i;
};

static_assert(sizeof(s) == 5, "");

template <typename T> struct tmpl {
  char c;
  T t;
};

static_assert(sizeof(tmpl<int>) == 5, "");

// So are closure types.
void f() {
  char c = 0;
  int i = 0;
  auto l = [c, i] { return c + i; };
  static_assert(sizeof(l) == 5, "");
}

// A packed class does not pack a field of a non-POD class type, unless that
// class is packed too. With -fpack-struct, it is.
struct non_pod {
  non_pod();
  int i;
};

struct has_non_pod {
  char c;
  non_pod n;
};

static_assert(sizeof(has_non_pod) == 5, "");
