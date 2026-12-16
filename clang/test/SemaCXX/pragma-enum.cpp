// RUN: %clang_cc1 -triple s390x-ibm-zos -fzos-extensions -fsyntax-only -verify %s
// expected-no-diagnostics

enum E_default { E_def_val = 1 };
static_assert(sizeof(E_default) == 4, "");

#pragma enum(small)
enum E_small { E_s_val = 1 };
static_assert(sizeof(E_small) == 1, "");

// Enums with a fixed underlying type are not affected.
enum class E_scoped { E_sc_val };
static_assert(sizeof(E_scoped) == 4, "");
enum E_fixed : int { E_fx_val };
static_assert(sizeof(E_fixed) == 4, "");
#pragma enum(pop)

// The pragma can be used inside a class.
struct S {
#pragma enum(small)
  enum Inner { I_A } m1;
  static_assert(sizeof(Inner) == 1, "");
#pragma enum(pop)
  enum Inner2 { I_B } m2;
  static_assert(sizeof(Inner2) == 4, "");
};

// The pragma can follow the closing brace of a class definition.
struct S2 { int x; } _Pragma("enum(small)");
enum E_after_struct { E_as_val = 1 };
static_assert(sizeof(E_after_struct) == 1, "");
#pragma enum(pop)
