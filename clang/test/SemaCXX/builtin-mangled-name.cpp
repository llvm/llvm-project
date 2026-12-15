// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -fno-rtti -fsyntax-only -verify -DITANIUM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -fno-rtti -fsyntax-only -verify -DITANIUM -fexperimental-new-constant-interpreter %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fno-rtti -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++20 -fno-rtti -fsyntax-only -verify -fexperimental-new-constant-interpreter %s

constexpr bool equal(const char8_t *LHS, const char8_t *RHS) {
  while (*LHS && *LHS == *RHS) {
    ++LHS;
    ++RHS;
  }
  return *LHS == *RHS;
}

static_assert(__is_same(decltype(__builtin_mangled_name(int)), const char8_t *));

#ifdef ITANIUM
constexpr char8_t ExpectedIntName[] = u8"_ZTSi";
#else
constexpr char8_t ExpectedIntName[] = u8"?AH";
#endif
constexpr const char8_t *IntName = __builtin_mangled_name(int);
static_assert(equal(IntName, ExpectedIntName));
static_assert(IntName[sizeof(ExpectedIntName) - 1] == u8'\0');

using IntAlias = int;
static_assert(equal(__builtin_mangled_name(IntAlias), IntName));
static_assert(!equal(__builtin_mangled_name(long), IntName));
static_assert(!equal(__builtin_mangled_name(const int), IntName));
static_assert(!equal(__builtin_mangled_name(int &), IntName));
static_assert(!equal(__builtin_mangled_name(int[3]),
                     __builtin_mangled_name(int[4])));

struct Incomplete;
static_assert(__builtin_mangled_name(Incomplete)[0] != u8'\0');
static_assert(__builtin_mangled_name(void)[0] != u8'\0');
static_assert(__builtin_mangled_name(int())[0] != u8'\0');

template <class T> constexpr const char8_t *name() {
  return __builtin_mangled_name(T);
}
static_assert(equal(name<int>(), IntName));
static_assert(!equal(name<long>(), IntName));

void invalid(int value) {
  __builtin_mangled_name();          // expected-error {{expected a type}}
  __builtin_mangled_name(int, long); // expected-error {{type trait requires 1 argument; have 2 arguments}}
  __builtin_mangled_name(value);     // expected-error {{unknown type name 'value'}}
}
