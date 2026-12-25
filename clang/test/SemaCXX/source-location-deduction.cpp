// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify %s
// expected-no-diagnostics

// A source location builtin in a function template's declaration must not
// stay value-dependent after template argument deduction substitutes into it.

namespace std {
struct source_location {
  struct __impl {
    const char *_M_file_name;
    const char *_M_function_name;
    unsigned _M_line;
    unsigned _M_column;
  };
};
} // namespace std

template <typename T> constexpr T val() { return T(); }

template <typename T>
decltype(val<T>(), __builtin_FUNCTION()) func(T) { return ""; }
template const char *func(int);

template <typename T>
auto func_trailing(T) -> decltype(val<T>(), __builtin_FUNCTION()) {
  return "";
}
template const char *func_trailing(int);

template <typename T>
decltype(val<T>(), __builtin_source_location()) loc(T) { return nullptr; }
template const std::source_location::__impl *loc(int);

struct S {
  template <typename T>
  decltype(val<T>(), __builtin_FUNCTION()) m(T) { return ""; }
};
template const char *S::m(int);

// A member template of a class template: instantiating TS<int> gives the
// builtin the context TS<int>, which deduction must keep.
template <typename U> struct TS {
  template <typename T>
  decltype(val<T>(), __builtin_FUNCTION()) m(T) { return ""; }
};
template const char *TS<int>::m(int);

// Outside of a function body, __builtin_FUNCTION() is "", as in GCC.
template <char C> struct Ch {};
template <typename T>
auto first(T) -> Ch<(val<T>(), __builtin_FUNCTION()[0])> { return {}; }
template Ch<'\0'> first(int);

// Default template arguments and exception specifications are not
// substituted in the templated declaration's context; check they still work.
template <typename T, typename U = decltype(val<T>(), __builtin_FUNCTION())>
U dta(T) { return ""; }
template const char *dta(int);

template <typename T>
void nf(T) noexcept(sizeof(val<T>(), __builtin_FUNCTION()) > 0) {}
template <typename T>
void nl(T) noexcept(sizeof(val<T>(), __builtin_source_location()) > 0) {}
void (*pnf)(int) noexcept = nf<int>;
void (*pnl)(int) noexcept = nl<int>;
