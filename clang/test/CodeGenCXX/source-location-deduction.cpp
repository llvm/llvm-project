// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s

// A source location builtin in a function template's declaration must not
// stay value-dependent after template argument deduction substitutes into it,
// or code generation sees a dependent type.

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
decltype(val<T>(), __builtin_FUNCTION()) func(T);

template <typename T>
auto func_trailing(T) -> decltype(val<T>(), __builtin_FUNCTION());

template <typename T>
decltype(val<T>(), __builtin_source_location()) loc(T);

struct S {
  template <typename T>
  decltype(val<T>(), __builtin_FUNCTION()) m(T);
};

template <typename U> struct TS {
  template <typename T>
  decltype(val<T>(), __builtin_FUNCTION()) m(T);
};

template <char C> struct Ch {};
template <typename T>
auto first(T) -> Ch<(val<T>(), __builtin_FUNCTION()[0])>;

template <typename T, typename U = decltype(val<T>(), __builtin_FUNCTION())>
U dta(T);

// CHECK: @p_func = global ptr null
decltype(func(0)) p_func = nullptr;
// CHECK: @p_func_trailing = global ptr null
decltype(func_trailing(0)) p_func_trailing = nullptr;
// CHECK: @p_loc = global ptr null
decltype(loc(0)) p_loc = nullptr;
// CHECK: @p_m = global ptr null
decltype(S().m(0)) p_m = nullptr;
// CHECK: @p_ts = global ptr null
decltype(TS<int>().m(0)) p_ts = nullptr;
// CHECK: @p_first = global %struct.Ch zeroinitializer
decltype(first(0)) p_first;
// CHECK: @p_dta = global ptr null
decltype(dta(0)) p_dta = nullptr;
