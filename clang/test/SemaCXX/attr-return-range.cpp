// RUN: %clang_cc1 -fsyntax-only -std=c++11 -verify=warn %s
// RUN: %clang_cc1 -fsyntax-only -std=c++17 -verify=warn,cxx14 %s
// RUN: %clang_cc1 -fsyntax-only -std=c++17 -Wno-return-range -verify=nowarn %s
// RUN: %clang_cc1 -fsyntax-only -std=c++11 -DTEST_ERRORS -Wno-return-range -verify=err %s

// nowarn-no-diagnostics

#if !__has_cpp_attribute(clang::return_range)
#error "Should support [[clang::return_range]] attribute"
#endif

enum Unscoped { U_Lo = -3, U_Hi = 3 };
enum class Scoped { A = 0, B = 1 };

constexpr int kLo = -5;
constexpr int kHi = 5;

[[clang::return_range(kLo, kHi)]] int cxx11_ok() { return 0; }
[[clang::return_range(kLo, kHi)]] int cxx11_bad() { return 9; } // warn-warning {{returning value 9 outside declared 'return_range' [-5, 5]}}

[[clang::return_range(0, 1)]] bool bad_bool(); // warn-warning {{'clang::return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'bool'; ignoring the attribute}}
[[clang::return_range(0, 1)]] Scoped bad_scoped(); // warn-warning {{'clang::return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'Scoped'; ignoring the attribute}}
[[clang::return_range(0, 1)]] int *bad_ptr(); // warn-warning {{'clang::return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'int *'; ignoring the attribute}}
[[clang::return_range(U_Lo, U_Hi)]] Unscoped ok_unscoped() { return U_Lo; }

// Function references.
int fn_impl();
int (&fn_ref_ok)() __attribute__((return_range(0, 5))) = fn_impl;
int call_fn_ref() __attribute__((return_range(0, 10))) { return fn_ref_ok(); }

// Member functions and lambdas.
struct Methods {
  [[clang::return_range(0, 10)]] int ok(int x) {
    return (x >= 0 && x <= 10) ? x : 0;
  }
  [[clang::return_range(0, 10)]] int bad() {
    return -1; // warn-warning {{returning value -1 outside declared 'return_range' [0, 10]}}
  }
};

void test_lambda() {
  auto ok = []() __attribute__((return_range(0, 5))) -> int { return 3; };
  auto bad = []() __attribute__((return_range(0, 5))) -> int {
    return 9; // warn-warning {{returning value 9 outside declared 'return_range' [0, 5]}}
  };
  auto deduced_bad = []() __attribute__((return_range(0, 5))) {
    return 9; // warn-warning {{returning value 9 outside declared 'return_range' [0, 5]}}
  };
  auto deduced_double = []() __attribute__((return_range(0, 5))) { // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'double'; ignoring the attribute}}
    return 3.14;
  };
  (void)ok;
  (void)bad;
  (void)deduced_bad;
  (void)deduced_double;
}

// Templates with dependent bounds and return types.
template <int Lo, int Hi>
int tmpl_bounds() __attribute__((return_range(Lo, Hi))) {
  return Lo;
}
template int tmpl_bounds<0, 10>();
#ifdef TEST_ERRORS
template int tmpl_bounds<5, 1>(); // err-error@-5 {{'return_range' attribute range [5, 1] is empty}} \
                                  // err-note {{in instantiation of function template specialization 'tmpl_bounds<5, 1>' requested here}}
#endif

template <int Lo, int Hi>
int tmpl_body_check(int v) __attribute__((return_range(Lo, Hi))) {
  return v; // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 10]}}
}
template int tmpl_body_check<0, 10>(int); // warn-note {{in instantiation of function template specialization 'tmpl_body_check<0, 10>' requested here}}

template <typename T>
T tmpl_ret_type() __attribute__((return_range(0, 200))) {
  return T(0);
}
template int tmpl_ret_type<int>();
template double tmpl_ret_type<double>(); // warn-warning@-4 {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'double'; ignoring the attribute}} \
                                         // warn-note {{in instantiation of function template specialization 'tmpl_ret_type<double>' requested here}}
template signed char tmpl_ret_type<signed char>(); // warn-warning@-6 {{'return_range' attribute range [0, 200] exceeds the range of return type 'signed char'; ignoring the attribute}} \
                                                   // warn-note {{in instantiation of function template specialization 'tmpl_ret_type<signed char>' requested here}}

template <typename FuncPtr>
struct DepFP {
  FuncPtr fp __attribute__((return_range(0, 5))); // warn-warning {{'return_range' attribute on a field requires the field to be of function pointer type}}
};
DepFP<int (*)()> dep_fp_ok;
DepFP<int> dep_fp_bad; // warn-note {{in instantiation of template class 'DepFP<int>' requested here}}

// Invalid return_range must not cause SFINAE substitution failure.
template <typename T>
T sfinae_fn(T x) __attribute__((return_range(0, 10))) { return x; }
double call_sfinae_double(double d) { return sfinae_fn(d); } // warn-warning@-1 {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'double'; ignoring the attribute}} \
                                                             // warn-note {{in instantiation of function template specialization 'sfinae_fn<double>' requested here}}

// Dependent template redeclarations: matching bounds OK, conflicting bounds warn.
template <int A, int B>
int tmpl_redecl_dep(int x) __attribute__((return_range(0, A))); // warn-note {{previous attribute is here}}
template <int A, int B>
int tmpl_redecl_dep(int x) __attribute__((return_range(0, B))) { // warn-warning {{'return_range' attribute on redeclaration conflicts with previous declaration; ignoring the attribute}}
  return (x >= 0 && x <= A) ? x : 0;
}
template int tmpl_redecl_dep<5, 5>(int);
template int tmpl_redecl_dep<5, 10>(int); // warn-note {{in instantiation of function template specialization 'tmpl_redecl_dep<5, 10>' requested here}}

// Conversion operators, static/const/virtual methods, constructors/destructors.
struct SpecialMethods {
  SpecialMethods() __attribute__((return_range(0, 1))); // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'void'; ignoring the attribute}}
  ~SpecialMethods() __attribute__((return_range(0, 1))); // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'void'; ignoring the attribute}}
  [[clang::return_range(0, 5)]] operator int() const { return 3; }
  [[clang::return_range(0, 5)]] static int static_bad() {
    return 6; // warn-warning {{returning value 6 outside declared 'return_range' [0, 5]}}
  }
  [[clang::return_range(0, 5)]] virtual int virt_ok() const { return 2; }
};

#if __cplusplus >= 201402L
template <typename T> constexpr T kZeroTmpl = 0;
int var_tmpl_bound() __attribute__((return_range(kZeroTmpl<int>, kZeroTmpl<int> + 5))) {
  return 3;
}

auto auto_ok() __attribute__((return_range(0, 10))) { return 5; }
auto auto_bad_val() __attribute__((return_range(0, 10))) {
  return 20; // cxx14-warning {{returning value 20 outside declared 'return_range' [0, 10]}}
}
auto auto_bad_type() __attribute__((return_range(0, 10))) { // cxx14-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'double'; ignoring the attribute}}
  return 1.5;
}
auto auto_bad_bound() __attribute__((return_range(0, 200))) { // cxx14-warning {{'return_range' attribute range [0, 200] exceeds the range of return type 'signed char'; ignoring the attribute}}
  return (signed char)0;
}

bool bool_target();
auto (*deduced_fp_bool)() __attribute__((return_range(0, 1))) = &bool_target; // cxx14-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'bool'; ignoring the attribute}}
auto deduced_non_fp __attribute__((return_range(0, 1))) = 42; // cxx14-warning {{'return_range' attribute on a variable requires the variable to be of function pointer type}}
#endif
