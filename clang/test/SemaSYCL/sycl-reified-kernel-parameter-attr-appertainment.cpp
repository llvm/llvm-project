// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++17 -fsyntax-only -fsycl-is-host -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++17 -fsyntax-only -fsycl-is-device -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fsyntax-only -fsycl-is-host -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++20 -fsyntax-only -fsycl-is-device -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++23 -fsyntax-only -fsycl-is-host -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++23 -fsyntax-only -fsycl-is-device -fcxx-exceptions -verify %s

// These tests validate appertainment for the sycl_reified_kernel_parameter
// attribute.


////////////////////////////////////////////////////////////////////////////////
// Ignored declarations.
////////////////////////////////////////////////////////////////////////////////

// Class declaration with GNU attribute spelling.
// expected-warning@+1 {{unknown attribute 'sycl_reified_kernel_parameter' ignored}}
struct __attribute__((sycl_reified_kernel_parameter)) ignored1 {};

// Class declaration with GNU attribute spelling.
// expected-warning@+1 {{unknown attribute 'sycl_reified_kernel_parameter' ignored}}
struct ignored2 {} __attribute__((sycl_reified_kernel_parameter));


////////////////////////////////////////////////////////////////////////////////
// Valid declarations.
////////////////////////////////////////////////////////////////////////////////

// Class declaration at global scope.
struct [[clang::sycl_reified_kernel_parameter]] ok1;

// Class definition at global scope.
struct [[clang::sycl_reified_kernel_parameter]] ok2 {};

// Class redeclaration at global scope.
struct [[clang::sycl_reified_kernel_parameter]] ok3;
struct [[clang::sycl_reified_kernel_parameter]] ok3 {};

// Class redeclaration after declaration without the attribute at global scope.
struct ok4;
struct [[clang::sycl_reified_kernel_parameter]] ok4 {};

// Class definition without the attribute after a declaration with it at global
// scope.
struct [[clang::sycl_reified_kernel_parameter]] ok5;
struct ok5 {};

// Class template definition at global scope.
template<typename>
struct [[clang::sycl_reified_kernel_parameter]] ok6 {};

// Class template partial specialization at global scope.
template<typename>
struct ok7;
template<typename T>
struct [[clang::sycl_reified_kernel_parameter]] ok7<T*> {};

// Class template explicit specialization at global scope.
template<typename>
struct ok8;
template<>
struct [[clang::sycl_reified_kernel_parameter]] ok8<int> {};

// Class template explicit instantiation at global scope.
template<typename>
struct [[clang::sycl_reified_kernel_parameter]] ok9 {};
template struct ok9<int>;

// Class declaration at namespace scope.
namespace NS10 {
struct [[clang::sycl_reified_kernel_parameter]] ok10 {};
}

// Member class declaration.
struct S11 {
  struct [[clang::sycl_reified_kernel_parameter]] ok11 {};
};

// Dependent member class declaration.
template<typename T>
struct S12 {
  struct [[clang::sycl_reified_kernel_parameter]] ok12 { T dm; };
};
template struct S12<int>::ok12;

// Member class template declaration.
struct S13 {
  template<typename T>
  struct [[clang::sycl_reified_kernel_parameter]] ok13 { T dm; };
};
template struct S13::ok13<int>;

#if __cplusplus >= 202002L
// Constrained class template declaration.
template<typename>
struct ok14;
template<typename T>
requires (T{} == 0)
struct [[clang::sycl_reified_kernel_parameter]] ok14<T> {};
template struct ok14<int>;

// Constrained member class template declaration.
struct S15 {
  template<typename>
  struct ok15;
  template<typename T>
  requires (T{} == 0)
  struct [[clang::sycl_reified_kernel_parameter]] ok15<T> {};
};
template struct S15::ok15<int>;
#endif

// Union declaration at global scope.
union [[clang::sycl_reified_kernel_parameter]] ok16 {};

// Defining typedef declaration.
typedef struct [[clang::sycl_reified_kernel_parameter]] ok17 {} ok17;

// Defining type alias declaration.
using ok18 = struct [[clang::sycl_reified_kernel_parameter]] ok18 {};

// Declaration with other standard attributes.
struct [[clang::sycl_reified_kernel_parameter]] [[deprecated]] [[maybe_unused]] [[nodiscard]] ok19 {};


////////////////////////////////////////////////////////////////////////////////
// Invalid declarations.
////////////////////////////////////////////////////////////////////////////////

// Empty declaration.
// expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
[[clang::sycl_reified_kernel_parameter]];

// Class redeclaration after definition without the attribute at global scope.
// expected-note@+1 {{previous definition is here}}
struct bad1 {};
// expected-warning@+1 {{attribute declaration must precede definition}}
struct [[clang::sycl_reified_kernel_parameter]] bad1;

// Typedef declaration.
struct B2;
// expected-error@+1 {{'clang::sycl_reified_kernel_parameter' attribute cannot be applied to types}}
typedef B2 [[clang::sycl_reified_kernel_parameter]] bad2;

// Type alias declaration.
struct B3;
// expected-error@+1 {{'clang::sycl_reified_kernel_parameter' attribute cannot be applied to types}}
using bad3 = [[clang::sycl_reified_kernel_parameter]] B3;

// Enum declaration.
// expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
enum [[clang::sycl_reified_kernel_parameter]] bad4 {};

// Function declaration.
// expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
[[clang::sycl_reified_kernel_parameter]]
void bad5();

// Variable declaration.
// expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
[[clang::sycl_reified_kernel_parameter]]
int bad6;

#if __cplusplus >= 202002L
// Concept declaration.
// expected-warning@+2 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
template<typename>
concept bad7 [[clang::sycl_reified_kernel_parameter]] = true;
#endif

// Data member declaration.
struct B8 {
  // expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
  [[clang::sycl_reified_kernel_parameter]]
  int bad8;
};

// Member function declaration.
struct B9 {
  // expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
  [[clang::sycl_reified_kernel_parameter]]
  void bad9();
};

// Member enum declaration.
struct B10 {
  // expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
  enum [[clang::sycl_reified_kernel_parameter]] bad10 {};
};

// Namespace declaration.
// expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
namespace [[clang::sycl_reified_kernel_parameter]] bad11 {}

// Enumerator declaration.
enum B12 {
  // expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
  bad12 [[clang::sycl_reified_kernel_parameter]]
};

// Function parameter declaration.
// expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
void b13(int bad13 [[clang::sycl_reified_kernel_parameter]]);

// Function template parameter declaration.
// FIXME: Clang currently ignores attributes that appear in template parameters
// FIXME: and the C++ standard is unclear regarding whether such attributes are
// FIXME: permitted. P3324 (Attributes for namespace aliases, template
// FIXME: parameters, and lambda captures) seeks to clarify the situation.
// FIXME-expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
template<int bad14 [[clang::sycl_reified_kernel_parameter]]>
void b14();

// Constructor declaration.
struct B15 {
  // expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
  [[clang::sycl_reified_kernel_parameter]]
  B15();
};

// Destructor declaration.
struct B16 {
  // expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute only applies to classes}}
  [[clang::sycl_reified_kernel_parameter]]
  ~B16();
};

// Statement.
void b17() {
  // expected-error@+1 {{'clang::sycl_reified_kernel_parameter' attribute cannot be applied to a statement}}
  [[clang::sycl_reified_kernel_parameter]];
}

// Empty declaration at class scope.
struct B18 {
  // expected-warning@+1 {{declaration does not declare anything}}
  [[clang::sycl_reified_kernel_parameter]];
};
