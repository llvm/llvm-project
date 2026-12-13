// RUN: %clang_cc1 -std=c++98 %s -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected,cxx98-14
// RUN: %clang_cc1 -std=c++11 %s -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected,cxx98-14,cxx11-17,since-cxx11
// RUN: %clang_cc1 -std=c++14 %s -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected,cxx98-14,cxx14-17,cxx11-17,since-cxx11,since-cxx14
// RUN: %clang_cc1 -std=c++17 %s -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected,cxx14-17,cxx11-17,since-cxx11,since-cxx14,since-cxx17
// RUN: %clang_cc1 -std=c++20 %s -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected,since-cxx11,since-cxx14,since-cxx17,since-cxx20
// RUN: %clang_cc1 -std=c++23 %s -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected,since-cxx11,since-cxx14,since-cxx17,since-cxx20
// RUN: %clang_cc1 -std=c++2c %s -fexceptions -fcxx-exceptions -pedantic-errors -verify-directives -verify=expected,since-cxx11,since-cxx14,since-cxx17,since-cxx20,since-cxx26

// RUN: %clang_cc1 -std=c++98 %s -fexceptions -fcxx-exceptions -pedantic-errors -fexperimental-new-constant-interpreter -verify-directives -verify=expected,cxx98-14
// RUN: %clang_cc1 -std=c++11 %s -fexceptions -fcxx-exceptions -pedantic-errors -fexperimental-new-constant-interpreter -verify-directives -verify=expected,cxx98-14,cxx11-17,since-cxx11
// RUN: %clang_cc1 -std=c++14 %s -fexceptions -fcxx-exceptions -pedantic-errors -fexperimental-new-constant-interpreter -verify-directives -verify=expected,cxx98-14,cxx14-17,cxx11-17,since-cxx11,since-cxx14
// RUN: %clang_cc1 -std=c++17 %s -fexceptions -fcxx-exceptions -pedantic-errors -fexperimental-new-constant-interpreter -verify-directives -verify=expected,cxx14-17,cxx11-17,since-cxx11,since-cxx14,since-cxx17
// RUN: %clang_cc1 -std=c++20 %s -fexceptions -fcxx-exceptions -pedantic-errors -fexperimental-new-constant-interpreter -verify-directives -verify=expected,since-cxx11,since-cxx14,since-cxx17,since-cxx20
// RUN: %clang_cc1 -std=c++23 %s -fexceptions -fcxx-exceptions -pedantic-errors -fexperimental-new-constant-interpreter -verify-directives -verify=expected,since-cxx11,since-cxx14,since-cxx17,since-cxx20
// RUN: %clang_cc1 -std=c++2c %s -fexceptions -fcxx-exceptions -pedantic-errors -fexperimental-new-constant-interpreter -verify-directives -verify=expected,since-cxx11,since-cxx14,since-cxx17,since-cxx20,since-cxx26

namespace cwg3106 { // cwg3106: 2.7
#if __cplusplus >= 201103L
const char str[9] = R"(\u{1234})";
#endif
} // namespace cwg3106

namespace cwg3128 { // cwg3128: 2.7
#if __cplusplus >= 201103L
void f();
static_assert(noexcept(noexcept(f())), "");
#endif
} // namespace cwg3128

namespace cwg3129 { // cwg3129: 3.0

float huge_f = 1e10000000000F;
// expected-warning-re@-1 {{magnitude of floating-point constant too large for type 'float'; maximum is {{.*}}}}
float tiny_f = 1e-1000000000F;
// expected-warning-re@-1 {{magnitude of floating-point constant too small for type 'float'; minimum is {{.*}}}}

double huge_d = 1e10000000000;
// expected-warning-re@-1 {{magnitude of floating-point constant too large for type 'double'; maximum is {{.*}}}}
double tiny_d = 1e-1000000000;
// expected-warning-re@-1 {{magnitude of floating-point constant too small for type 'double'; minimum is {{.*}}}}

long double huge_ld = 1e10000000000L;
// expected-warning-re@-1 {{magnitude of floating-point constant too large for type 'long double'; maximum is {{.*}}}}
long double tiny_ld = 1e-1000000000L;
// expected-warning-re@-1 {{magnitude of floating-point constant too small for type 'long double'; minimum is {{.*}}}}

} // namespace cwg3129

namespace cwg3135 { // cwg3135: 23
#if __cplusplus >= 201703L
struct Pinned {
  Pinned(const Pinned&) = delete; // #cwg3135-pinned-ctor
  Pinned& operator=(const Pinned&) = delete;
};

struct Source {
  operator Pinned&&() const;
  
  template<int>
  Source get() noexcept;
};
} // namespace cwg3135

namespace std {
  template<typename> struct tuple_size;
  template<int, typename> struct tuple_element;

  template<>
  struct tuple_size<cwg3135::Source> {
    static constexpr int value = 1;
  };
  
  template<>
  struct tuple_element<0, cwg3135::Source> { using type = cwg3135::Pinned; };
} // namespace std

namespace cwg3135 {
// CWG3135: `x` is of type Pinned rather than Pinned&&. 
// This leads to the deleted copy ctor being called.
auto [x] = Source{};
// since-cxx17-error@-1 {{initializing binding of type 'Pinned' invokes deleted constructor}}
//   since-cxx17-note@-2 {{in implicit initialization of binding declaration 'x'}}
//   since-cxx17-note@#cwg3135-pinned-ctor {{'Pinned' has been explicitly marked deleted here}}
#endif
} // namespace cwg3135

namespace cwg3151 { // cwg3151: 2.7
#if __cplusplus >= 201402L
auto lambda = []{};
struct S : decltype(lambda) {};
static_assert(!__is_final(decltype(lambda)), "");
#endif
} // namespace cwg3151

namespace cwg3156 { // cwg3156: 3.5
#if __cplusplus >= 202002L
struct C { // #cwg3156-C
  C(int) = delete; // #cwg3156-C-int
  C(){};
};

decltype([b = C(3)](){ return 4; }()) x;
// since-cxx20-error@-1 {{functional-style cast from 'int' to 'C' uses deleted function}}
//   since-cxx20-note@#cwg3156-C-int {{candidate constructor has been explicitly deleted}}
//   since-cxx20-note@#cwg3156-C {{candidate constructor (the implicit copy constructor)}}
//   since-cxx20-note@#cwg3156-C {{candidate constructor (the implicit move constructor)}}
#endif
} // namespace cwg3156

// cwg3172: na

namespace cwg3189 { // cwg3189: 24 c++26 tentatively ready 2026-05-19
#if __cplusplus > 202302L
union U1 {
  int a = 42;
  long b;
} u1;
union U2 {
  U2(int i) : i(i) {}
  int i;
} u2(5);

struct NT { ~NT(); };
// The members of an anonymous union are variant members of the enclosing
// class, whose user-provided constructor deletes its destructor.
struct S {
  S(int); // #cwg3189-S-ctor
  union {
    NT n; // #cwg3189-S-n
  };
};
void f() { S s(1); }
// since-cxx26-error@-1 {{attempt to use a deleted function}}
//   since-cxx26-note@#cwg3189-S-n {{destructor of 'S' is implicitly deleted because variant member 'n' has a non-trivial destructor and 'S' has a user-provided constructor}}
//   since-cxx26-note@#cwg3189-S-ctor {{user-provided constructor declared here}}
union V { NT n; };
static_assert(__is_trivially_destructible(V), "");
#endif
} // namespace cwg3189
