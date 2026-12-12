// RUN: %clang_cc1 -fsyntax-only -verify %s
// expected-no-diagnostics

// All of these function templates are distinct.
template<typename T> void f0(T) { }
template<typename T, typename U> void f0(T) { }
template<typename T, typename U> void f0(U) { }
void f0();
template<typename T> void f0(T*);
void f0(int);
template<int I> void f0();
template<typename T> void f0();



// A dependent reference to a variable template names the same template
// whether it's found directly or through a using-declaration, so these
// declarations are equivalent.
namespace GH249390 {
namespace n {
template <class T> constexpr bool v = true;
template <bool> struct S {};
} // namespace n

namespace m {
using n::v;
} // namespace m

template <class T> using A = n::S<m::v<T>>;
template <class T> using A = n::S<n::v<T>>;

template <class T> void f(n::S<m::v<T>>);
template <class T> void f(n::S<n::v<T>>) {}

void g() { f<int>({}); }
} // namespace GH249390
