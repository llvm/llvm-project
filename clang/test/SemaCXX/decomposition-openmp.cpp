// RUN: %clang_cc1 -fsyntax-only -verify=cxx17 -std=c++17 -fopenmp %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 -fopenmp %s

// expected-no-diagnostics

// Okay, not an OpenMP capture.
auto f() {
  int i[2] = {};
  // cxx17-note@+2{{'a' declared here}}
  // cxx17-note@+1{{'b' declared here}}
  auto [a, b] = i;
  // cxx17-warning@+1{{captured structured bindings are a C++20 extension}}
  return [=, &a] {
    // cxx17-warning@+1{{captured structured bindings are a C++20 extension}}
    return a + b;
  };
}

// Okay, not an OpenMP capture.
void foo(int);
void g() {
  #pragma omp parallel
  {
    int i[2] = {};
    // cxx17-note@+2{{'a' declared here}}
    // cxx17-note@+1{{'b' declared here}}
    auto [a, b] = i;
    // cxx17-warning@+2{{captured structured bindings are a C++20 extension}}
    // cxx17-warning@+1{{captured structured bindings are a C++20 extension}}
    auto L = [&] { foo(a+b); };
  }
}

void h() {
  int i[2] = {};
  // cxx17-note@+2{{'a' declared here}}
  // cxx17-note@+1{{'b' declared here}}
  auto [a, b] = i;
  #pragma omp parallel
  {
    // cxx17-warning@+2{{captured structured bindings are a C++20 extension}}
    // cxx17-warning@+1{{captured structured bindings are a C++20 extension}}
    foo(a + b);
  }
}

namespace std {
template <typename T> struct tuple_size;
template <unsigned long I, typename T> struct tuple_element;
} // namespace std

namespace GH63152 {
struct Pair {
  int first, second;
  template <unsigned long I> int get() const { return I == 0 ? first : second; }
};
} // namespace GH63152

template <> struct std::tuple_size<GH63152::Pair> {
  static constexpr unsigned long value = 2;
};
template <unsigned long I> struct std::tuple_element<I, GH63152::Pair> {
  using type = int;
};

namespace GH63152 {
Pair func();
void use(int);
void test() {
  // cxx17-note@+2{{'a' declared here}}
  // cxx17-note@+1{{'b' declared here}}
  const auto [a, b] = func();
  #pragma omp parallel for
  for (int i = 0; i < 3; ++i)
    // cxx17-warning@+2{{captured structured bindings are a C++20 extension}}
    // cxx17-warning@+1{{captured structured bindings are a C++20 extension}}
    use(i + a + b);
}
} // namespace GH63152
