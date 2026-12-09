//===-- ExpandStructuredBindingTests.cpp ------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TweakTesting.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace clang {
namespace clangd {
namespace {

TWEAK_TEST(ExpandStructuredBinding);
std::string MiniStd = R"cpp(
    namespace std {
      using size_t = unsigned;
      template<class T, T V> struct integral_constant { static constexpr T value = V; };
      template <class T> struct tuple_size;
      template <size_t I, class T> struct tuple_element;
      template <typename U, typename V> struct pair { U _first; V _second; };
      template <typename U, typename V> pair<U, V> make_pair(U u, V v);
      // Tuple protocol for pair
      template <typename U, typename V>
      struct tuple_size<pair<U, V>> { static constexpr int value = 2; };
      template <typename U, typename V>
      struct tuple_element<0, pair<U, V>> { using type = U; };
      template <typename U, typename V>
      struct tuple_element<1, pair<U, V>> { using type = V; };
      template <size_t I, typename U, typename V>
      typename tuple_element<I, pair<U, V>>::type& get(pair<U, V>& p);
      template <size_t I, typename U, typename V>
      typename tuple_element<I, pair<U, V>>::type&& get(pair<U, V>&& p);
      // Map class
      template<typename U, typename V> struct map {
        pair<const U, V> *begin();
        pair<const U, V> *end();
        pair<pair<const U, V>*, bool> insert(pair<U, V>&&);
      };
      namespace ranges {
        template <typename I> struct subrange {};
        template <size_t N, class I>
        I get(const subrange<I> &);
      }
      // Tuple protocol for subrange
      template <class I>
      struct tuple_size<ranges::subrange<I>> { static constexpr int value = 2; };
      template <class I>
      struct tuple_element<0, ranges::subrange<I>> { using type = I; };
      template <class I>
      struct tuple_element<1, ranges::subrange<I>> { using type = I; };
      // complex
      template <typename T> struct complex { complex() = default; T r, i; };
      // Tuple protocol for complex
      template <typename U>
      struct tuple_size<complex<U>> { static constexpr int value = 2; };
      template <size_t I, typename U>
      struct tuple_element<I, complex<U>> { using type = U; };
      template <size_t I, typename U>
      typename tuple_element<I, complex<U>>::type& get(complex<U>& p);
      template <size_t I, typename U>
      typename tuple_element<I, complex<U>>::type&& get(complex<U>&& p);
    }
)cpp";

TEST_F(ExpandStructuredBindingTest, RejectionTest) {
  ExtraArgs = {"-std=c++17"};

  // Has private field
  EXPECT_UNAVAILABLE(R"cpp(
    class A {
    public: int a;
    private: int b;
    };
    auto ^X = A{};
  )cpp");

  // Class and a base class have fields
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a; };
    struct B : A {};
    struct C : B { int b; };
    auto ^X = C{};
  )cpp");

  // Two base classes have fields
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a; };
    struct B { int b; };
    struct C : A, B {};
    auto ^X = C{};
  )cpp");

  // Base class with public fields is private in the derived class
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    class B : private A {};
    auto ^X = B{};
  )cpp");

  // Diamond inheritance with fields in the bottom base
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a; };
    struct B : A {};
    struct C : A {};
    struct D : B, C {};
    auto ^X = D{};
  )cpp");

  // Dependent on template base class
  EXPECT_UNAVAILABLE(R"cpp(
    template <class T>
    struct A : T {
      int a;
      void foo() { auto ^X = *this; }
    };
  )cpp");

  // Typename instead of auto
  EXPECT_UNAVAILABLE(R"cpp(
    struct A {int a; };
    A ^X = A{};
  )cpp");

  // decltype auto instead of auto
  EXPECT_UNAVAILABLE(R"cpp(
    struct A {int a; };
    decltype(auto) ^X = A{};
  )cpp");

  // Union member
  EXPECT_UNAVAILABLE(R"cpp(
    struct A {
      int a;
      union { int b; int c; };
    };
    auto ^X = A{};
  )cpp");

  // Reserved fields
  EXPECT_UNAVAILABLE(R"cpp(
    struct iterator { int *_M_cur, *_M_first, *_M_last; };
    auto ^X = iterator{};
  )cpp");

  // Multiple declarations in one statement
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    void foo() { auto ^X = A{}, Y = A{}; }
  )cpp");
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    void foo() { auto X = A{}, ^Y = A{}; }
  )cpp");
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    auto ^X = A{}, Y = A{};
  )cpp");
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    auto X = A{}, ^Y = A{};
  )cpp");
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    namespace ns{ auto ^X = A{}, Y = A{}; }
  )cpp");
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    namespace ns{ auto X = A{}, ^Y = A{}; }
  )cpp");

  // String literals
  EXPECT_UNAVAILABLE(R"cpp(
    auto ^X = "bar";
  )cpp");
  EXPECT_UNAVAILABLE(R"cpp(
    auto &^X = "bar";
  )cpp");

  // Inline
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    inline auto ^X = A{};
  )cpp");

  // Static inline data member
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    struct S { static inline auto ^X = A{}; };
  )cpp");

  // Constexpr (since C++26)
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    constexpr auto ^X = A{};
  )cpp");
  ExtraArgs = {"-std=c++26"};
  EXPECT_AVAILABLE(R"cpp(
    struct A { int a, b; };
    constexpr auto ^X = A{};
  )cpp");
  ExtraArgs = {"-std=c++17"};

  // Static (since C++20)
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    void foo() { static auto ^X = A{}; }
  )cpp");
  ExtraArgs = {"-std=c++20"};
  EXPECT_AVAILABLE(R"cpp(
    struct A { int a, b; };
    void foo() { static auto ^X = A{}; }
  )cpp");
  ExtraArgs = {"-std=c++17"};

  // Thread storage class specifier
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    thread_local auto ^X = A{};
  )cpp");
  ExtraArgs = {"-std=c++20"};
  EXPECT_AVAILABLE(R"cpp(
    struct A { int a, b; };
    thread_local auto ^X = A{};
  )cpp");
  ExtraArgs = {"-std=c++17"};

  // Init capture
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    auto L = [^X = A{}] { return 0; };
  )cpp");

  // Declaration is condition variable inside of if
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; operator bool() { return true; } };
    void foo() { if (auto ^X = A{}) {} }
  )cpp");
  EXPECT_AVAILABLE(R"cpp(
    struct A { int a, b; operator bool() { return true; } };
    void foo() { if (auto ^X = A{}; true) {} }
  )cpp");

  // Names from macros
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    #define DECLARE(s) auto s = A{}
    DECLARE(^X);
  )cpp");
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    #define NAME Y
    auto ^NAME = A{};
  )cpp");

  // Array of unknown bound
  EXPECT_UNAVAILABLE(R"cpp(
    extern int ext[];
    auto &^X = ext;
  )cpp");

  // Empty struct
  EXPECT_UNAVAILABLE(R"cpp(
    struct A {};
    auto ^X = A{};
  )cpp");

  // Struct with unnamed bitfield
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int : 8; };
    auto ^X = A{};
  )cpp");

  // Tests below require C++20
  ExtraArgs = {"-std=c++20"};

  // Concepts / constrained types
  EXPECT_UNAVAILABLE(R"cpp(
    template <class T>
    concept C = true;
    struct A {int a; };
    C auto ^X = A{};
  )cpp");

  // Constinit (since C++26)
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a, b; };
    constinit auto ^X = A{};
  )cpp");
  ExtraArgs = {"-std=c++26"};
  EXPECT_AVAILABLE(R"cpp(
    struct A { int a, b; };
    constinit auto ^X = A{};
  )cpp");
  ExtraArgs = {"-std=c++20"};
}

TEST_F(ExpandStructuredBindingTest, RejectIncompleteTupleTest) {
  Header = MiniStd;
  ExtraArgs = {"-std=c++17"};

  // tuple_size does not provide static constexpr value
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a; };
    template<> struct std::tuple_size<A>{ int value = 1; };
    auto ^X = A{};
  )cpp");

  // Invalid value for tuple_size
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a; };
    template<> struct std::tuple_size<A>{ static constexpr int value = -1; };
    auto ^X = A{};
  )cpp");

  // tuple_size obtains value from custom base class
  // FIXME: This gives a valid tuple, but we cannot retrieve value from the AST.
  // Thus, the tweak is rejected.
  EXPECT_UNAVAILABLE(R"cpp(
    struct A { int a; };
    template<int v> struct custom_constant {
      static constexpr int value = v;
    };
    template<> struct std::tuple_size<A> : custom_constant<1> {};
    auto ^X = A{};
  )cpp");
}

TEST_F(ExpandStructuredBindingTest, PositionTest) {
  Header = MiniStd;
  ExtraArgs = {"-std=c++20"};

  // Init statement in for loop
  EXPECT_AVAILABLE(R"cpp(
    struct A { int a, b; };
    void foo() {
      std::map<int, float> M;
      for (auto ^Y = A{}; auto X : M) {}
    }
)cpp");
}

TEST_F(ExpandStructuredBindingTest, ArrayLikeTest) {
  Header = MiniStd;
  ExtraArgs = {"-std=c++17"};

  // Binding by copying an array
  EXPECT_EQ(apply(R"cpp(
    int arr[] = {1, 2, 3};
    auto ^X = arr;
)cpp"),
            R"cpp(
    int arr[] = {1, 2, 3};
    auto [param_0, param_1, param_2] = arr;
)cpp");

  // Binding to reference to array
  EXPECT_EQ(apply(R"cpp(
    int arr[] = {1, 2, 3};
    auto &^X = arr;
)cpp"),
            R"cpp(
    int arr[] = {1, 2, 3};
    auto &[param_0, param_1, param_2] = arr;
)cpp");

  // Binding for multi-dimensional arrays
  EXPECT_EQ(apply(R"cpp(
    int arr[][2] = {{1,1}, {2,2}, {3,3}};
    auto ^X = arr;
)cpp"),
            R"cpp(
    int arr[][2] = {{1,1}, {2,2}, {3,3}};
    auto [param_0, param_1, param_2] = arr;
)cpp");
}

TEST_F(ExpandStructuredBindingTest, StructLikeTest) {
  ExtraArgs = {"-std=c++17"};
  // Direct members in class
  EXPECT_EQ(apply(R"cpp(
    struct A {int a, b; };
    auto ^X = A{};
)cpp"),
            R"cpp(
    struct A {int a, b; };
    auto [a, b] = A{};
)cpp");

  // Direct members in base class
  EXPECT_EQ(apply(R"cpp(
    struct A {int a, b; };
    struct B {};
    struct C : A, B {};
    auto ^X = C{};
)cpp"),
            R"cpp(
    struct A {int a, b; };
    struct B {};
    struct C : A, B {};
    auto [a, b] = C{};
)cpp");

  // Binding from const reference
  EXPECT_EQ(apply(R"cpp(
    struct A {int a, b; };
    const auto &^X = A{};
)cpp"),
            R"cpp(
    struct A {int a, b; };
    const auto &[a, b] = A{};
)cpp");

  // Binding from rvalue reference
  EXPECT_EQ(apply(R"cpp(
    struct A {int a, b; };
    auto &&^X = A{};
)cpp"),
            R"cpp(
    struct A {int a, b; };
    auto &&[a, b] = A{};
)cpp");

  // Binding of fields with underscore
  EXPECT_EQ(apply(R"cpp(
    struct A {int _a, _b; };
    auto ^X = A{};
)cpp"),
            R"cpp(
    struct A {int _a, _b; };
    auto [_a, _b] = A{};
)cpp");

  // Struct with unnamed bitfields
  EXPECT_EQ(apply(R"cpp(
    struct A {int a : 4; int : 4; };
    auto ^X = A{};
)cpp"),
            R"cpp(
    struct A {int a : 4; int : 4; };
    auto [a] = A{};
)cpp");
}

TEST_F(ExpandStructuredBindingTest, TupleLikeTest) {
  Header = MiniStd;
  ExtraArgs = {"-std=c++17"};
  // Binding from custom tuple implementation
  EXPECT_EQ(apply(R"cpp(
    struct A { int a; float b; };
    template <> struct std::tuple_size<A> : std::integral_constant<std::size_t, 2> {};
    template <> struct std::tuple_element<0, A> { using type = int; };
    template <> struct std::tuple_element<1, A> { using type = float; };

    template <std::size_t I>
    constexpr typename std::tuple_element<I, A>::type& get(A& x) {
      if constexpr (I == 0) return x.a;
      else if constexpr (I == 1) return x.b;
    }

    A a;
    auto &^X = a;
)cpp"),
            R"cpp(
    struct A { int a; float b; };
    template <> struct std::tuple_size<A> : std::integral_constant<std::size_t, 2> {};
    template <> struct std::tuple_element<0, A> { using type = int; };
    template <> struct std::tuple_element<1, A> { using type = float; };

    template <std::size_t I>
    constexpr typename std::tuple_element<I, A>::type& get(A& x) {
      if constexpr (I == 0) return x.a;
      else if constexpr (I == 1) return x.b;
    }

    A a;
    auto &[param_0, param_1] = a;
)cpp");

  // Custom tuple implementation with get as a member function and tuple_size<B>
  // as const int.
  EXPECT_EQ(apply(R"cpp(
    struct B {
      int x;
      float y;
      template <std::size_t I>
      typename std::tuple_element<I, B>::type &get();
    };
    template <>
    struct std::tuple_size<B> { static const int value = 2; };
    template <>
    struct std::tuple_element<0, B> { using type = int; };
    template <>
    struct std::tuple_element<1, B> { using type = float; };
    B b;
    auto &^X = b;
)cpp"),
            R"cpp(
    struct B {
      int x;
      float y;
      template <std::size_t I>
      typename std::tuple_element<I, B>::type &get();
    };
    template <>
    struct std::tuple_size<B> { static const int value = 2; };
    template <>
    struct std::tuple_element<0, B> { using type = int; };
    template <>
    struct std::tuple_element<1, B> { using type = float; };
    B b;
    auto &[param_0, param_1] = b;
)cpp");

  // Incomplete custom tuple implementation (get missing)
  EXPECT_THAT(apply(R"cpp(
    struct A { int a; float b; };
    template <>
    struct std::tuple_size<A> : std::integral_constant<std::size_t, 2> {};
    template <> struct std::tuple_element<0, A> { using type = int; };
    template <> struct std::tuple_element<1, A> { using type = float; };
    A x;
    auto ^X = x;
)cpp"),
              testing::HasSubstr("'A' is tuple-like but provides no get"));

  // Incomplete custom tuple implementation (tuple_element missing)
  EXPECT_THAT(
      apply(R"cpp(
    struct A { int a; float b; };
    template <>
    struct std::tuple_size<A> : std::integral_constant<std::size_t, 2> {};
    template <std::size_t I> std::tuple_element<I, A>::type& get(A& x) {
      if constexpr (I == 0) return x.a;
      else return x.b;
    }
    A x;
    auto ^X = x;
)cpp"),
      testing::HasSubstr(
          "'A' is tuple-like but provides no tuple_element specialization"));

  // Incomplete custom tuple implementation (value missing)
  // In this case, A is not TupleLike but StructLike.
  EXPECT_EQ(apply(R"cpp(
    struct A { int a; };
    template <> struct std::tuple_size<A>;
    auto ^X = A{};
)cpp"),
            R"cpp(
    struct A { int a; };
    template <> struct std::tuple_size<A>;
    auto [a] = A{};
)cpp");

  // Partial specialization of tuple_size is only declared, not defined.
  // W<int> is not tuple-like, so its data members are used.
  EXPECT_EQ(apply(R"cpp(
    template <class T> struct W { int a; };
    template <class T> struct std::tuple_size<W<T>>;
    auto ^X = W<int>{};
)cpp"),
            R"cpp(
    template <class T> struct W { int a; };
    template <class T> struct std::tuple_size<W<T>>;
    auto [a] = W<int>{};
)cpp");
}

TEST_F(ExpandStructuredBindingTest, SpecialNamesTest) {
  Header = MiniStd;
  ExtraArgs = {"-std=c++17"};
  // Generic pair
  EXPECT_EQ(apply(R"cpp(
      auto ^X = std::make_pair(1, 2.);
)cpp"),
            R"cpp(
      auto [first, second] = std::make_pair(1, 2.);
)cpp");

  // Pair from map iteration
  EXPECT_EQ(apply(R"cpp(
    void foo() {
      std::map<int, float> M;
      for(auto ^X : M) {}
    }
)cpp"),
            R"cpp(
    void foo() {
      std::map<int, float> M;
      for(auto [key, value] : M) {}
    }
)cpp");

  // Pair from map insertion
  EXPECT_EQ(apply(R"cpp(
    std::map<int, float> M;
    auto ^X = M.insert({1, 2.});
)cpp"),
            R"cpp(
    std::map<int, float> M;
    auto [it, inserted] = M.insert({1, 2.});
)cpp");

  // Ranges subrange
  EXPECT_EQ(apply(R"cpp(
    std::ranges::subrange<int *> f();
    auto ^X = f();
)cpp"),
            R"cpp(
    std::ranges::subrange<int *> f();
    auto [begin, end] = f();
)cpp");

  // complex number
  EXPECT_EQ(apply(R"cpp(
    auto ^X = std::complex<float>{};
)cpp"),
            R"cpp(
    auto [real, imag] = std::complex<float>{};
)cpp");
}

TEST_F(ExpandStructuredBindingTest, ApplyErrorTest) {
  ExtraArgs = {"-std=c++17"};
  // Variable to be replaced is referenced
  EXPECT_THAT(apply(R"cpp(
    struct A { int a, b; };
    A foo() {
      auto ^X = A{};
      return X;
    }
)cpp"),
              testing::HasSubstr("'X' still used within this scope"));
  EXPECT_THAT(apply(R"cpp(
    struct A { int a, b; };
    void foo() {
      auto ^X = A{};
      int x = X.a + X.b;
    }
)cpp"),
              testing::HasSubstr("'X' still used within this scope"));
}

} // namespace
} // namespace clangd
} // namespace clang
