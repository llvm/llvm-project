// RUN: %clang_cc1 %s -std=c++26 -freflection -fsyntax-only
// RUN: %clang_cc1 %s -std=c++26 -freflection -fexperimental-new-constant-interpreter -fsyntax-only

using info = decltype(^^int);

template <class T> struct S {};
template <info R> using X = S<typename [:R:]>;
template <class T = [:^^int:]> struct D { T v; };

struct A {
  int v = 0;
  A([:^^int:]);
};
A::A([:^^int:] x) : v(x) {}

template <info R> struct B {
  [:R:] member;
  using type = typename [:R:];
};
static_assert(__is_same(decltype(B<^^long>::member), long));
static_assert(__is_same(B<^^float>::type, float));

template <class T> struct C {
  C(T);
};
C(typename [:^^int:]) -> C<int>;
static_assert(__is_same(decltype(C(1)), C<int>));

consteval void splice_primitive_types()
{
  static_assert(__is_same([:^^int:], int));
  static_assert(__is_same([:^^void:], void));
  static_assert(__is_same([:^^bool:], bool));
  static_assert(__is_same([:^^char:], char));
  static_assert(__is_same([:^^signed char:], signed char));
  static_assert(__is_same([:^^unsigned char:], unsigned char));
  static_assert(__is_same([:^^short:], short));
  static_assert(__is_same([:^^unsigned short:], unsigned short));
  static_assert(__is_same([:^^unsigned int:], unsigned int));
  static_assert(__is_same([:^^long:], long));
  static_assert(__is_same([:^^unsigned long:], unsigned long));
  static_assert(__is_same([:^^long long:], long long));
  static_assert(__is_same([:^^unsigned long long:], unsigned long long));
  static_assert(__is_same([:^^float:], float));
  static_assert(__is_same([:^^double:], double));
  static_assert(__is_same([:^^decltype(nullptr):], decltype(nullptr)));

  static_assert(__is_same(typename [:^^int:], int));
  static_assert(__is_same(typename [:^^float:], float));

  static_assert(__is_same([:^^const int:], const int));
  static_assert(__is_same([:^^volatile int:], volatile int));
  static_assert(__is_same([:^^const volatile int:], const volatile int));

  static_assert(sizeof(typename [:^^int:]) == sizeof(int));
  static_assert(sizeof(typename [:^^double:]) == sizeof(double));
  static_assert(alignof(typename [:^^double:]) == alignof(double));

  constexpr auto x = ^^int;
  static_assert(__is_same([:x:], int));
  constexpr info y = ^^float;
  static_assert(__is_same([:y:], float));

  int i;
  typename [:^^int:] *ptr = &i;
  typename [:^^int:] &ref = i;
  typename [:^^int:] arr[3];
  typename [:^^int:] (*fptr)(typename [:^^int:]);
  static_assert(__is_same(decltype(ptr), int*));
  static_assert(__is_same(decltype(ref), int&));
  static_assert(__is_same(decltype(arr), int[3]));
  static_assert(__is_same(decltype(fptr), int (*)(int)));

  static_assert(__is_same(S<typename [:^^int:]>, S<int>));
  static_assert(__is_same(X<^^int>, S<int>));
  static_assert(__is_same(decltype(D<>{}.v), int));

  static_assert(static_cast<[:^^int:]>(1.5) == 1);
  static_assert(__is_same(decltype(typename [:^^int:](1.5)), int));
  static_assert(__is_same(decltype(typename [:^^int:]{1}), int));
  static_assert(__is_same(decltype(typename [:^^int:](1)), int));
  static_assert(__is_same(decltype(typename [:^^int:]{}), int));

  auto f = []() -> [:^^int:] { return 0; };
  static_assert(__is_same(decltype(f()), int));

  auto g = []() { return ^^int; };
  static_assert(__is_same([:g():], int));

  constexpr auto r = ^^typename [:^^int:];
  static_assert(__is_same([:r:], int));
}

template <info R>
concept Addable = requires([:R:] x) { x + 1; };
static_assert(Addable<^^int>);

template <info... Rs> constexpr int count(typename [:Rs:]...) { return sizeof...(Rs); }
static_assert(count<^^int, ^^long>(1, 2L) == 2);

template <class T> using FromMember = [:T::r:];
struct HasInt { static constexpr info r = ^^int; };
struct HasDouble { static constexpr info r = ^^double; };
static_assert(__is_same(FromMember<HasInt>, int));
static_assert(__is_same(FromMember<HasDouble>, double));

template <class... Ts> struct List {};
template <info... Rs> using SpliceList = List<typename [:Rs:]...>;
static_assert(__is_same(SpliceList<^^int, ^^char>, List<int, char>));
static_assert(__is_same(SpliceList<>, List<>));
