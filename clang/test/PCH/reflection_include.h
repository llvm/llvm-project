using info = decltype(^^int);
using AliasInt = [:^^int:];
using AliasDouble = typename [:^^double:];
template <info R> using Alias = [:R:];

template <info R> struct A {
  static constexpr info value = R;
  using type = typename [:R:];
};
constexpr info x = A<^^int>::value;
A<^^unsigned int>::type y = 0;

struct B {
  B([:^^int:] x) : v(x) {}
  int v;
};

template <info R> struct S { [:R:] m; };
