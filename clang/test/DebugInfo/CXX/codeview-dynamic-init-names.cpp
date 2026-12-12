// RUN: %clang_cc1 %s -std=c++17 -gcodeview -debug-info-kind=limited \
// RUN:     -triple x86_64-windows-msvc -fno-use-cxa-atexit -disable-O0-optnone \
// RUN:     -emit-llvm -o - | FileCheck %s

// The names of CodeView dynamic initializers and atexit destructors should
// match the ones MSVC emits: namespace-scope variables get their namespace in
// front, static data members are fully qualified inside the quotes.

struct A {
  A(int);
  ~A();
};

A glob(1);
// CHECK-DAG: name: "`dynamic initializer for 'glob'"
// CHECK-DAG: name: "`dynamic atexit destructor for 'glob'"

namespace ns {
A nsglob(2);
// CHECK-DAG: name: "ns::`dynamic initializer for 'nsglob'"
// CHECK-DAG: name: "ns::`dynamic atexit destructor for 'nsglob'"
namespace inner {
A deep(3);
// CHECK-DAG: name: "ns::inner::`dynamic initializer for 'deep'"
} // namespace inner
} // namespace ns

struct Plain {
  static A sdm;
  struct Nested {
    static A sdm2;
  };
};
A Plain::sdm(4);
A Plain::Nested::sdm2(5);
// CHECK-DAG: name: "`dynamic initializer for 'Plain::sdm'"
// CHECK-DAG: name: "`dynamic atexit destructor for 'Plain::sdm'"
// CHECK-DAG: name: "`dynamic initializer for 'Plain::Nested::sdm2'"

namespace ns {
struct InNs {
  static A sdm;
};
A InNs::sdm(6);
// CHECK-DAG: name: "`dynamic initializer for 'ns::InNs::sdm'"

template <typename T> struct TplInNs {
  static A sdm;
};
template <typename T> A TplInNs<T>::sdm(7);
template struct TplInNs<int>;
// CHECK-DAG: name: "`dynamic initializer for 'ns::TplInNs<int>::sdm'"
} // namespace ns

template <typename T> struct Outer {
  template <typename U> struct In {
    static A sdm;
  };
};
template <typename T> template <typename U> A Outer<T>::In<U>::sdm(8);
template struct Outer<int>::In<char>;
// CHECK-DAG: name: "`dynamic initializer for 'Outer<int>::In<char>::sdm'"

template <typename T> struct FooTpl {
  template <typename U> static A sdm_tpl;
};
template <typename T> template <typename U> A FooTpl<T>::sdm_tpl(9);
template A FooTpl<int>::sdm_tpl<int>;
// CHECK-DAG: name: "FooTpl<int>::`dynamic initializer for 'FooTpl<int>::sdm_tpl<int>'"

// Template arguments print the way CodeView type names do: canonical, with
// default arguments, typedefs looked through, packs flattened, and split
// closing angle brackets.
template <typename T> struct Alloc {};
template <typename T, typename Al = Alloc<T>> struct Vec {};
template <typename T> struct X {};
typedef int MyInt;
template struct X<MyInt>;

template <typename T> struct H {
  static A sdm;
};
template <typename T> A H<T>::sdm(10);
template struct H<Vec<int>>;
template struct H<X<int>>;
// CHECK-DAG: name: "`dynamic initializer for 'H<Vec<int,Alloc<int> > >::sdm'"
// CHECK-DAG: name: "`dynamic initializer for 'H<X<int> >::sdm'"

template <typename T, typename U = int> struct D {
  static A sdm;
  struct In {
    static A sdm2;
  };
};
template <typename T, typename U> A D<T, U>::sdm(11);
template <typename T, typename U> A D<T, U>::In::sdm2(12);
template struct D<char>;
// CHECK-DAG: name: "`dynamic initializer for 'D<char,int>::sdm'"
// CHECK-DAG: name: "`dynamic initializer for 'D<char,int>::In::sdm2'"

template <typename T> A vt(13);
template A vt<Vec<int>>;
template A vt<X<int>>;
// CHECK-DAG: name: "`dynamic initializer for 'vt<Vec<int,Alloc<int> > >'"
// CHECK-DAG: name: "`dynamic initializer for 'vt<X<int> >'"

template <typename... Ts> struct V {
  static A sdm;
};
template <typename... Ts> A V<Ts...>::sdm(14);
template struct V<int, float>;
template struct V<>;
template <typename T, typename... Ts> struct V2 {
  static A sdm;
};
template <typename T, typename... Ts> A V2<T, Ts...>::sdm(15);
template struct V2<int>;
// CHECK-DAG: name: "`dynamic initializer for 'V<int,float>::sdm'"
// CHECK-DAG: name: "`dynamic initializer for 'V<>::sdm'"
// CHECK-DAG: name: "`dynamic initializer for 'V2<int>::sdm'"

// A function-local type is qualified with its enclosing function and the
// local scope number from its mangled name, wherever it appears in the name.
// MSVC spells the first one as
// `dynamic initializer for 'N::Reg<N::T0 const ,`N::Foo::bar'::`2'::L,3>::Id',
// but prints cv-qualifiers differently.
namespace N {
volatile unsigned g_mixer = 1;
template <typename T, typename Tag, unsigned Salt> struct Reg {
  static const unsigned short Id;
};
template <typename T, typename Tag, unsigned Salt>
const unsigned short Reg<T, Tag, Salt>::Id =
    static_cast<unsigned short>((g_mixer ^ (Salt * 17u)) & 0xffffu);
struct T0 {};
struct Foo {
  void bar(float) {
    struct L {};
    volatile unsigned short x = Reg<T0 const, L, 3u>::Id;
    (void)x;
  }
};
void useit() {
  Foo f;
  f.bar(0.f);
}
} // namespace N
// CHECK-DAG: name: "`dynamic initializer for 'N::Reg<const N::T0,`N::Foo::bar'::`2'::L,3>::Id'"

namespace loc {
template <typename T> struct Reg {
  static const unsigned short Id;
};
template <typename T>
const unsigned short Reg<T>::Id = static_cast<unsigned short>(N::g_mixer);
template <typename T> struct W {};
template <typename T> struct Outer {
  struct In {
    static A sdm;
  };
};
template <typename T> A Outer<T>::In::sdm(16);
template <typename T> A lvt(17);
template <typename T> struct Tpl {
  template <typename U> static A sdm_tpl;
};
template <typename T> template <typename U> A Tpl<T>::sdm_tpl(18);

struct Foo {
  void m() {
    struct L {
      struct M {};
      void f() {
        struct LL {};
        (void)Reg<LL>::Id;
      }
    };
    enum LE { E0 };
    (void)Reg<L>::Id;
    (void)Reg<const L>::Id;
    (void)Reg<volatile L>::Id;
    (void)Reg<L *>::Id;
    (void)Reg<W<L>>::Id;
    (void)Reg<L::M>::Id;
    (void)Reg<LE>::Id;
    (void)&Outer<L>::In::sdm;
    (void)&lvt<L>;
    (void)&Tpl<int>::sdm_tpl<L>;
    L().f();
  }
  template <typename T> void tm() {
    struct LT {};
    (void)Reg<LT>::Id;
  }
  void lm() {
    auto Lambda = [] {
      struct LL {};
      (void)Reg<LL>::Id;
    };
    Lambda();
  }
};
template <typename T> struct TFoo {
  void m() {
    struct LT {};
    (void)Reg<LT>::Id;
  }
};
void freefn() {
  struct LF {};
  (void)Reg<LF>::Id;
}
void siblings() {
  {
    struct S {};
    (void)Reg<S>::Id;
  }
  {
    struct S {};
    (void)Reg<S>::Id;
  }
}
void useit() {
  Foo f;
  f.m();
  f.tm<int>();
  f.tm<float>();
  f.lm();
  TFoo<int>().m();
  freefn();
  siblings();
}
} // namespace loc
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::Foo::m'::`2'::L>::Id'", linkageName: "??__E?Id@?$Reg@UL@?1??m@Foo@loc@@QEAAXXZ@@loc@@2GB@@YAXXZ"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<const `loc::Foo::m'::`2'::L>::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<volatile `loc::Foo::m'::`2'::L>::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::Foo::m'::`2'::L *>::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<loc::W<`loc::Foo::m'::`2'::L> >::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::Foo::m'::`2'::L::M>::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::Foo::m'::`2'::LE>::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Outer<`loc::Foo::m'::`2'::L>::In::sdm'"
// CHECK-DAG: name: "loc::`dynamic initializer for 'lvt<`loc::Foo::m'::`2'::L>'"
// CHECK-DAG: name: "loc::Tpl<int>::`dynamic initializer for 'loc::Tpl<int>::sdm_tpl<`loc::Foo::m'::`2'::L>'"
// CHECK-DAG: name: "`dynamic atexit destructor for 'loc::Outer<`loc::Foo::m'::`2'::L>::In::sdm'"

// A method of a local class is itself a local scope. The numbers are the ones
// in the mangled name.
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<``loc::Foo::m'::`1'::L::f'::`4'::LL>::Id'", linkageName: "??__E?Id@?$Reg@ULL@?3??f@L@?0??m@Foo@loc@@QEAAXXZ@QEAAXXZ@@loc@@2GB@@YAXXZ"

// The enclosing function keeps its template arguments and those of its class.
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::Foo::tm<int>'::`2'::LT>::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::Foo::tm<float>'::`2'::LT>::Id'"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::TFoo<int>::m'::`3'::LT>::Id'", linkageName: "??__E?Id@?$Reg@ULT@?2??m@?$TFoo@H@loc@@QEAAXXZ@@loc@@2GB@@YAXXZ"

// Lambdas are named like their CodeView types, not by source location.
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<``loc::Foo::lm'::`1'::<lambda_1>::operator()'::`3'::LL>::Id'", linkageName: "??__E?Id@?$Reg@ULL@?2???R<lambda_1>@?0??lm@Foo@loc@@QEAAXXZ@QEBA?A?<auto>@@XZ@@loc@@2GB@@YAXXZ"

// Local types of non-inline functions get the same numbers as in their mangled
// names, which keeps same-named types in sibling scopes apart.
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::freefn'::`2'::LF>::Id'", linkageName: "??__E?Id@?$Reg@ULF@?1??freefn@loc@@YAXXZ@@loc@@2GB@@YAXXZ"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::siblings'::`2'::S>::Id'", linkageName: "??__E?Id@?$Reg@US@?1??siblings@loc@@YAXXZ@@loc@@2GB@@YAXXZ"
// CHECK-DAG: name: "`dynamic initializer for 'loc::Reg<`loc::siblings'::`3'::S>::Id'", linkageName: "??__E?Id@?$Reg@US@?2??siblings@loc@@YAXXZ@@loc@@2GB@@YAXXZ"
