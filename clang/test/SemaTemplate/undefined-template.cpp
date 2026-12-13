// RUN: %clang_cc1 -fsyntax-only -verify -std=c++14 -Wundefined-func-template %s

#if !defined(INCLUDE)
template <class T> struct C1 {
  static char s_var_1;       // expected-note{{forward declaration of template entity is here}}
  static char s_var_2;       // expected-note{{forward declaration of template entity is here}}
  static void s_func_1();    // expected-note{{forward declaration of template entity is here}}
  static void s_func_2();    // expected-note{{forward declaration of template entity is here}}
  void meth_1();             // expected-note2{{forward declaration of template entity is here}}
  void meth_2();
  template <class T1> static char s_tvar_2;      // expected-note{{forward declaration of template entity is here}}
  template <class T1> static void s_tfunc_2();   // expected-note{{forward declaration of template entity is here}}
  template<typename T1> struct C2 {
    static char s_var_2;     // expected-note{{forward declaration of template entity is here}}
    static void s_func_2();  // expected-note{{forward declaration of template entity is here}}
    void meth_2();           // expected-note{{forward declaration of template entity is here}}
    template <class T2> static char s_tvar_2;    // expected-note{{forward declaration of template entity is here}}
    template <class T2> void tmeth_2();          // expected-note{{forward declaration of template entity is here}}
  };
};

extern template char C1<int>::s_var_2;
extern template void C1<int>::s_func_2();
extern template void C1<int>::meth_2();
extern template char C1<int>::s_tvar_2<char>;
extern template void C1<int>::s_tfunc_2<char>();
extern template void C1<int>::C2<long>::s_var_2;
extern template void C1<int>::C2<long>::s_func_2();
extern template void C1<int>::C2<long>::meth_2();
extern template char C1<int>::C2<long>::s_tvar_2<char>;
extern template void C1<int>::C2<long>::tmeth_2<char>();

char func_01() {
  return C1<int>::s_var_2;
}

char func_02() {
  return C1<int>::s_var_1; // expected-warning{{instantiation of variable 'C1<int>::s_var_1' required here, but no definition is available}}
                           // expected-note@-1{{add an explicit instantiation declaration ('extern template char C1<int>::s_var_1;') to suppress this warning if 'C1<int>::s_var_1' is explicitly instantiated in another translation unit}}
}

char func_03() {
  return C1<char>::s_var_2; // expected-warning{{instantiation of variable 'C1<char>::s_var_2' required here, but no definition is available}}
                            // expected-note@-1{{add an explicit instantiation declaration ('extern template char C1<char>::s_var_2;') to suppress this warning if 'C1<char>::s_var_2' is explicitly instantiated in another translation unit}}
}

void func_04() {
  C1<int>::s_func_1(); // expected-warning{{instantiation of function 'C1<int>::s_func_1' required here, but no definition is available}}
                       // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<int>::s_func_1' is explicitly instantiated in another translation unit}}
}

void func_05() {
  C1<int>::s_func_2();
}

void func_06() {
  C1<char>::s_func_2(); // expected-warning{{instantiation of function 'C1<char>::s_func_2' required here, but no definition is available}}
                        // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<char>::s_func_2' is explicitly instantiated in another translation unit}}
}

void func_07(C1<int> *x) {
  x->meth_1();  // expected-warning{{instantiation of function 'C1<int>::meth_1' required here, but no definition is available}}
                // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<int>::meth_1' is explicitly instantiated in another translation unit}}
}

void func_08(C1<int> *x) {
  x->meth_2();
}

void func_09(C1<char> *x) {
  x->meth_1();  // expected-warning{{instantiation of function 'C1<char>::meth_1' required here, but no definition is available}}
                // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<char>::meth_1' is explicitly instantiated in another translation unit}}
}

char func_10() {
  return C1<int>::s_tvar_2<char>;
}

char func_11() {
  return C1<int>::s_tvar_2<long>; // expected-warning{{instantiation of variable 'C1<int>::s_tvar_2<long>' required here, but no definition is available}}
                                  // expected-note@-1{{add an explicit instantiation declaration ('extern template char C1<int>::s_tvar_2<long>;') to suppress this warning if 'C1<int>::s_tvar_2<long>' is explicitly instantiated in another translation unit}}
}

void func_12() {
  C1<int>::s_tfunc_2<char>();
}

void func_13() {
  C1<int>::s_tfunc_2<long>(); // expected-warning{{instantiation of function 'C1<int>::s_tfunc_2<long>' required here, but no definition is available}}
                              // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<int>::s_tfunc_2<long>' is explicitly instantiated in another translation unit}}
}

char func_14() {
  return C1<int>::C2<long>::s_var_2;
}

char func_15() {
  return C1<int>::C2<char>::s_var_2;  //expected-warning {{instantiation of variable 'C1<int>::C2<char>::s_var_2' required here, but no definition is available}}
                                      // expected-note@-1{{add an explicit instantiation declaration ('extern template char C1<int>::C2<char>::s_var_2;') to suppress this warning if 'C1<int>::C2<char>::s_var_2' is explicitly instantiated in another translation unit}}
}

void func_16() {
  C1<int>::C2<long>::s_func_2();
}

void func_17() {
  C1<int>::C2<char>::s_func_2(); // expected-warning{{instantiation of function 'C1<int>::C2<char>::s_func_2' required here, but no definition is available}}
                        // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<int>::C2<char>::s_func_2' is explicitly instantiated in another translation unit}}
}

void func_18(C1<int>::C2<long> *x) {
  x->meth_2();
}

void func_19(C1<int>::C2<char> *x) {
  x->meth_2();   // expected-warning{{instantiation of function 'C1<int>::C2<char>::meth_2' required here, but no definition is available}}
                        // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<int>::C2<char>::meth_2' is explicitly instantiated in another translation unit}}
}

char func_20() {
  return C1<int>::C2<long>::s_tvar_2<char>;
}

char func_21() {
  return C1<int>::C2<long>::s_tvar_2<long>; // expected-warning{{instantiation of variable 'C1<int>::C2<long>::s_tvar_2<long>' required here, but no definition is available}}
                                  // expected-note@-1{{add an explicit instantiation declaration ('extern template char C1<int>::C2<long>::s_tvar_2<long>;') to suppress this warning if 'C1<int>::C2<long>::s_tvar_2<long>' is explicitly instantiated in another translation unit}}
}

void func_22(C1<int>::C2<long> *x) {
  x->tmeth_2<char>();
}

void func_23(C1<int>::C2<long> *x) {
  x->tmeth_2<int>();    // expected-warning{{instantiation of function 'C1<int>::C2<long>::tmeth_2<int>' required here, but no definition is available}}
                        // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'C1<int>::C2<long>::tmeth_2<int>' is explicitly instantiated in another translation unit}}
}

namespace test_24 {
  template <typename T> struct X {
    friend void g(int);
    operator int() { return 0; }
  };
  void h(X<int> x) { g(x); } // no warning for use of 'g' despite the declaration having been instantiated from a template
}

namespace test_25 {
  // No syntax is suggested when no other translation unit can name the
  // specialization.
  namespace { struct Internal {}; }
  template <typename T> struct X {
    static int value; // expected-note{{forward declaration of template entity is here}}
                      // expected-warning@-1{{variable 'test_25::X<test_25::(anonymous namespace)::Internal>::value' has internal linkage but is not defined}}
  };
  int f() {
    return X<Internal>::value; // expected-warning{{instantiation of variable 'test_25::X<test_25::(anonymous namespace)::Internal>::value' required here, but no definition is available}}
                               // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_25::X<test_25::(anonymous namespace)::Internal>::value' is explicitly instantiated in another translation unit}}
                               // expected-note@-2{{used here}}
  }
}

namespace test_26 {
  // The same applies when a template argument is a local type.
  template <typename T> struct X {
    static int value; // expected-note{{forward declaration of template entity is here}}
                      // expected-warning@-1{{variable 'test_26::X<Local>::value' has internal linkage but is not defined}}
  };
  int f() {
    struct Local {};
    return X<Local>::value; // expected-warning{{instantiation of variable 'test_26::X<Local>::value' required here, but no definition is available}}
                            // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_26::X<Local>::value' is explicitly instantiated in another translation unit}}
                            // expected-note@-2{{used here}}
  }
}

namespace test_27 {
  // The suggested declaration qualifies the type as well as the name.
  struct S { int a; };
  template <typename T> struct X {
    static S value;        // expected-note{{forward declaration of template entity is here}}
    static int (*fp)(S);   // expected-note{{forward declaration of template entity is here}}
  };
  template <typename T> extern S var; // expected-note{{forward declaration of template entity is here}}
  int f() {
    return X<int>::value.a; // expected-warning{{instantiation of variable 'test_27::X<int>::value' required here, but no definition is available}}
                            // expected-note@-1{{add an explicit instantiation declaration ('extern template test_27::S test_27::X<int>::value;') to suppress this warning if 'test_27::X<int>::value' is explicitly instantiated in another translation unit}}
  }
  bool g() {
    return X<int>::fp; // expected-warning{{instantiation of variable 'test_27::X<int>::fp' required here, but no definition is available}}
                       // expected-note@-1{{add an explicit instantiation declaration ('extern template int (*test_27::X<int>::fp)(test_27::S);') to suppress this warning if 'test_27::X<int>::fp' is explicitly instantiated in another translation unit}}
  }
  int h() {
    return var<long>.a; // expected-warning{{instantiation of variable 'test_27::var<long>' required here, but no definition is available}}
                        // expected-note@-1{{add an explicit instantiation declaration ('extern template test_27::S test_27::var<long>;') to suppress this warning if 'test_27::var<long>' is explicitly instantiated in another translation unit}}
  }
}

namespace test_28 {
  // No syntax is suggested when the declaration would have to name a type
  // that cannot be written at namespace scope.
  template <typename T> struct X {
    static struct { int a; } unnamed; // expected-note{{forward declaration of template entity is here}}
    static int value;                 // expected-note 4{{forward declaration of template entity is here}}
  };
  template <typename T> struct Wrap {};
  int unnamed_type() {
    return X<int>::unnamed.a; // expected-warning{{instantiation of variable 'test_28::X<int>::unnamed' required here, but no definition is available}}
                              // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_28::X<int>::unnamed' is explicitly instantiated in another translation unit}}
  }
  inline int local_type() {
    struct Local {};
    return X<Local>::value; // expected-warning{{instantiation of variable 'test_28::X<Local>::value' required here, but no definition is available}}
                            // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_28::X<Local>::value' is explicitly instantiated in another translation unit}}
  }
  inline int nested_local_type() {
    struct Local {};
    return X<Wrap<Local>>::value; // expected-warning{{instantiation of variable 'test_28::X<test_28::Wrap<Local>>::value' required here, but no definition is available}}
                                  // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_28::X<test_28::Wrap<Local>>::value' is explicitly instantiated in another translation unit}}
  }
  inline int local_type_after_named_type() {
    struct Local {};
    return X<void (*)(Wrap<int>, Local)>::value; // expected-warning{{instantiation of variable}}
                                                 // expected-note@-1{{add an explicit instantiation declaration to suppress this warning}}
  }
  int nested_named_type() {
    return X<Wrap<int>>::value; // expected-warning{{instantiation of variable 'test_28::X<test_28::Wrap<int>>::value' required here, but no definition is available}}
                                // expected-note@-1{{add an explicit instantiation declaration ('extern template int test_28::X<test_28::Wrap<int>>::value;') to suppress this warning if 'test_28::X<test_28::Wrap<int>>::value' is explicitly instantiated in another translation unit}}
  }
}

#define INCLUDE
#include "undefined-template.cpp"
void func_25(SystemHeader<char> *x) {
  x->meth();
}

int main() {
  return 0;
}
#else
#pragma clang system_header
template <typename T> struct SystemHeader { T meth(); };
#endif
