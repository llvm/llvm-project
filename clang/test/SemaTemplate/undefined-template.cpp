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
  // No declaration is suggested when no other translation unit can name the
  // specialization.
  namespace { struct Internal {}; }
  template <typename T> struct X {
    static int value; // expected-note{{forward declaration of template entity is here}}
                      // expected-warning@-1{{variable 'test_25::X<test_25::(anonymous namespace)::Internal>::value' has internal linkage but is not defined}}
  };
  int internal_linkage() {
    return X<Internal>::value; // expected-warning{{instantiation of variable 'test_25::X<test_25::(anonymous namespace)::Internal>::value' required here, but no definition is available}}
                               // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_25::X<test_25::(anonymous namespace)::Internal>::value' is explicitly instantiated in another translation unit}}
                               // expected-note@-2{{used here}}
  }
}

namespace test_26 {
  // The suggested declaration qualifies the type as well as the name, and
  // does not depend on how the type was written.
  struct S { int a; };
  template <int N> struct Identity { typedef S type; };
  template <typename T> struct X {
    static int (*fp)(S);                       // expected-note{{forward declaration of template entity is here}}
    static typename Identity<0>::type sugared; // expected-note{{forward declaration of template entity is here}}
  };
  int function_pointer_type() {
    return X<int>::fp != nullptr; // expected-warning{{instantiation of variable 'test_26::X<int>::fp' required here, but no definition is available}}
                                  // expected-note@-1{{add an explicit instantiation declaration ('extern template int (*test_26::X<int>::fp)(test_26::S);') to suppress this warning if 'test_26::X<int>::fp' is explicitly instantiated in another translation unit}}
  }
  int sugared_type() {
    return X<int>::sugared.a; // expected-warning{{instantiation of variable 'test_26::X<int>::sugared' required here, but no definition is available}}
                              // expected-note@-1{{add an explicit instantiation declaration ('extern template test_26::S test_26::X<int>::sugared;') to suppress this warning if 'test_26::X<int>::sugared' is explicitly instantiated in another translation unit}}
  }
}

namespace test_27 {
  // No declaration is suggested when the declaration cannot be written at
  // namespace scope, or when the printed name may denote another
  // specialization. The functions are inline so that the local types do not
  // give the variables internal linkage, which is what test_25 checks.
  template <typename T> struct X {
    static struct { int a; } unnamed;
    static decltype(unnamed) sugared; // expected-note{{forward declaration of template entity is here}}
    static int value;                 // expected-note 13{{forward declaration of template entity is here}}
  };
  template <typename T> struct Wrap {
    struct Inner {};
    template <typename U> struct Tmpl {};
  };
  struct Named { struct { struct Inner {} b; } a; };
  template <typename T> extern int var;                  // expected-note{{forward declaration of template entity is here}}
  template <int N> struct Num { static int value; };     // expected-note{{forward declaration of template entity is here}}
  template <template <typename> class TT> struct Tmpl {
    static int value; // expected-note{{forward declaration of template entity is here}}
  };
  int unnamed_type() {
    return X<int>::sugared.a; // expected-warning{{instantiation of variable 'test_27::X<int>::sugared' required here, but no definition is available}}
                              // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<int>::sugared' is explicitly instantiated in another translation unit}}
  }
  inline int class_in_local_type() {
    struct Local { struct Nested {}; };
    return X<Local::Nested>::value; // expected-warning{{instantiation of variable 'test_27::X<test_27::class_in_local_type()::Local::Nested>::value' required here, but no definition is available}}
                                    // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<test_27::class_in_local_type()::Local::Nested>::value' is explicitly instantiated in another translation unit}}
  }
  int class_in_unnamed_type() {
    return X<decltype(Named::a.b)>::value; // expected-warning{{instantiation of variable 'test_27::X<test_27::Named::(unnamed struct)::Inner>::value' required here, but no definition is available}}
                                           // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<test_27::Named::(unnamed struct)::Inner>::value' is explicitly instantiated in another translation unit}}
  }
  inline int member_of_argument() {
    struct Local {};
    return X<Wrap<Local>::Inner>::value; // expected-warning{{instantiation of variable 'test_27::X<test_27::Wrap<Local>::Inner>::value' required here, but no definition is available}}
                                         // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<test_27::Wrap<Local>::Inner>::value' is explicitly instantiated in another translation unit}}
  }
  inline int local_type_after_named_type() {
    struct Local {};
    return X<void (*)(Named, Local)>::value; // expected-warning{{instantiation of variable 'test_27::X<void (*)(test_27::Named, Local)>::value' required here, but no definition is available}}
                                             // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<void (*)(test_27::Named, Local)>::value' is explicitly instantiated in another translation unit}}
  }
  inline int argument_of_variable_template() {
    struct Local {};
    return var<Local>; // expected-warning{{instantiation of variable 'test_27::var<Local>' required here, but no definition is available}}
                       // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::var<Local>' is explicitly instantiated in another translation unit}}
  }
  inline int template_argument() {
    struct Local {};
    return Tmpl<Wrap<Local>::Tmpl>::value; // expected-warning{{instantiation of variable 'test_27::Tmpl<test_27::Wrap<Local>::Tmpl>::value' required here, but no definition is available}}
                                           // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::Tmpl<test_27::Wrap<Local>::Tmpl>::value' is explicitly instantiated in another translation unit}}
  }
  int non_type_argument() {
    return Num<0>::value; // expected-warning{{instantiation of variable 'test_27::Num<0>::value' required here, but no definition is available}}
                          // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::Num<0>::value' is explicitly instantiated in another translation unit}}
  }
  typedef void NoReturn() __attribute__((noreturn));
  int attributed_type() {
    return X<NoReturn>::value; // expected-warning{{instantiation of variable 'test_27::X<void () __attribute__((noreturn))>::value' required here, but no definition is available}}
                               // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<void () __attribute__((noreturn))>::value' is explicitly instantiated in another translation unit}}
  }
  typedef int AddressSpace __attribute__((address_space(1)));
  int address_space_type() {
    return X<AddressSpace *>::value; // expected-warning{{instantiation of variable 'test_27::X<__attribute__((address_space(1))) int *>::value' required here, but no definition is available}}
                                     // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<__attribute__((address_space(1))) int *>::value' is explicitly instantiated in another translation unit}}
  }
  typedef int Vector __attribute__((vector_size(16)));
  int vector_type() {
    return X<Vector>::value; // expected-warning{{instantiation of variable 'test_27::X<__attribute__((__vector_size__(4 * sizeof(int)))) int>::value' required here, but no definition is available}}
                             // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<__attribute__((__vector_size__(4 * sizeof(int)))) int>::value' is explicitly instantiated in another translation unit}}
  }
  typedef void ParameterAttribute(void *p __attribute__((pass_object_size(0))));
  int parameter_attribute() {
    return X<ParameterAttribute>::value; // expected-warning{{instantiation of variable 'test_27::X<void (void *)>::value' required here, but no definition is available}}
                                         // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<void (void *)>::value' is explicitly instantiated in another translation unit}}
  }
  typedef void FunctionEffect() [[clang::nonblocking]];
  int function_effect() {
    return X<FunctionEffect>::value; // expected-warning{{instantiation of variable 'test_27::X<void () __attribute__((nonblocking))>::value' required here, but no definition is available}}
                                     // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<void () __attribute__((nonblocking))>::value' is explicitly instantiated in another translation unit}}
  }
  typedef void UncheckedCallee() [[clang::cfi_unchecked_callee]];
  int unchecked_callee() {
    return X<UncheckedCallee>::value; // expected-warning{{instantiation of variable 'test_27::X<void () __attribute__((cfi_unchecked_callee))>::value' required here, but no definition is available}}
                                      // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<void () __attribute__((cfi_unchecked_callee))>::value' is explicitly instantiated in another translation unit}}
  }
  int null_pointer_type() {
    return X<decltype(nullptr)>::value; // expected-warning{{instantiation of variable 'test_27::X<std::nullptr_t>::value' required here, but no definition is available}}
                                        // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<std::nullptr_t>::value' is explicitly instantiated in another translation unit}}
  }
  struct Hidden {};
  int Hidden();
  int hidden_type() {
    return X<struct Hidden>::value; // expected-warning{{instantiation of variable 'test_27::X<test_27::Hidden>::value' required here, but no definition is available}}
                                    // expected-note@-1{{add an explicit instantiation declaration to suppress this warning if 'test_27::X<test_27::Hidden>::value' is explicitly instantiated in another translation unit}}
  }
  typedef struct Tagged {} Tagged;
  int type_with_typedef_of_same_name() {
    return X<Tagged>::value; // expected-warning{{instantiation of variable 'test_27::X<test_27::Tagged>::value' required here, but no definition is available}}
                             // expected-note@-1{{add an explicit instantiation declaration ('extern template int test_27::X<test_27::Tagged>::value;') to suppress this warning if 'test_27::X<test_27::Tagged>::value' is explicitly instantiated in another translation unit}}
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
