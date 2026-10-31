// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++17 -fsyntax-only -fsycl-is-host -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++17 -fsyntax-only -fsycl-is-device -verify %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fsyntax-only -fsycl-is-host -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++20 -fsyntax-only -fsycl-is-device -verify %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++23 -fsyntax-only -fsycl-is-host -fcxx-exceptions -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++23 -fsyntax-only -fsycl-is-device -verify %s

// Test overload resolution for implicit calls to sycl_kernel_launch<KI>(...)
// and sycl_reify_kernel_parameters<KI>(...) synthesized for functions declared
// with the sycl_kernel_entry_point attribute which have a parameter, or a
// parameter with a subobject, with a type that was declared with the
// sycl_reified_kernel_parameter attribute.


////////////////////////////////////////////////////////////////////////////////
// Valid declarations.
////////////////////////////////////////////////////////////////////////////////

// A unique kernel name type is required for each declared kernel entry point.
template<int, int = 0> struct KN;

// A generic sycl_reified_kernel_parameter attributed class type.
struct [[clang::sycl_reified_kernel_parameter]] SRKP {};

// A generic kernel object type.
template<int, int = 0>
struct KT {
  void operator()() const;
  SRKP srkp;
};


// sycl_reify_kernel_parameters as function template at namespace scope.
namespace ok1 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  [[clang::sycl_kernel_entry_point(KN<1>)]]
  void skep(KT<1> k) {
    k();
  }
}

// sycl_reify_kernel_parameters as function template at namespace scope with
// default template arguments and default function arguments.
namespace ok2 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI, typename KT, typename T = int>
  auto sycl_reify_kernel_parameters(KT& k, T = 2) {
    return [&] (const SRKP& srkp, T = 2) {};
  }
  [[clang::sycl_kernel_entry_point(KN<2>)]]
  void skep(KT<2> k) {
    k();
  }
}

// sycl_reify_kernel_parameters as overload set.
namespace ok3 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI>
  void sycl_reify_kernel_parameters(int);
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  [[clang::sycl_kernel_entry_point(KN<3>)]]
  void skep(KT<3> k) {
    k();
  }
}

// sycl_reify_kernel_parameters as static member function template.
namespace ok4 {
  struct handler {
  private:
    template<typename KI, typename... Ts>
    static auto sycl_kernel_launch(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
    template<typename KI, typename... Ts>
    static auto sycl_reify_kernel_parameters(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
  public:
    [[clang::sycl_kernel_entry_point(KN<4,0>)]]
    static void skep(KT<4,0> k) {
      k();
    }
    [[clang::sycl_kernel_entry_point(KN<4,1>)]]
    void skep(KT<4,1> k) {
      k();
    }
  };
}

// sycl_reify_kernel_parameters as const variable template (with constant
// initialization).
namespace ok5 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI>
  struct launcher {
    template<typename... Ts>
    auto operator()(Ts&...) const {
      return [] (auto&&... subobjects) {};
    }
  };
  template<typename KI>
  const launcher<KI> sycl_reify_kernel_parameters;
  [[clang::sycl_kernel_entry_point(KN<5>)]]
  void skep(KT<5> k) {
    k();
  }
}

#if __cplusplus >= 202302L
// sycl_reify_kernel_parameters as variable template with static call
// operator template.
namespace ok6 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI>
  struct launcher {
    template<typename... Ts>
    static auto operator()(Ts&...) {
      return [] (auto&&... subobjects) {};
    }
  };
  template<typename KI>
  launcher<KI> sycl_reify_kernel_parameters;
  [[clang::sycl_kernel_entry_point(KN<6>)]]
  void skep(KT<6> k) {
    k();
  }
}
#endif

#if __cplusplus >= 202302L
// sycl_reify_kernel_parameters as const variable template (with constant
// initiaization) and with a call operator template with explicit object parameter.
namespace ok7 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI>
  struct launcher {
    template<typename... Ts>
    auto operator()(this launcher self, Ts&...) {
      return [] (auto&... subobjects) {};
    }
  };
  template<typename KI>
  const launcher<KI> sycl_reify_kernel_parameters;
  [[clang::sycl_kernel_entry_point(KN<7>)]]
  void skep(KT<7> k) {
    k();
  }
}
#endif

// sycl_reify_kernel_parameters as base class static member function template.
namespace ok8 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename Derived>
  struct base_handler {
  protected:
    template<typename KI, typename... Ts>
    static auto sycl_reify_kernel_parameters(Ts&...) {
      return [] (auto&... subobjects) {};
    }
  };
  struct handler : protected base_handler<handler> {
  public:
    [[clang::sycl_kernel_entry_point(KN<8>)]]
    void skep(KT<8> k) {
      k();
    }
  };
}

// sycl_reify_kernel_parameters with forward reference parameters.
namespace ok9 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&&... subobjects) {};
  }
  struct [[clang::sycl_reified_kernel_parameter]] non_copyable_SRKP {
    non_copyable_SRKP(const non_copyable_SRKP&) = delete;
  };
  struct non_copyable {
    non_copyable_SRKP srkp;
  };
  struct [[clang::sycl_reified_kernel_parameter]] non_moveable_SRKP {
    non_moveable_SRKP(non_moveable_SRKP&&) = delete;
  };
  struct non_moveable {
    non_moveable_SRKP srkp;
  };
  struct [[clang::sycl_reified_kernel_parameter]] move_only_SRKP {
    move_only_SRKP(move_only_SRKP&&) = default;
  };
  struct move_only {
    move_only_SRKP srkp;
  };
  [[clang::sycl_kernel_entry_point(KN<9>)]]
  void skep(KT<9> k, non_copyable, non_moveable, move_only) {
    k();
  }
}

// ADL for sycl_reify_kernel_parameters.
namespace ok10 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KN, typename KT, typename T>
  [[clang::sycl_kernel_entry_point(KN)]]
  void skep(KT k, T t) {
    k();
  }
  namespace nested {
    template<typename KI, typename... Ts>
    auto sycl_reify_kernel_parameters(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
    struct S10 {};
  }
  template void skep<KN<10>>(KT<10>, nested::S10);
}

// Kernel parameters as SRKP types.
namespace ok11 {
  template<typename KI>
  auto sycl_kernel_launch(SRKP&, SRKP&) {
    return [&] (SRKP&, SRKP&) {};
  }
  template<typename KI>
  auto sycl_reify_kernel_parameters(SRKP&, SRKP&) {
    return [&] (SRKP&, SRKP&) {};
  }
  [[clang::sycl_kernel_entry_point(KN<11>)]]
  void skep(SRKP srkp1, SRKP srkp2) {}
}

// Kernel parameter types with SRKP base classes.
namespace ok12 {
  struct [[clang::sycl_reified_kernel_parameter]] SRKP1 {};
  struct [[clang::sycl_reified_kernel_parameter]] SRKP2 {};
  struct [[clang::sycl_reified_kernel_parameter]] SRKP3 {};
  struct KP1 : SRKP1 {};
  struct KP2 : SRKP2 {};
  struct KP3 : KP1, KP2 {};
  struct BKP1 : SRKP3 {};
  struct BKP2 : SRKP3 {};
  struct KP4 : BKP1, BKP2 {};
  template<typename KI>
  auto sycl_kernel_launch(KP1&, KP2&, KP3&, KP4&) {
    return [&] (SRKP1&, SRKP2&, SRKP1&, SRKP2&, SRKP3&, SRKP3&) {};
  }
  template<typename KI>
  auto sycl_reify_kernel_parameters(KP1&, KP2&, KP3&, KP4&) {
    return [&] (SRKP1&, SRKP2&, SRKP1&, SRKP2&, SRKP3&, SRKP3&) {};
  }
  // FIXME: Base class access must traverse intermediate base classes.
  // expected-error@+2 2 {{ambiguous conversion from derived class 'KP4' to base class 'SRKP3'}}
  [[clang::sycl_kernel_entry_point(KN<12>)]]
  void skep(KP1, KP2, KP3, KP4) {}
}

// Kernel parameter types with SRKP data members.
namespace ok13 {
  struct [[clang::sycl_reified_kernel_parameter]] SRKP1 {};
  struct [[clang::sycl_reified_kernel_parameter]] SRKP2 {};
  struct [[clang::sycl_reified_kernel_parameter]] SRKP3 {};
  struct KP1 {
    SRKP1 srkp1;
    SRKP2 srkp2;
  };
  struct KP2 {
    union {
      SRKP3 srkp3;
    };
  };
  struct KP3 {
    KP1 kp1;
  };
  template<typename KI>
  auto sycl_kernel_launch(KP1&, KP2&, KP3&) {
    return [&] (SRKP1&, SRKP2&, SRKP3&, SRKP1&, SRKP2&) {};
  }
  template<typename KI>
  auto sycl_reify_kernel_parameters(KP1&, KP2&, KP3&) {
    return [&] (SRKP1&, SRKP2&, SRKP3&, SRKP1&, SRKP2&) {};
  }
  [[clang::sycl_kernel_entry_point(KN<13>)]]
  void skep(KP1, KP2, KP3) {}
}

// Kernel parameter types with SRKP array data members.
namespace ok14 {
  struct [[clang::sycl_reified_kernel_parameter]] SRKP1 {};
  struct [[clang::sycl_reified_kernel_parameter]] SRKP2 {};
  struct [[clang::sycl_reified_kernel_parameter]] SRKP3 {};
  struct KP1 {
    SRKP1 srkp1[2];
    SRKP2 srkp2[2];
  };
  struct KP2 {
    struct MT {
      SRKP3 srkp3;
    };
    MT dma[2];
  };
  template<typename KI>
  auto sycl_kernel_launch(KP1&, KP2&) {
    // expected-note@+1   {{candidate function not viable: requires 6 arguments, but 1 was provided}}
    return [&] (SRKP1&, SRKP1&, SRKP2&, SRKP2&, SRKP3&, SRKP3&) {};
  }
  template<typename KI>
  auto sycl_reify_kernel_parameters(KP1&, KP2&) {
    return [&] (SRKP1&, SRKP1&, SRKP2&, SRKP2&, SRKP3&, SRKP3&) {};
  }
  // FIXME: Array accesses are broken.
  // expected-error-re@+4 {{no matching function for call to object of type '(lambda at {{.*}})'}}
  // expected-note@+2     {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1     {{in implicit call to the callable returned by 'sycl_kernel_launch' with function arguments (lvalue of type 'SRKP3') required here}}
  [[clang::sycl_kernel_entry_point(KN<14>)]]
  void skep(KP1, KP2) {}
}


// Const correctness for kernel parameter types with SRKP subobjects
// when calling sycl_reify_kernel_parameters.
namespace ok15 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate function template not viable: 1st argument ('const KT<15>') would lose const qualifier}}
  template<typename KI>
  auto sycl_reify_kernel_parameters(KT<15>&) {
    return [&] (SRKP&) {};
  }
  // FIXME: sycl_reify_kernel_parameters and its returned callable should be
  // FIXME: passed non-const lvalues.
  // expected-error@+4 {{no matching function for call to 'sycl_reify_kernel_parameters'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<KN<15>>' and function arguments (lvalue of type 'const KT<15>') required here}}
  [[clang::sycl_kernel_entry_point(KN<15>)]]
  void skep(const KT<15>& k) {
    k();
  }
}

////////////////////////////////////////////////////////////////////////////////
// Invalid declarations.
////////////////////////////////////////////////////////////////////////////////

// A unique kernel name type is required for each declared kernel entry point.
template<int, int = 0> struct BADKN;

// A generic kernel object type.
template<int, int = 0>
struct BADKT {
  void operator()() const;
  SRKP srkp;
};


// Undeclared sycl_reify_kernel_parameters identifier.
namespace bad1 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{use of undeclared identifier 'sycl_reify_kernel_parameters'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<1>>' and function arguments (lvalue of type 'BADKT<1>') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<1>)]]
  void skep(BADKT<1> k) {
    k();
  }
}

// No matching function for call to sycl_reify_kernel_parameters; not a
// template.
namespace bad2 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+1 {{declared as a non-template here}}
  void sycl_reify_kernel_parameters(BADKT<2>);
  // expected-error@+4 {{'sycl_reify_kernel_parameters' does not refer to a template}}
  // expected-note@+2 {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1 {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<2>>' required here}}
  [[clang::sycl_kernel_entry_point(BADKN<2>)]]
  void skep(BADKT<2> k) {
    k();
  }
}

// sycl_kernel_launch returns void when a callable object is required.
namespace bad3 {
  template<typename KI, typename... Ts>
  void sycl_kernel_launch(Ts&...) {}
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{called object type 'void' is not a function or function pointer}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to the callable returned by 'sycl_kernel_launch' with function arguments (lvalue of type 'SRKP') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<3>)]]
  void skep(BADKT<3> k) {
    k();
  }
}

// sycl_reify_kernel_parameters returns void, but a callable object is required.
namespace bad4 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI, typename... Ts>
  void sycl_reify_kernel_parameters(Ts&...) {}
  // expected-error@+4 {{called object type 'void' is not a function or function pointer}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to the callable returned by 'sycl_reify_kernel_parameters' with function arguments (lvalue of type 'SRKP') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<4>)]]
  void skep(BADKT<4> k) {
    k();
  }
}

// sycl_kernel_launch returns non-void but does not return a callable object.
namespace bad5 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return nullptr;
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{called object type 'std::nullptr_t' is not a function or function pointer}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to the callable returned by 'sycl_kernel_launch' with function arguments (lvalue of type 'SRKP') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<5>)]]
  void skep(BADKT<5> k) {
    k();
  }
}

// sycl_reify_kernel_parameters returns non-void but does not return a callable object.
namespace bad6 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return 6;
  }
  // expected-error@+4 {{called object type 'int' is not a function or function pointer}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to the callable returned by 'sycl_reify_kernel_parameters' with function arguments (lvalue of type 'SRKP') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<6>)]]
  void skep(BADKT<6> k) {
    k();
  }
}

// sycl_kernel_launch returns a callable that does not return void.
namespace bad7 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {
      return 7;
    };
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // FIXME: not yet diagnosed.
  [[clang::sycl_kernel_entry_point(BADKN<7>)]]
  void skep(BADKT<7> k) {
    k();
  }
}

// sycl_reify_kernel_parameters returns a callable that does not return void.
namespace bad8 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {
      return 8;
    };
  }
  // FIXME: not yet diagnosed.
  [[clang::sycl_kernel_entry_point(BADKN<8>)]]
  void skep(BADKT<8> k) {
    k();
  }
}

// sycl_reify_kernel_parameters as non-static member function template.
namespace bad9 {
  struct handler {
  private:
    template<typename KI, typename... Ts>
    auto sycl_kernel_launch(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
    template<typename KI, typename... Ts>
    auto sycl_reify_kernel_parameters(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
  public:
    // FIXME: This diagnostic would benefit from further elaboration.
    // expected-error@+2 {{'this' cannot be implicitly used in a potentially evaluated expression in the body of a function declared with the 'clang::sycl_kernel_entry_point' attribute}}
    [[clang::sycl_kernel_entry_point(BADKN<9>)]]
    void skep(BADKT<9> k) {
      k();
    }
  };
}

#if __cplusplus >= 202302L
// sycl_reify_kernel_parameters as non-static member function template with
// explicit object parameter.
namespace bad10 {
  struct handler {
  private:
    template<typename KI, typename... Ts>
    auto sycl_kernel_launch(this handler self, Ts&...) {
      return [&] (auto&... subobjects) {};
    }
    template<typename KI, typename... Ts>
    auto sycl_reify_kernel_parameters(this handler self, Ts&...) {
      return [&] (auto&... subobjects) {};
    }
  public:
    // FIXME: This diagnostic would benefit from further elaboration.
    // expected-error@+2 {{'this' cannot be implicitly used in a potentially evaluated expression in the body of a function declared with the 'clang::sycl_kernel_entry_point' attribute}}
    [[clang::sycl_kernel_entry_point(BADKN<10>)]]
    void skep(BADKT<10> k) {
      k();
    }
  };
}
#endif

// sycl_reify_kernel_parameters as base class non-static member function
// template.
namespace bad11 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename Derived>
  struct base_handler {
  protected:
    template<typename KI, typename... Ts>
    auto sycl_reify_kernel_parameters(Ts&...) {
      return [] (auto&... subobjects) {};
    }
  };
  struct handler : protected base_handler<handler> {
  public:
    // FIXME: This diagnostic would benefit from further elaboration.
    // expected-error@+2 {{'this' cannot be implicitly used in a potentially evaluated expression in the body of a function declared with the 'clang::sycl_kernel_entry_point' attribute}}
    [[clang::sycl_kernel_entry_point(BADKN<11>)]]
    void skep(BADKT<11> k) {
      k();
    }
  };
}

// sycl_reify_kernel_parameters with non-reference parameters and a move-only
// type declared with sycl_reified_kernel_parameter.
namespace bad12 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    // expected-note@+1 {{passing argument to parameter 'subobjects' here}}
    return [&] (auto... subobjects) {};
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    // The error issued for the implicit call to sycl_kernel_launch prevents
    // semantic analysis from reaching the implict call to
    // sycl_reify_kernel_parameters.
    return [&] (auto... subobjects) {};
  }
  struct [[clang::sycl_reified_kernel_parameter]] move_only_SRKP {
    // expected-note@+1 {{copy constructor is implicitly deleted because 'move_only_SRKP' has a user-declared move constructor}}
    move_only_SRKP(move_only_SRKP&&) = default;
  };
  struct KP {
    move_only_SRKP srkp;
  };
  // expected-error@+4 {{call to implicitly-deleted copy constructor of 'bad12::move_only_SRKP'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to the callable returned by 'sycl_kernel_launch' with function arguments (lvalue of type 'SRKP', lvalue of type 'move_only_SRKP') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<12>)]]
  void skep(BADKT<12> k, KP) {
    k();
  }
}

// No matching function for call to sycl_reify_kernel_parameters; not enough
// arguments.
namespace bad13 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate function template not viable: requires 2 arguments, but 1 was provided}}
  template<typename KI, typename KT>
  auto sycl_reify_kernel_parameters(KT&, int) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{no matching function for call to 'sycl_reify_kernel_parameters'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<13>>' and function arguments (lvalue of type 'BADKT<13>') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<13>)]]
  void skep(BADKT<13> k) {
    k();
  }
}

// No matching function for call to sycl_reify_kernel_parameters; too many
// arguments.
namespace bad14 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate function template not viable: requires 1 argument, but 2 were provided}}
  template<typename KI, typename KT>
  auto sycl_reify_kernel_parameters(KT&) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+5 {{no matching function for call to 'sycl_reify_kernel_parameters'}}
  // expected-note@+3  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+2  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<14, 0>>' and function arguments (lvalue of type 'BADKT<14>', lvalue of type 'int') required here}}
  template<typename KN, typename KT>
  [[clang::sycl_kernel_entry_point(KN)]]
  void skep(KT k, int i) {
    k();
  }
  // expected-note@+1 {{in instantiation of function template specialization 'bad14::skep<BADKN<14>, BADKT<14>>' requested here}}
  template void skep<BADKN<14>>(BADKT<14>, int);
}

// No matching function for call to sycl_reify_kernel_parameters; mismatched
// function parameter type.
namespace bad15 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate function template not viable: no known conversion from 'BADKT<15>' to 'int' for 1st argument}}
  template<typename KI>
  auto sycl_reify_kernel_parameters(int) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+5 {{no matching function for call to 'sycl_reify_kernel_parameters'}}
  // expected-note@+3  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+2  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<15, 0>>' and function arguments (lvalue of type 'BADKT<15>') required here}}
  template<typename KN, typename KT>
  [[clang::sycl_kernel_entry_point(KN)]]
  void skep(KT k) {
    k();
  }
  // expected-note@+1 {{in instantiation of function template specialization 'bad15::skep<BADKN<15>, BADKT<15>>' requested here}}
  template void skep<BADKN<15>>(BADKT<15>);
}

// No matching function for call to sycl_reify_kernel_parameters; mismatched
// template parameter kind.
namespace bad16 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate template ignored: template argument for non-type template parameter must be an expression}}
  template<int, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{no matching function for call to 'sycl_reify_kernel_parameters'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<16>>' and function arguments (lvalue of type 'BADKT<16>') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<16>)]]
  void skep(BADKT<16> k) {
    k();
  }
}

// No matching function for call to sycl_reify_kernel_parameters;
// substitution failure.
namespace bad17 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate template ignored: substitution failure [with KI = __sycl_kernel_info<BADKN<17>>, KT = BADKT<17>]: no type named 'no_such_type' in 'BADKT<17>'}}
  template<typename KI, typename KT, typename T = typename KT::no_such_type>
  auto sycl_reify_kernel_parameters(KT&) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{no matching function for call to 'sycl_reify_kernel_parameters'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<17>>' and function arguments (lvalue of type 'BADKT<17>') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<17>)]]
  void skep(BADKT<17> k) {
    k();
  }
}

// No matching function for call to sycl_reify_kernel_parameters;
// deduction failure.
namespace bad18 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate template ignored: couldn't infer template argument 'T'}}
  template<typename KI, typename KT, typename T>
  auto sycl_reify_kernel_parameters(KT&) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{no matching function for call to 'sycl_reify_kernel_parameters'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<18>>' and function arguments (lvalue of type 'BADKT<18>') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<18>)]]
  void skep(BADKT<18> k) {
    k();
  }
}

// No matching function for call to sycl_reify_kernel_parameters object;
// mismatched function parameter type.
namespace bad19 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI>
  struct launcher {
    // expected-note@+2 {{candidate function template not viable: no known conversion from 'BADKT<19>' to 'int' for 1st argument}}
    template<typename... Ts>
    auto operator()(int, Ts...) const {
      return [&] (auto&... subobjects) {};
    }
  };
  template<typename KI>
  const launcher<KI> sycl_reify_kernel_parameters;
  // expected-error@+5 {{no matching function for call to object of type 'const launcher<__sycl_kernel_info<BADKN<19, 0>>>'}}
  // expected-note@+3  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+2  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<19, 0>>' and function arguments (lvalue of type 'BADKT<19>') required here}}
  template<typename KN, typename KT>
  [[clang::sycl_kernel_entry_point(KN)]]
  void skep(KT k) {
    k();
  }
  // expected-note@+1 {{in instantiation of function template specialization 'bad19::skep<BADKN<19>, BADKT<19>>' requested here}}
  template void skep<BADKN<19>>(BADKT<19>);
}

// No matching function for call to sycl_reify_kernel_parameters object;
// mismatched template parameter kind.
namespace bad20 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<int KI>
  struct launcher {
    template<typename... Ts>
    auto operator()(Ts&...) const {
      return [&] (auto&... subobjects) {};
    }
  };
  // expected-note@+1 {{template parameter is declared here}}
  template<int KI>
  const launcher<KI> sycl_reify_kernel_parameters;
  // expected-error@+5 {{template argument for non-type template parameter must be an expression}}
  // expected-note@+3  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+2  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<KN>' required here}}
  template<typename KN, typename KT>
  [[clang::sycl_kernel_entry_point(KN)]]
  void skep(KT k) {
    k();
  }
  template void skep<BADKN<20>>(BADKT<20>);
}

// sycl_reify_kernel_parameters as variable template with private call
// operator template.
namespace bad21 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename KI>
  struct launcher {
  private:
    // expected-note@+2 2{{declared private here}}
    template<typename... Ts>
    auto operator()(Ts&...) const {
      return [&] (auto&... subobjects) {};
    }
  };
  template<typename KI>
  const launcher<KI> sycl_reify_kernel_parameters;
  // FIXME: This error is diagnosed at two distinct locations (same line, different column).
  // expected-error@+4 2{{'operator()' is a private member of 'bad21::launcher<__sycl_kernel_info<BADKN<21>>>'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<21>>' and function arguments (lvalue of type 'BADKT<21>') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<21>)]]
  void skep(BADKT<21> k) {
    k();
  }
}

// Ambiguous reference to sycl_reify_kernel_parameters.
namespace bad22 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  inline namespace in1 {
    // expected-note@+2 {{candidate found by name lookup is 'bad22::in1::sycl_reify_kernel_parameters'}}
    template<typename KI, typename... Ts>
    auto sycl_reify_kernel_parameters(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
  }
  inline namespace in2 {
    template<typename KI>
    struct launcher {
      template<typename KT, typename... Ts>
      auto operator()(Ts&...) const {
        return [&] (auto&... subobjects) {};
      }
    };
    // expected-note@+2 {{candidate found by name lookup is 'bad22::in2::sycl_reify_kernel_parameters'}}
    template<typename KI>
    const launcher<KI> sycl_reify_kernel_parameters;
  }
  // expected-error@+5 {{reference to 'sycl_reify_kernel_parameters' is ambiguous}}
  // expected-note@+3  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+2  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<KN>' required here}}
  template<typename KN, typename KT>
  [[clang::sycl_kernel_entry_point(KN)]]
  void skep(KT k) {
    k();
  }
  template void skep<BADKN<22>>(BADKT<22>);
}

// Ambiguous call to sycl_reify_kernel_parameters.
namespace bad23 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate function [with KI = __sycl_kernel_info<BADKN<23>>, KT = BADKT<23>]}}
  template<typename KI, typename KT>
  auto sycl_reify_kernel_parameters(KT&, signed char) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+2 {{candidate function [with KI = __sycl_kernel_info<BADKN<23>>, KT = BADKT<23>]}}
  template<typename KI, typename KT>
  auto sycl_reify_kernel_parameters(KT&, unsigned char) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{call to 'sycl_reify_kernel_parameters' is ambiguous}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<23>>' and function arguments (lvalue of type 'BADKT<23>', lvalue of type 'int') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<23>)]]
  void skep(BADKT<23> k, int i) {
    k();
  }
}

// Call to member sycl_reify_kernel_parameters from non-static member.
namespace bad24 {
  struct S {
    template<typename KI, typename... Ts>
    static auto sycl_kernel_launch(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
    template<typename KI, typename... Ts>
    auto sycl_reify_kernel_parameters(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
    // expected-error@+4 {{call to non-static member function without an object argument}}
    // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
    // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<24>>' required here}}
    [[clang::sycl_kernel_entry_point(BADKN<24>)]]
    static void skep(BADKT<24> k) {
      k();
    }
  };
}

// sycl_reify_kernel_parameters as dependent base class static member function
// template.
namespace bad25 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  template<typename Derived>
  struct base_handler {
  protected:
    // expected-note@+2 {{member is declared here}}
    template<typename KI, typename... Ts>
    static auto sycl_reify_kernel_parameters(Ts&...) {
      return [&] (auto&... subobjects) {};
    }
  };
  template<int N>
  struct handler : protected base_handler<handler<N>> {
    // Lookup for sycl_reify_kernel_parameters fails because lookup in dependent base
    // classes requires explicit qualification.
    // expected-error@+4 {{explicit qualification required to use member 'sycl_reify_kernel_parameters' from dependent base class}}
    // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
    // expected-note@+1  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<25>>' and function arguments (lvalue of type 'BADKT<25>') required here}}
    [[clang::sycl_kernel_entry_point(BADKN<25>)]]
    void skep(BADKT<25> k) {
      k();
    }
  };
  // expected-note@+1 {{in instantiation of member function 'bad25::handler<25>::skep' requested here}}
  template void handler<25>::skep(BADKT<25>);
}

// sycl_reify_kernel_parameters with non-reference parameters and non-moveable
// arguments.
namespace bad26 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    // expected-note@+1 2 {{passing argument to parameter 'subobjects' here}}
    return [&] (auto... subobjects) {};
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    // The error issued for the implicit call to sycl_kernel_launch prevents
    // semantic analysis from reaching the implict call to
    // sycl_reify_kernel_parameters.
    return [&] (auto... subobjects) {};
  }
  struct [[clang::sycl_reified_kernel_parameter]] non_copyable_SRKP {
    // expected-note@+1 {{'non_copyable_SRKP' has been explicitly marked deleted here}}
    non_copyable_SRKP(const non_copyable_SRKP&) = delete;
  };
  struct non_copyable_KP {
    non_copyable_SRKP srkp;
  };
  // expected-error@+4 {{call to deleted constructor of 'bad26::non_copyable_SRKP'}}
  // expected-note@+2 {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1 {{in implicit call to the callable returned by 'sycl_kernel_launch' with function arguments (lvalue of type 'SRKP', lvalue of type 'non_copyable_SRKP') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<26,0>)]]
  void skep(BADKT<26,0> k, non_copyable_KP) {
    k();
  }
  struct [[clang::sycl_reified_kernel_parameter]] non_moveable_SRKP {
    // expected-note@+1 {{copy constructor is implicitly deleted because 'non_moveable_SRKP' has a user-declared move constructor}}
    non_moveable_SRKP(non_moveable_SRKP&&) = delete;
  };
  struct non_moveable_KP {
    non_moveable_SRKP srkp;
  };
  // expected-error@+4 {{call to implicitly-deleted copy constructor of 'bad26::non_moveable_SRKP'}}
  // expected-note@+2 {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1 {{in implicit call to the callable returned by 'sycl_kernel_launch' with function arguments (lvalue of type 'SRKP', lvalue of type 'non_moveable_SRKP') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<26,1>)]]
  void skep(BADKT<26,1> k, non_moveable_KP) {
    k();
  }
}

// sycl_reify_kernel_parameters declared after use and not found by ADL.
namespace bad27 {
  template<typename KI, typename... Ts>
  auto sycl_kernel_launch(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+5 {{call to function 'sycl_reify_kernel_parameters' that is neither visible in the template definition nor found by argument-dependent lookup}}
  // expected-note@+3  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+2  {{in implicit call to 'sycl_reify_kernel_parameters' with template argument '__sycl_kernel_info<BADKN<27, 0>>' and function arguments (lvalue of type 'BADKT<27>') required here}}
  template<typename KN, typename KT>
  [[clang::sycl_kernel_entry_point(KN)]]
  void skep(KT k) {
    k();
  }
  // expected-note@+2 {{'sycl_reify_kernel_parameters' should be declared prior to the call site or in the global namespace}}
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-note@+1 {{in instantiation of function template specialization 'bad27::skep<BADKN<27>, BADKT<27>>' requested here}}
  template void skep<BADKN<27>>(BADKT<27>);
}

// Const correctness for kernel parameter types with SRKP subobjects
// when calling sycl_kernel_launch.
namespace bad28 {
  // expected-note@+2 {{candidate function template not viable: 1st argument ('const BADKT<28>') would lose const qualifier}}
  template<typename KI>
  auto sycl_kernel_launch(BADKT<28>&) {
    return [&] (SRKP&) {};
  }
  template<typename KI, typename... Ts>
  auto sycl_reify_kernel_parameters(Ts&...) {
    return [&] (auto&... subobjects) {};
  }
  // expected-error@+4 {{no matching function for call to 'sycl_kernel_launch'}}
  // expected-note@+2  {{this indicates a problem with the SYCL runtime header files; please consider reporting this to your SYCL runtime provider}}
  // expected-note@+1  {{in implicit call to 'sycl_kernel_launch' with template argument '__sycl_kernel_info<BADKN<28>>' and function arguments (lvalue of type 'const BADKT<28>') required here}}
  [[clang::sycl_kernel_entry_point(BADKN<28>)]]
  void skep(const BADKT<28>& k) {
    k();
  }
}
