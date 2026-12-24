// RUN: %clang_cc1 -fsyntax-only -verify -std=c++17 %s

// GH59996: an inherited constructor keeps the base constructor's access.
// CWG 2799 (accepted as a DR): a class that inherits a default constructor does
// not implicitly declare a default constructor of its own; the inherited
// constructor is used directly, carrying its own access.

namespace protected_default_ctor {
  struct Foo {
  protected:
    Foo() = default; // expected-note {{declared protected here}}
  };
  struct Bar : Foo {
  public:
    using Foo::Foo;
    Bar(const Bar &) = default;
  };

  static_assert(!__is_constructible(Bar), "not default-constructible");
  static_assert(__is_constructible(Bar, const Bar &), "copy ctor is public");
  Bar b; // expected-error {{calling a protected constructor of class 'protected_default_ctor::Foo'}}
}

namespace private_default_ctor {
  struct Foo {
  private:
    Foo() = default; // expected-note {{declared private here}}
  };
  struct Bar : Foo {
  public:
    using Foo::Foo;
    Bar(const Bar &) = default;
  };

  static_assert(!__is_constructible(Bar), "not default-constructible");
  Bar b; // expected-error {{calling a private constructor of class 'private_default_ctor::Foo'}}
}

namespace public_default_ctor {
  struct Foo {
  public:
    Foo() = default;
  };
  struct Bar : Foo {
  public:
    using Foo::Foo;
    Bar(const Bar &) = default;
  };

  static_assert(__is_constructible(Bar), "default-constructible");
  Bar b; // ok
}

namespace protected_arg_ctor {
  struct Foo {
  protected:
    Foo(int); // expected-note {{declared protected here}}
  };
  struct Bar : Foo {
  public:
    using Foo::Foo;
  };

  static_assert(!__is_constructible(Bar, int), "int ctor is protected");
  Bar b(1); // expected-error {{calling a protected constructor of class 'protected_arg_ctor::Foo'}}
}
