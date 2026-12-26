// RUN: %clang_cc1 %s -std=c++26 -freflection -fsyntax-only -verify
// RUN: %clang_cc1 %s -std=c++26 -freflection -fexperimental-new-constant-interpreter -fsyntax-only -verify

using info = decltype(^^int);
template <class T> struct S {};
template <class... Ts> struct List {};
template <class T> concept C = true;
int g(int);

consteval void splice_expression()
{
  int a = [:^^int:];            // expected-error {{unusable or unimplemented splice expression}}

  // this is not a type-only context, so this is treated as a multiplication
  [:^^int:] *p;                   // expected-error {{unusable or unimplemented splice expression}}
                                  // expected-error@-1 {{use of undeclared identifier 'p'}}

  void f1([:^^int:] p);           // expected-error {{missing 'typename' prior to splice-specifier outside a type-only context}}
  void f2(typename [:^^int:] p);

  [:^^int:] y = 0;                // expected-error {{missing 'typename' prior to splice-specifier outside a type-only context}}
  static [:^^int:] z;             // expected-error {{missing 'typename' prior to splice-specifier outside a type-only context}}

  S<[:^^int:]> s1;                // expected-error {{unparenthesized splice expression cannot be used as a template argument}}
  static_assert(C<[:^^int:]>);    // expected-error {{unparenthesized splice expression cannot be used as a template argument}}
  S<[:^^int:] *> s2;              // expected-error {{unusable or unimplemented splice expression}}
                                  // expected-error@-1 {{expected expression}}
}

template <info R> consteval void splice_specialization()
{
  using A1 = [:R:]<int>;             // expected-error {{splice with a template argument list is not yet supported}}
  using A2 = typename [:R:]<int, 3>; // expected-error {{splice with a template argument list is not yet supported}}
  using A3 = [:R:]<>;                // expected-error {{splice with a template argument list is not yet supported}}
  using A4 = S<typename [:R:]<int>>; // expected-error {{splice with a template argument list is not yet supported}}
  typename [:R:]<int> x;           // expected-error {{splice with a template argument list is not yet supported}}
  auto y = template [:R:]<int>(1); // expected-error {{splice with a template argument list is not yet supported}}
}

template <info... Rs> consteval void splice_template_parameter_pack()
{
  using L = List<[:Rs:]...>;      // expected-error {{unparenthesized splice expression cannot be used as a template argument}}
}

consteval void splice_as_nested_name_specifier()
{
  using T1 = typename [:^^int:]::type; // expected-error {{splice as nested-name-specifier is not yet supported}}
  using T2 = [:^^int:]::type;          // expected-error {{splice as nested-name-specifier is not yet supported}}
  int x = [:^^int:]::v;                // expected-error {{splice as nested-name-specifier is not yet supported}}
  auto y = [:^^int:]::type{};          // expected-error {{splice as nested-name-specifier is not yet supported}}
  int a = [:^^int:]::b;                // expected-error {{splice as nested-name-specifier is not yet supported}}
  [:^^int:]::c = 1;                    // expected-error {{splice as nested-name-specifier is not yet supported}}
  typename [:^^int:]::type t;          // expected-error {{splice as nested-name-specifier is not yet supported}}

  struct Q {
    [:^^int:]::m mm;                   // expected-error {{splice as nested-name-specifier is not yet supported}}
  };
}
