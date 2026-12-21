// RUN: %clang_cc1 -fsyntax-only -verify=expected,cxx %s
// RUN: %clang_cc1 -x c -fsyntax-only -verify=expected,c %s

// expected-warning@+3 {{declaration does not declare anything}}
// expected-note@+2 {{to match this '{'}}
// cxx-error@+1 {{anonymous structs and classes must be class members}}
struct {
  // c-warning@+2 {{declaration does not declare anything}}
  // cxx-error@+1 {{types cannot be declared in an anonymous struct}}
  enum a1 {
    b1 = (struct c1
  // cxx-error@-1 {{expected ';' after struct}}
  // expected-note@-2 {{to match this '('}}
};
// expected-error@-1 {{expected ')'}}
// c-error@-2 {{expected expression}}

// c-warning@+2 {{declaration does not declare anything}}
// cxx-error@+1 {{types cannot be declared in an anonymous struct}}
struct c1 {
};

// expected-note@+1 {{to match this '{'}}
union {
  // c-warning@+1 {{declaration does not declare anything}}
  enum a2 {
    b2 = (union c2
  // cxx-error@-1 {{expected ';' after union}}
  // expected-note@-2 {{to match this '('}}
};
// expected-error@-1 {{expected ')'}}
// c-error@-2 {{expected expression}}

// c-warning@+1 {{declaration does not declare anything}}
union c2 {
};
// c-error@-1 {{expected ';' after union}}

#ifdef __cplusplus
  // cxx-note@+2 {{to match this '{'}}
  // expected-warning@+1 {{declaration does not declare anything}}
  class {
    // cxx-error@+1 {{types cannot be declared in an anonymous struct}}
    enum a3 {
      b3 = (class c3
        // cxx-error@-1 {{expected ';' after class}}
        // cxx-note@-2 {{to match this '('}}
        // cxx-note@-3 {{previously declared 'public' here}}
  };
  // cxx-error@-1 {{expected ')'}}

  // cxx-error@+2 {{types cannot be declared in an anonymous struct}}
  // cxx-error@+1 {{'c3' redeclared with 'private' access}}
  class c3 {
  };
  // cxx-error@-1 {{expected ';' after class}}
#endif

// cxx-error@+2 {{expected ';' after union}} \ cxx-error@+2 3 {{expected '}'}}
// c-error@+1 2 {{expected '}'}}
// expected-error {{expected ';' after struct}}
