// RUN: %clang_cc1 -fsyntax-only -verify -std=c23 %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c23 -Wvisibility %s

// In C23 mode, we only want to diagnose a declaration in a prototype if that
// declaration is for an incomplete tag type. Otherwise, we silence the
// diagnostic because the function could be called with a compatible type.

void f(struct Incomplete); // expected-warning {{will not be visible outside of this function}}
void g(struct Complete { int x; });

struct A {
  struct B {
    int j;
  } b;
};

void complicated(struct A { struct B { int j; } b; }); // Okay

// The nested struct B is a new type in the prototype scope, not a redeclaration
// of the file-scope struct B, so the two need not be compatible.
void also_complicated(struct A { struct B { int glorx; } b; }); // Okay

// Two definitions in the same prototype scope must still be compatible.
void same_scope(struct C { int j; } c1, struct C { int glorx; } c2); // expected-error {{type 'struct C' has incompatible definitions}} \
                                                                        expected-note {{field has name 'glorx' here}} \
                                                                        expected-note {{field has name 'j' here}}
