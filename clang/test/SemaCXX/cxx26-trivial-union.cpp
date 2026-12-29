// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify=cxx23 %s
// RUN: %clang_cc1 -std=c++26 -fsyntax-only -verify=cxx26 %s
// RUN: %clang_cc1 -std=c++26 -fsyntax-only -verify=cxx26 %s -fexperimental-new-constant-interpreter

// P3074R7 (trivial unions), with the destructor rule of CWG3189:
// - a union's variant members don't make its default constructor or
//   destructor non-trivial;
// - a variant member's default constructor is never called by default
//   construction, and the "all members const" rule is gone;
// - a variant member whose destructor is deleted, inaccessible, or
//   non-trivial deletes the destructor of X only if it has a default member
//   initializer or X has a user-provided constructor. Members of anonymous
//   unions are variant members of the enclosing class.

// cxx23-no-diagnostics

#define TRIVIAL(T)                                                             \
  (__is_trivially_constructible(T) && __is_trivially_destructible(T))

struct NT {
  NT();
  NT(const NT &);
  ~NT();
};

struct CNTI {
  int i;
  constexpr CNTI(int i) : i(i) {}
  constexpr ~CNTI() {}
};

#if __cplusplus > 202302L
#define CXX26 1
#else
#define CXX26 0
#endif

// P3074R7 section 4.
union U1 { NT s; };
static_assert(TRIVIAL(U1) == CXX26);
static_assert(__is_constructible(U1) == CXX26);
static_assert(__is_destructible(U1) == CXX26);

union U2 { NT s = NT(); };
U2 *make_u2() { return new U2; } // the default constructor is not deleted
static_assert(!__is_trivially_constructible(U2));
static_assert(!__is_destructible(U2));

union U3 { NT s[10]; };
static_assert(TRIVIAL(U3) == CXX26);

union U4 { NT s; U4 *next = nullptr; };
static_assert(!__is_trivially_constructible(U4));
static_assert(__is_constructible(U4) == CXX26); // (needs the destructor)
static_assert(__is_trivially_destructible(U4) == CXX26);

// CWG3189's examples: well-formed in both modes.
union C1 {
  int a = 42;
  long b;
} c1;
union C2 {
  C2(int i) : i(i) {}
  int i;
} c2(5);
// A default member initializer still makes the default constructor
// non-trivial.
static_assert(!__is_trivially_constructible(C1));

// A user-provided constructor -- any constructor -- deletes the destructor.
union D1 { D1(int); NT s; };
static_assert(!__is_destructible(D1));
union D3 { template <class T> D3(T); NT s; };
static_assert(!__is_destructible(D3));
#if CXX26
union D2 { D2(); NT s; };
D2::D2() = default; // user-provided: not defaulted on its first declaration
static_assert(!__is_destructible(D2));
// Explicitly defaulted on its first declaration: not user-provided, and the
// explicitly defaulted members are trivial as the implicit ones would be.
union D4 { D4() = default; ~D4() = default; NT s; };
static_assert(TRIVIAL(D4));
#endif

// In a class template, per specialization.
template <class T> union TU { TU(int); T s; };
static_assert(!__is_destructible(TU<NT>) || !CXX26);
static_assert(__is_destructible(TU<int>));
static_assert(TRIVIAL(TU<NT>) == false); // (user-provided constructor)

// Members of anonymous unions are variant members of the enclosing class.
struct E1 { E1(int); union { NT s; }; };
static_assert(!__is_destructible(E1));
struct E2 { union { NT s; }; };
static_assert(TRIVIAL(E2) == CXX26);
// Such a class isn't an implicit-lifetime class: its destructor is deleted,
// even though it has trivial copy and move constructors.
struct TrivialCopy { ~TrivialCopy(); };
union IL1 { IL1(int); TrivialCopy s; };
static_assert(!__builtin_is_implicit_lifetime(IL1));
struct IL2 { IL2(int); union { TrivialCopy s; }; };
static_assert(!__builtin_is_implicit_lifetime(IL2));
// An inherited constructor is not user-provided in the derived class.
struct B { B(int); };
struct E3 : B { using B::B; union { NT s; }; };
static_assert(__is_trivially_destructible(E3) == CXX26);

// Nested anonymous members, without and with a default member initializer.
union N1 { struct { NT x; }; };
static_assert(TRIVIAL(N1) == CXX26);
union N1d { struct { NT x = NT(); }; };
static_assert(!__is_destructible(N1d));
struct N2 { union { NT x; }; };
static_assert(TRIVIAL(N2) == CXX26);
struct N2d { union { NT x = NT(); }; };
static_assert(!__is_destructible(N2d));
union N3 { union { NT x; }; };
static_assert(TRIVIAL(N3) == CXX26);
union N3d { union { NT x = NT(); }; };
static_assert(!__is_destructible(N3d));
struct N4 { union { struct { union { NT x; }; }; }; };
static_assert(TRIVIAL(N4) == CXX26);
struct N4d { union { struct { union { NT x = NT(); }; }; }; };
static_assert(!__is_destructible(N4d));
// A user-provided constructor reaches through nested anonymous unions.
struct N5 { N5(int); union { union { NT x; }; }; };
static_assert(!__is_destructible(N5) || !CXX26);

// No "all variant members const" rule.
union K1 { const int a; const int b; };
static_assert(__is_constructible(K1) == CXX26);
struct K2 { union { const int a; const int b; }; };
static_assert(__is_constructible(K2) == CXX26);

// Arrays, including multidimensional ones.
union A1 { NT s[2][3]; };
static_assert(TRIVIAL(A1) == CXX26);

// A variant member with a deleted destructor: the union's destructor is
// trivial unless a default member initializer or user-provided constructor
// would need it.
struct DD { ~DD() = delete; };
union V1 { DD d; };
static_assert(__is_destructible(V1) == CXX26);
union V2 { V2(); DD d; };
static_assert(!__is_destructible(V2));

// An inaccessible destructor with a default member initializer deletes both
// the destructor and the default constructor.
class PD {
  ~PD() {}
public:
  PD() {}
};
union V3 { PD p = {}; };
static_assert(!__is_destructible(V3));
static_assert(!__is_constructible(V3));

// Copy and move are unchanged.
union CP { NT s; };
static_assert(!__is_constructible(CP, const CP &));
static_assert(!__is_constructible(CP, CP &&));

#if CXX26
// Diagnostics.
union G1 {
  G1(int); // cxx26-note {{user-provided constructor declared here}}
  NT s;    // cxx26-note {{destructor of 'G1' is implicitly deleted because variant member 's' has a non-trivial destructor and 'G1' has a user-provided constructor}}
};
void g1() { G1 g(1); } // cxx26-error {{attempt to use a deleted function}}

union G2 {
  NT s = NT(); // cxx26-note {{destructor of 'G2' is implicitly deleted because variant member 's' has a non-trivial destructor and has a default member initializer}}
};
void g2() { G2 g; } // cxx26-error {{attempt to use a deleted function}}

struct DelDtor {
  ~DelDtor() = delete; // cxx26-note 2{{'~DelDtor' has been explicitly marked deleted here}}
};
union G3 {
  DelDtor d = {}; // cxx26-note {{default constructor of 'G3' is implicitly deleted because variant member 'd' has a deleted destructor and has a default member initializer}}
};
void g3() { G3 g; } // cxx26-error {{call to implicitly-deleted default constructor of 'G3'}}

union G4 {
  PD p = {}; // cxx26-note {{default constructor of 'G4' is implicitly deleted because variant member 'p' has an inaccessible destructor and has a default member initializer}}
};
void g4() { G4 g; } // cxx26-error {{call to implicitly-deleted default constructor of 'G4'}}

union G5 {
  G5(int); // cxx26-note {{user-provided constructor declared here}}
  DelDtor d; // cxx26-note {{destructor of 'G5' is implicitly deleted because variant member 'd' has a deleted destructor and 'G5' has a user-provided constructor}}
};
void g5() { G5 g(1); } // cxx26-error {{attempt to use a deleted function}}

union G6 {
  G6(int); // cxx26-note {{user-provided constructor declared here}}
  PD p; // cxx26-note {{destructor of 'G6' is implicitly deleted because variant member 'p' has an inaccessible destructor and 'G6' has a user-provided constructor}}
};
void g6() { G6 g(1); } // cxx26-error {{attempt to use a deleted function}}

// The deleted variant member destructor is called by the destructor of a
// union with a default member initializer, and noted as such.
union G7 {
  DelDtor d = {}; // cxx26-note {{destructor of 'G7' is implicitly deleted because variant member 'd' has a deleted destructor and has a default member initializer}}
  G7(int);
};
void g7(G7 *p) { p->~G7(); } // cxx26-error {{attempt to use a deleted function}}

// Even an ambiguous set of default constructors, or a deleted one, is no
// different from any other user-provided constructor.
union G8 {
  G8(int = 0); // cxx26-note {{user-provided constructor declared here}}
  G8(double = 0.0);
  NT s; // cxx26-note {{destructor of 'G8' is implicitly deleted because variant member 's' has a non-trivial destructor and 'G8' has a user-provided constructor}}
};
G8 g8(42); // cxx26-error {{attempt to use a deleted function}}
union G9 {
  G9() = delete;
  G9(int); // cxx26-note {{user-provided constructor declared here}}
  NT s; // cxx26-note {{destructor of 'G9' is implicitly deleted because variant member 's' has a non-trivial destructor and 'G9' has a user-provided constructor}}
};
G9 g9(1); // cxx26-error {{attempt to use a deleted function}}

// An array member with a default member initializer, directly or as a member
// of an anonymous struct.
union G10 {
  CNTI arr[2] = {1, 2}; // cxx26-note {{destructor of 'G10' is implicitly deleted because variant member 'arr' has a non-trivial destructor and has a default member initializer}}
};
G10 g10; // cxx26-error {{attempt to use a deleted function}}
union G11 {
  struct { // cxx26-note-re {{destructor of 'G11' is implicitly deleted because variant member 'G11::(anonymous struct at {{.+}})' has a non-trivial destructor and has a default member initializer}}
    CNTI x = 1;
  };
};
G11 g11; // cxx26-error {{attempt to use a deleted function}}

// A default member initializer on another member doesn't matter.
union G12 {
  G12() = default;
  NT s;
  G12 *next = nullptr;
};
G12 g12;

// Default construction leaves no member active: reading one is not a
// constant expression.
struct CNT {
  int v;
  constexpr CNT() : v(1) {}
  constexpr ~CNT() {}
};
union R { CNT c; };
static_assert(TRIVIAL(R));
constexpr int read() {
  R r;
  return r.c.v; // cxx26-note {{read of member 'c' of union with no active member}}
}
static_assert(read() == 1); // cxx26-error {{static assertion expression is not an integral constant expression}} \
                            // cxx26-note {{in call to 'read()'}}

// Assigning to a member makes it active.
union R2 { NT s; int k; };
constexpr int assign() {
  R2 r;
  r.k = 42;
  return r.k;
}
static_assert(assign() == 42);
#endif
