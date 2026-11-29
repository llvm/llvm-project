// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fsyntax-only -verify %s -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -triple x86_64-windows-msvc -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-windows-msvc -std=c++20 -fsyntax-only -verify %s -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++17 -fsyntax-only -verify %s

// __builtin_is_pointer_interconvertible_with_class(m) and
// __builtin_is_corresponding_member(m1, m2), as GCC spells them, implement
// std::is_pointer_interconvertible_with_class and std::is_corresponding_member
// ([meta.member]). The class each trait checks is the class of the pointer to
// member's type.

static_assert(__has_builtin(__builtin_is_pointer_interconvertible_with_class));
static_assert(__has_builtin(__builtin_is_corresponding_member));
static_assert(__has_constexpr_builtin(__builtin_is_pointer_interconvertible_with_class));
static_assert(__has_constexpr_builtin(__builtin_is_corresponding_member));

#define IC(m) __builtin_is_pointer_interconvertible_with_class(m)
#define CM(m1, m2) __builtin_is_corresponding_member(m1, m2)

#if __has_cpp_attribute(no_unique_address)
#define NO_UNIQUE_ADDRESS [[no_unique_address]]
#else
#define NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#endif

struct A { int x; int y; };
struct B { int p; int q; };
union V { int a; float b; };
struct Base { int b0; int b1; };
struct D : Base {};
struct NSL { int x; private: int y; };
struct NSL2 { int x; private: int y; };
struct E {};
struct DE : E { int x; };
struct Mf { int x; void f(); };
struct C1 { const int x; volatile int y; };
struct C2 { int x; int y; };
struct Arr { int a[2]; int b; };
struct Arr2 { int a[2]; int c; };
struct Arr3 { int a[3]; int c; };

// Pointer-interconvertibility ([basic.compound]): a standard-layout struct and
// its first member, a union and each of its members.
static_assert(IC(&A::x));
static_assert(!IC(&A::y));
static_assert(IC(&V::a));
static_assert(IC(&V::b));
static_assert(IC(&C1::x));
static_assert(!IC(&C1::y));
static_assert(IC(&Arr::a));
static_assert(!IC(&NSL::x));                  // not standard-layout
static_assert(!IC(&Mf::f));                   // not a data member
static_assert(!IC(static_cast<int A::*>(nullptr)));

// Members in a base class: the class is the one in the pointer's type.
static_assert(IC(&D::b0));                    // int Base::*
static_assert(IC(static_cast<int D::*>(&D::b0)));
static_assert(!IC(static_cast<int D::*>(&D::b1)));
static_assert(IC(&DE::x));                    // empty base
static_assert(!IC(static_cast<int E::*>(&DE::x))); // a member of DE, not of E

// A union that is not standard-layout. GCC accepts this; [meta.member] does
// not.
struct Virt { virtual void f(); };
union NU { int a; Virt v; };
static_assert(!IC(&NU::a));

// An unnamed bit-field is not a member, but as GCC does, treat it as the first
// member.
struct UB { int : 4; int x; };
struct UB0 { int : 0; int x; };
static_assert(!IC(&UB::x));
static_assert(!IC(&UB0::x));

struct NE { NO_UNIQUE_ADDRESS E e; int x; };
static_assert(!IC(&NE::x));

// Members of anonymous structs and unions: pointer-interconvertibility is
// transitive.
struct U { union { int a; float b; }; int c; };
struct U2 { union { int a; float b; }; };
union UU { union { int a; float b; }; int c; };
struct Anon { struct { int a; int b; }; int c; };
struct Nest { struct { struct { int a; }; int b; }; };
struct S2 { int c; struct { int a; }; };
union P1 { struct { int a; int b; }; };
struct P2 { struct { union { int a; float f; }; int b; }; };
struct Q4 { union { struct { int a; int b; }; float f; }; };
struct Q7 { struct { union { int a; float b; }; }; };
static_assert(IC(&U::a));
static_assert(IC(&U::b));
static_assert(!IC(&U::c));
static_assert(IC(&U2::b));
static_assert(IC(&UU::a));
static_assert(IC(&UU::c));
static_assert(IC(&Anon::a));
static_assert(!IC(&Anon::b));
static_assert(!IC(&Anon::c));
static_assert(IC(&Nest::a));
static_assert(!IC(&Nest::b));
static_assert(!IC(&S2::a));
static_assert(IC(&P1::a));
static_assert(!IC(&P1::b));
static_assert(IC(&P2::a));
static_assert(IC(&P2::f));
static_assert(IC(&Q4::a));
static_assert(!IC(&Q4::b));
static_assert(IC(&Q7::b));

// Corresponding members of the common initial sequence ([class.mem.general]).
struct Bf { int a : 3; int b; };
struct Bf2 { int a : 3; int c; };
struct Bf3 { int a : 4; int c; };
struct L1 { int a; char b; double c; };
struct L2 { int x; char y; float z; };
static_assert(CM(&A::x, &B::p));
static_assert(CM(&A::y, &B::q));
static_assert(!CM(&A::x, &B::q));
static_assert(!CM(&A::x, &A::y));
static_assert(CM(&A::y, &A::y));
static_assert(CM(&Bf::b, &Bf2::c));
static_assert(!CM(&Bf::b, &Bf3::c));
static_assert(CM(&L1::b, &L2::y));
static_assert(!CM(&L1::c, &L2::z));
static_assert(CM(&C1::x, &C2::x));
static_assert(CM(&C1::y, &C2::y));
static_assert(CM(&Arr::b, &Arr2::c));
static_assert(!CM(&Arr::b, &Arr3::c));
static_assert(!CM(&NSL::x, &NSL::x));         // not standard-layout
static_assert(!CM(&NSL::x, &NSL2::x));
static_assert(!CM(&V::a, &V::a));             // unions have no common initial sequence
static_assert(!CM(&V::a, &A::x));
static_assert(!CM(&Mf::f, &Mf::f));
static_assert(!CM(static_cast<int A::*>(nullptr), &B::p));
static_assert(CM(&D::b1, &A::y));
static_assert(CM(static_cast<int D::*>(&D::b1), &A::y));
static_assert(CM(&A::x, static_cast<int D::*>(&D::b0)));

// Unnamed bit-fields are part of the common initial sequence.
struct UB1 { int a; int : 3; int b; };
struct UB2 { int a; int : 3; int b; };
struct UB3 { int a; int : 4; int b; };
struct UB4 { int a; int b; };
static_assert(CM(&UB1::b, &UB2::b));
static_assert(!CM(&UB1::b, &UB3::b));
static_assert(!CM(&UB1::b, &UB4::b));

enum E1 : int {}; enum E2 : int {}; enum E3 : unsigned {};
struct En1 { E1 e; int z; };
struct En2 { E2 e; int z; };
struct En3 { E3 e; int z; };
struct En4 { int e; int z; };
static_assert(CM(&En1::e, &En2::e));
static_assert(CM(&En1::z, &En2::z));
static_assert(!CM(&En1::z, &En3::z));
static_assert(!CM(&En1::z, &En4::z));

struct X1 { int i; };
struct X2 { int i; };
struct H1 { X1 m; int n; };
struct H2 { X2 m; int n; };
static_assert(CM(&H1::m, &H2::m));
static_assert(CM(&H1::n, &H2::n));

// Corresponding entities have the same alignment (C++23 [class.mem.general]).
struct AL1 { int a; alignas(8) int b; int c; };
struct AL2 { int a; int b; int c; };
static_assert(CM(&AL1::a, &AL2::a));
static_assert(!CM(&AL1::b, &AL2::b));
static_assert(!CM(&AL1::c, &AL2::c));

// Both or neither have [[no_unique_address]].
struct NU1 { int a; NO_UNIQUE_ADDRESS E e; int b; };
struct NU2 { int a; NO_UNIQUE_ADDRESS E e; int b; };
struct NU3 { int a; E e; int b; };
static_assert(CM(&NU1::b, &NU2::b));
static_assert(CM(&NU1::a, &NU3::a));
static_assert(!CM(&NU1::b, &NU3::b));

struct Emp1 : E { int a; int b; };
struct Emp2 { int a; int b; };
static_assert(IC(&Emp1::a));
static_assert(CM(&Emp1::b, &Emp2::b));

// Several empty bases. (In the Microsoft ABI, x is not at offset 0.)
struct EB {};
struct Emp3 : E, EB { int x; };
static_assert(IC(&Emp3::x));

// The same alignment requirement, and the same offsets: #pragma pack and
// over-aligned typedefs change the layout without changing the types.
struct AL3 { int a; alignas(int) int b; };
static_assert(CM(&AL3::b, &AL2::b));
#pragma pack(push, 1)
struct Pk { char c; int i; };
#pragma pack(pop)
struct Up { char c; int i; };
static_assert(CM(&Pk::c, &Up::c));
static_assert(!CM(&Pk::i, &Up::i));
typedef int __attribute__((aligned(8))) Int8;
struct T8 { char c; Int8 i; };
struct T4 { char c; int i; };
static_assert(CM(&T8::c, &T4::c));
static_assert(!CM(&T8::i, &T4::i));

// As in GCC, members of anonymous structs at the same position correspond if
// they are in the common initial sequence of those structs.
struct Anon2 { struct { int a; int b; }; int c; };
struct Anon3 { struct { int a; float b; }; int c; };
struct P6 { int x; struct { int a; int b; }; };
struct P7 { int x; struct { int a; int b; }; };
struct Deep1 { int a; struct { int b; struct { int c; int d; }; }; };
struct Deep2 { int a; struct { int b; struct { int c; int d; }; }; };
struct Deep3 { int a; struct { int b; struct { int c; float d; }; }; };
static_assert(CM(&Anon::a, &Anon2::a));
static_assert(CM(&Anon::b, &Anon2::b));
static_assert(CM(&Anon::c, &Anon2::c));
static_assert(CM(&Anon::a, &Anon3::a));
static_assert(!CM(&Anon::b, &Anon3::b));
static_assert(!CM(&Anon::c, &Anon3::c));
static_assert(CM(&P6::a, &P7::a));
static_assert(CM(&P6::b, &P7::b));
static_assert(CM(&Deep1::d, &Deep2::d));
static_assert(CM(&Deep1::c, &Deep3::c));
static_assert(!CM(&Deep1::d, &Deep3::d));
static_assert(!CM(&Anon::a, &Anon::c));

// Members of anonymous unions have no defined correspondence (GCC rejects
// these); an anonymous union as a whole can be part of the sequence.
struct P4 { int x; union { int a; float f; }; };
struct P5 { int x; union { int a; float f; }; };
struct P8 { union { int a; float f; }; int y; };
struct P9 { union { int a; float f; }; int y; };
static_assert(!CM(&P4::a, &P5::a));
static_assert(!CM(&P8::a, &P8::a));
static_assert(CM(&P8::y, &P9::y));

// The shape of the standard library's function templates.
template <class S, class M>
constexpr bool is_pointer_interconvertible_with_class(M S::*m) noexcept {
  return __builtin_is_pointer_interconvertible_with_class(m);
}
template <class S1, class S2, class M1, class M2>
constexpr bool is_corresponding_member(M1 S1::*m1, M2 S2::*m2) noexcept {
  return __builtin_is_corresponding_member(m1, m2);
}
static_assert(is_pointer_interconvertible_with_class(&A::x));
static_assert(!is_pointer_interconvertible_with_class(&A::y));
static_assert(is_pointer_interconvertible_with_class<D, int>(&D::b0));
static_assert(!is_pointer_interconvertible_with_class<D, int>(&D::b1));
static_assert(is_pointer_interconvertible_with_class<A, const int>(&A::x));
static_assert(is_corresponding_member(&A::y, &B::q));
static_assert(!is_corresponding_member(&A::y, &B::p));
static_assert(is_corresponding_member<D, A, int, int>(&D::b1, &A::y));

// A template parameter.
template <int A::*P> constexpr bool icParam() { return IC(P); }
template <int A::*P, int B::*Q> constexpr bool cmParam() { return CM(P, Q); }
static_assert(icParam<&A::x>());
static_assert(!icParam<&A::y>());
static_assert(cmParam<&A::y, &B::q>());
static_assert(!cmParam<&A::y, &B::p>());

// Pointers that are not constants are allowed; they are compared at run time.
bool runtime(int A::*m1, int B::*m2) {
  return IC(m1) && CM(m1, m2);
}
int A::*Mutable = &A::x; // expected-note {{declared here}}
static_assert(IC(Mutable)); // expected-error {{static assertion expression is not an integral constant expression}} \
                            // expected-note {{read of non-constexpr variable 'Mutable' is not allowed in a constant expression}}

struct Incomplete; // expected-note 2 {{forward declaration of 'Incomplete'}}
template <class T> struct Template { T t; };
static_assert(IC(&Template<int>::t));

void errors(int *p, int Incomplete::*ip) {
  (void)IC(p); // expected-error {{argument to '__builtin_is_pointer_interconvertible_with_class' must be a pointer to member, not 'int *'}}
  (void)CM(&A::x, 0); // expected-error {{argument to '__builtin_is_corresponding_member' must be a pointer to member, not 'int'}}
  (void)__builtin_is_pointer_interconvertible_with_class(&A::x, &A::y); // expected-error {{too many arguments to function call, expected 1, have 2}}
  (void)__builtin_is_corresponding_member(&A::x); // expected-error {{too few arguments to function call, expected 2, have 1}}
  (void)IC(ip); // expected-error {{incomplete type 'Incomplete' where a complete type is required}}
  (void)CM(&A::x, ip); // expected-error {{incomplete type 'Incomplete' where a complete type is required}}
}

template <class T> bool dependent(T m) {
  return __builtin_is_pointer_interconvertible_with_class(m); // expected-error {{argument to '__builtin_is_pointer_interconvertible_with_class' must be a pointer to member, not 'int'}}
}
template bool dependent(int A::*);
template bool dependent(int); // expected-note {{in instantiation of function template specialization 'dependent<int>' requested here}}

// An invalid class.
struct Invalid { int x; Undeclared y; }; // expected-error {{unknown type name 'Undeclared'}}
static_assert(!IC(&Invalid::x));
static_assert(!CM(&Invalid::x, &Invalid::x));
