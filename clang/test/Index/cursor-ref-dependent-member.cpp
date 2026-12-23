// Check that clang_getCursorReferenced() resolves a reference to a member of a
// dependent type to the member of the primary template, and that
// clang_getCursorSpelling() and clang_getCursorLocation() give the member's
// name and its location whether or not the reference is resolved. Targets
// that delay template parsing by default wouldn't parse the bodies here.

// RUN: c-index-test -test-load-source local %s -fno-delayed-template-parsing | FileCheck %s

template <typename T>
class A {
public:
  int size() const { return 1; }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:7: CXXMethod=size:[[SIZE:[0-9]+:7]] (Definition)
// RUN: c-index-test -file-refs-at=%s:%(line-2):7 %s -fno-delayed-template-parsing | FileCheck %s --check-prefix=REFS
// REFS:      CXXMethod=size:[[REFSIZE:[0-9]+:7]] (Definition) (const){{$}}
// REFS-NEXT: CXXMethod=size:[[REFSIZE]] (Definition) (const) =[[[@LINE-4]]:7 - [[@LINE-4]]:11]
  int field;
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:7: FieldDecl=field:[[FIELD:[0-9]+:7]] (Definition)
  void ov(int);
  void ov(float);
  int operator[](int) const;
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:7: CXXMethod=operator[]:[[SUBSCRIPT:[0-9]+:7]] (const)
};

template <typename T> int operator+(const A<T> &, int);

template <typename T>
class B : public A<T> {
public:
  int f1() const { return this->size(); }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:27: CallExpr=size:[[SIZE]] Extent=[[[@LINE-1]]:27 - [[@LINE-1]]:39]
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-2]]:33: MemberRefExpr=size:[[SIZE]] Extent=[[[@LINE-2]]:27 - [[@LINE-2]]:37]
// REFS-NEXT: MemberRefExpr=size:[[REFSIZE]] =[[[@LINE-3]]:33 - [[@LINE-3]]:37]
  int f2() const { return this->field; }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:33: MemberRefExpr=field:[[FIELD]] Extent=[[[@LINE-1]]:27 - [[@LINE-1]]:38]

  // An overloaded member can't be resolved to a single declaration.
  void f3() { this->ov(1); }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:15: CallExpr=ov Extent=[[[@LINE-1]]:15 - [[@LINE-1]]:26]
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-2]]:21: MemberRefExpr=ov Extent=[[[@LINE-2]]:15 - [[@LINE-2]]:23]

  // HeuristicResolver only considers static members for a qualified dependent
  // name, so 'A<T>::size()' isn't resolved yet.
  int f4() const { return A<T>::size(); }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:27: CallExpr=size Extent=[[[@LINE-1]]:27 - [[@LINE-1]]:39]
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-2]]:33: DeclRefExpr=size Extent=[[[@LINE-2]]:27 - [[@LINE-2]]:37]

  int f5() const { return this->operator[](0); }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:27: CallExpr=operator[]:[[SUBSCRIPT]] Extent=[[[@LINE-1]]:27 - [[@LINE-1]]:46]
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-2]]:33: MemberRefExpr=operator[]:[[SUBSCRIPT]] Extent=[[[@LINE-2]]:27 - [[@LINE-2]]:43]

  // A dependent operator call isn't resolved, since other candidates may be
  // found at instantiation.
  int f6() const { return *this + 1; }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:27: CallExpr= Extent=[[[@LINE-1]]:27 - [[@LINE-1]]:36]
};

// Only dependent member names are resolved. A call's callee is looked through
// as for non-dependent calls, so 'm.make()()' refers to 'make', not to the
// class it returns. A dependent call found by ADL isn't resolved, since other
// candidates may be found at instantiation.
template <typename T> struct Functor { void operator()(); };
template <typename T> struct Maker { Functor<T> make(); };
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:49: CXXMethod=make:[[MAKE:[0-9]+:49]]
void g(int);
template <typename T> void h1(Maker<T> m) { m.make()(); }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:45: CallExpr=make:[[MAKE]] Extent=[[[@LINE-1]]:45 - [[@LINE-1]]:55]
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-2]]:45: CallExpr=make:[[MAKE]] Extent=[[[@LINE-2]]:45 - [[@LINE-2]]:53]
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-3]]:47: MemberRefExpr=make:[[MAKE]] Extent=[[[@LINE-3]]:45 - [[@LINE-3]]:51]
template <typename T> void h2(T t) { g(t); }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:38: CallExpr= Extent=[[[@LINE-1]]:38 - [[@LINE-1]]:42]

// The subclasses of CallExpr in a template still refer to what their callees
// refer to.
struct S {
  int get() const;
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:7: CXXMethod=get:[[GET:[0-9]+:7]] (const)
  S operator+(S) const;
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:5: CXXMethod=operator+:[[PLUS:[0-9]+:5]] (const)
};
S operator""_s(unsigned long long);
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:3: FunctionDecl=operator""_s:[[UDL:[0-9]+:3]]
template <typename T> int k1(S s) { return s.get(); }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:44: CallExpr=get:[[GET]] Extent=[[[@LINE-1]]:44 - [[@LINE-1]]:51]
template <typename T> S k2(S s) { return s + s; }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:42: CallExpr=operator+:[[PLUS]] Extent=[[[@LINE-1]]:42 - [[@LINE-1]]:47]
template <typename T> S k3() { return 1_s; }
// CHECK: cursor-ref-dependent-member.cpp:[[@LINE-1]]:39: CallExpr=operator""_s:[[UDL]] Extent=[[[@LINE-1]]:39 - [[@LINE-1]]:42]
