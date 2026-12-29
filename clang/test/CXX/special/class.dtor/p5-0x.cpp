// RUN: %clang_cc1 -verify=expected,cxx11-23 -std=c++11 %s -Wno-defaulted-function-deleted -triple x86_64-linux-gnu
// RUN: %clang_cc1 -verify=expected,since-cxx26 -std=c++26 %s -Wno-defaulted-function-deleted -triple x86_64-linux-gnu

struct NonTrivDtor {
  ~NonTrivDtor();
};
struct DeletedDtor {
  ~DeletedDtor() = delete; // expected-note 4 {{deleted here}} cxx11-23-note {{deleted here}}
};
class InaccessibleDtor {
  ~InaccessibleDtor() = default;
};

// A defaulted destructor for a class X is defined as deleted if:

// -- X is a union-like class that has a variant member with a non-trivial
// destructor.
// (C++26, CWG3189: -- X has a variant member S of class type M (or array
// thereof) where M has a deleted, inaccessible, or non-trivial destructor, and
// either S has a default member initializer or X has a user-provided
// constructor.)
union A1 {
  A1(); // since-cxx26-note {{user-provided constructor declared here}}
  NonTrivDtor n; // cxx11-23-note {{destructor of 'A1' is implicitly deleted because variant field 'n' has a non-trivial destructor}} \
                 // since-cxx26-note {{destructor of 'A1' is implicitly deleted because variant member 'n' has a non-trivial destructor and 'A1' has a user-provided constructor}}
};
A1 a1; // expected-error {{deleted function}}
struct A2 {
  A2(); // since-cxx26-note {{user-provided constructor declared here}}
  union {
    NonTrivDtor n; // cxx11-23-note {{because variant field 'n' has a non-trivial destructor}} \
                   // since-cxx26-note {{destructor of 'A2' is implicitly deleted because variant member 'n' has a non-trivial destructor and 'A2' has a user-provided constructor}}
  };
};
A2 a2; // expected-error {{deleted function}}
union A3 {
  A3(); // since-cxx26-note {{user-provided constructor declared here}}
  NonTrivDtor n[3]; // cxx11-23-note {{because variant field 'n' has a non-trivial destructor}} \
                    // since-cxx26-note {{because variant member 'n' has a non-trivial destructor and 'A3' has a user-provided constructor}}
};
A3 a3; // expected-error {{deleted function}}
struct A4 {
  A4(); // since-cxx26-note {{user-provided constructor declared here}}
  union {
    NonTrivDtor n[3]; // cxx11-23-note {{because variant field 'n' has a non-trivial destructor}} \
                      // since-cxx26-note {{because variant member 'n' has a non-trivial destructor and 'A4' has a user-provided constructor}}
  };
};
A4 a4; // expected-error {{deleted function}}
#if __cplusplus > 202302L
// Without a user-provided constructor (or a default member initializer), a
// variant member's non-trivial destructor no longer deletes X's.
union A5 { NonTrivDtor n; };
A5 a5;
struct A6 { union { NonTrivDtor n[3]; }; };
A6 a6;
#endif

// -- any of the non-static data members has class type M (or array thereof) and
// M has a deleted or inaccessible destructor.
struct B1 {
  B1();
  DeletedDtor a; // expected-note {{because field 'a' has a deleted destructor}}
};
B1 b1; // expected-error {{deleted function}}
struct B2 {
  B2();
  InaccessibleDtor a; // expected-note {{because field 'a' has an inaccessible destructor}}
};
B2 b2; // expected-error {{deleted function}}
struct B3 {
  B3();
  DeletedDtor a[4]; // expected-note {{because field 'a' has a deleted destructor}}
};
B3 b3; // expected-error {{deleted function}}
struct B4 {
  B4();
  InaccessibleDtor a[4]; // expected-note {{because field 'a' has an inaccessible destructor}}
};
B4 b4; // expected-error {{deleted function}}
union B5 {
  B5(); // since-cxx26-note {{user-provided constructor declared here}}
  union { // cxx11-23-note-re {{because field 'B5::(anonymous union at {{.+}})' has a deleted destructor}}
    DeletedDtor a; // cxx11-23-note {{because field 'a' has a deleted destructor}} \
                   // since-cxx26-note {{destructor of 'B5' is implicitly deleted because variant member 'a' has a deleted destructor and 'B5' has a user-provided constructor}}
  };
};
B5 b5; // expected-error {{deleted function}}
union B6 {
  B6(); // since-cxx26-note {{user-provided constructor declared here}}
  union { // cxx11-23-note-re {{because field 'B6::(anonymous union at {{.+}})' has a deleted destructor}}
    InaccessibleDtor a; // cxx11-23-note {{because field 'a' has an inaccessible destructor}} \
                        // since-cxx26-note {{destructor of 'B6' is implicitly deleted because variant member 'a' has an inaccessible destructor and 'B6' has a user-provided constructor}}
  };
};
B6 b6; // expected-error {{deleted function}}

// -- any direct or virtual base class has a deleted or inaccessible destructor.
struct C1 : DeletedDtor { C1(); } c1; // expected-error {{deleted function}} expected-note {{base class 'DeletedDtor' has a deleted destructor}}
struct C2 : InaccessibleDtor { C2(); } c2; // expected-error {{deleted function}} expected-note {{base class 'InaccessibleDtor' has an inaccessible destructor}}
struct C3 : virtual DeletedDtor { C3(); } c3; // expected-error {{deleted function}} expected-note {{base class 'DeletedDtor' has a deleted destructor}}
struct C4 : virtual InaccessibleDtor { C4(); } c4; // expected-error {{deleted function}} expected-note {{base class 'InaccessibleDtor' has an inaccessible destructor}}

// -- for a virtual destructor, lookup of the non-array deallocation function
// results in an ambiguity or a function that is deleted or inaccessible.
class D1 {
  void operator delete(void*); // expected-note {{here}}
public:
  virtual ~D1() = default; // expected-note 2{{here}}
} d1; // ok
struct D2 : D1 { // expected-note 2{{virtual destructor requires an unambiguous, accessible 'operator delete'}} \
                 // expected-error {{deleted function '~D2' cannot override a non-deleted}}
  // implicitly-virtual destructor
} d2; // expected-error {{deleted function}}
struct D3 { // expected-note {{virtual destructor requires an unambiguous, accessible 'operator delete'}}
  virtual ~D3() = default; // expected-note {{explicitly defaulted function was implicitly deleted here}}
  void operator delete(void*, double = 0.0);
  void operator delete(void*, char = 0);
} d3; // expected-error {{deleted function}}
struct D4 { // expected-note {{virtual destructor requires an unambiguous, accessible 'operator delete'}}
  virtual ~D4() = default; // expected-note {{implicitly deleted here}}
  void operator delete(void*) = delete;
} d4; // expected-error {{deleted function}}
struct D5 : D1 {
  ~D5(); // ok (but not definable)
} d5;
D5::~D5() {} // expected-error {{'operator delete' is a private member of 'D1'}}
struct D6 : D1 {
  ~D6() = delete; // expected-error {{deleted function '~D6' cannot override a non-deleted}}
};
