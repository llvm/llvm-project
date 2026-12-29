// RUN: %clang_cc1 -fcxx-exceptions -std=c++20 -verify=both,expected %s -DNEW_INTERP -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -fcxx-exceptions -std=c++20 -verify=both,ref      %s


int x;
static_assert(++x, "test"); // both-error {{not an integral constant expression}} \
                            // both-note {{cannot modify an object that is visible outside that expression}}

void test_alignas_operand() {
  alignas(8) char dummy;
  static_assert(__alignof(dummy) == 8);
}

constexpr int getMinus5() {
  int a = 10;
  a = -5;
  int *p = &a;
  return *p;
}
static_assert(getMinus5() == -5, "");

constexpr int assign() {
  int m = 10;
  int k = 12;

  m = (k = 20);

  return m;
}
static_assert(assign() == 20, "");


constexpr int pointerAssign() {
  int m = 10;
  int *p = &m;

  *p = 12; // modifies m

  return m;
}
static_assert(pointerAssign() == 12, "");

constexpr int pointerDeref() {
  int m = 12;
  int *p = &m;

  return *p;
}
static_assert(pointerDeref() == 12, "");

constexpr int pointerAssign2() {
  int m = 10;
  int *p = &m;
  int **pp = &p;

  **pp = 12;

  int v = **pp;

  return v;
}
static_assert(pointerAssign2() == 12, "");

constexpr int unInitLocal() {
  int a; // both-note {{declared here}}
  return a; // both-note {{read of uninitialized object}}
}
static_assert(unInitLocal() == 0, ""); // both-error {{not an integral constant expression}} \
                                       // both-note {{in call to 'unInitLocal()'}}

constexpr int initializedLocal() {
  int a;
  a = 20;
  return a;
}
static_assert(initializedLocal() == 20);

constexpr int initializedLocal2() {
  int a[2]; // both-note {{declared here}}
  return *a; // both-note {{read of uninitialized object is not allowed in a constant expression}}
}
static_assert(initializedLocal2() == 20); // both-error {{not an integral constant expression}} \
                                          // both-note {{in call to}}


struct Int { int a; };
constexpr int initializedLocal3() {
  Int i; // both-note {{declared here}}
  return i.a; // both-note {{read of uninitialized object is not allowed in a constant expression}}
}
static_assert(initializedLocal3() == 20); // both-error {{not an integral constant expression}} \
                                          // both-note {{in call to}}



constexpr int inc(int a) { return a + 1; }
constexpr int f() {
    int i; // both-note {{declared here}}
    return inc(i); // both-note {{read of uninitialized object is not allowed in a constant expression}}
}
static_assert(f()); // both-error {{not an integral constant expression}} \
                    // both-note {{in call to 'f()'}}

/// Distinct literals have distinct addresses.
/// see https://github.com/llvm/llvm-project/issues/58754
constexpr auto foo(const char *p) { return p; }
constexpr auto p1 = "test1";
constexpr auto p2 = "test2";

constexpr bool b1 = foo(p1) == foo(p1);
static_assert(b1);

constexpr bool b2 = foo(p1) == foo(p2);
static_assert(!b2);

constexpr auto name1() { return "name1"; }
constexpr auto name2() { return "name2"; }

constexpr auto b3 = name1() == name1(); // both-error {{must be initialized by a constant expression}} \
                                        // both-note {{comparison of addresses of potentially overlapping literals}}
constexpr auto b4 = name1() == name2();
static_assert(!b4);

constexpr auto bar(const char *p) { return p + __builtin_strlen(p); }
constexpr auto b5 = bar(p1) == p1;
static_assert(!b5);
constexpr auto b6 = bar(p1) == ""; // both-error {{must be initialized by a constant expression}} \
                                   // both-note {{comparison of addresses of potentially overlapping literals}}
constexpr auto b7 = bar(p1) + 1 == ""; // both-error {{must be initialized by a constant expression}} \
                                       // both-note {{comparison against pointer '&"test1"[6]' that points past the end of a complete object has unspecified value}}

namespace UninitializedFields {
  class A {
  public:
    int a; // both-note 4{{subobject declared here}}
    constexpr A() {}
  };
  constexpr A a; // both-error {{must be initialized by a constant expression}} \
                 // both-note {{subobject 'a' is not initialized}}
  constexpr A aarr[2]; // both-error {{must be initialized by a constant expression}} \
                       // both-note {{subobject 'a' is not initialized}}
  class F {
    public:
      int f; // both-note 3{{subobject declared here}}

      constexpr F() {}
      constexpr F(bool b) {
        if (b)
          f = 42;
      }
  };

  constexpr F foo[2] = {true}; // both-error {{must be initialized by a constant expression}} \
                               // both-note {{subobject 'f' is not initialized}}
  constexpr F foo2[3] = {true, false, true}; // both-error {{must be initialized by a constant expression}} \
                                             // both-note {{subobject 'f' is not initialized}}
  constexpr F foo3[3] = {true, true, F()}; // both-error {{must be initialized by a constant expression}} \
                                           // both-note {{subobject 'f' is not initialized}}



  class Base {
  public:
    bool b;
    int a; // both-note {{subobject declared here}}
    constexpr Base() : b(true) {}
  };

  class Derived : public Base {
  public:
    constexpr Derived() : Base() {}   };

  constexpr Derived D; // both-error {{must be initialized by a constant expression}} \
                       // both-note {{subobject 'a' is not initialized}}

  class C2 {
  public:
    A a;
    constexpr C2() {}   };
  constexpr C2 c2; // both-error {{must be initialized by a constant expression}} \
                   // both-note {{subobject 'a' is not initialized}}

  class C3 {
  public:
    A a[2];
    constexpr C3() {}
  };
  constexpr C3 c3; // both-error {{must be initialized by a constant expression}} \
                   // both-note {{subobject 'a' is not initialized}}

  class C4 {
  public:
    bool B[2][3]; // both-note {{subobject declared here}}
    constexpr C4(){}
  };
  constexpr C4 c4; // both-error {{must be initialized by a constant expression}} \
                   // both-note {{subobject 'B' is not initialized}}
};

namespace ConstThis {
  class Foo {
    const int T = 12; // both-note {{declared const here}}
    int a;
  public:
    constexpr Foo() {
      this->a = 10;
      T = 13; // both-error {{cannot assign to non-static data member 'T' with const-qualified type}}
    }
  };
  constexpr Foo F; // both-error {{must be initialized by a constant expression}}


  class FooDtor {
    int a;
  public:
    constexpr FooDtor() {
      this->a = 10;
    }
    constexpr ~FooDtor() {
      this->a = 12;
    }
  };

  constexpr int foo() {
    const FooDtor f;
    return 0;
  }
  static_assert(foo() == 0);

  template <bool Good>
  struct ctor_test {
    int a = 0;

    constexpr ctor_test() {
      if (Good)
        a = 10;
      int local = 100 / a; // both-note {{division by zero}}
    }
  };

  template <bool Good>
  struct dtor_test {
    int a = 0;

    constexpr dtor_test() = default;
    constexpr ~dtor_test() {
      if (Good)
        a = 10;
      int local = 100 / a; // both-note {{division by zero}}
    }
  };

  constexpr ctor_test<true> good_ctor;
  constexpr dtor_test<true> good_dtor;

  constexpr ctor_test<false> bad_ctor; // both-error {{must be initialized by a constant expression}} \
                                       // both-note {{in call to}}
  constexpr dtor_test<false> bad_dtor; // both-error {{must have constant destruction}} \
                                       // both-note {{in call to}}
};

namespace BaseInit {
  struct Base {
    int a;
  };

  struct Intermediate : Base {
    int b;
  };

  struct Final : Intermediate {
    int c;

    constexpr Final(int a, int b, int c) : c(c) {}
  };

  static_assert(Final{1, 2, 3}.c == 3, ""); // OK
  static_assert(Final{1, 2, 3}.a == 0, ""); // both-error {{not an integral constant expression}} \
                                            // both-note {{read of uninitialized object}} \
                                            // both-note {{temporary created here}}


  struct Mixin  {
    int b;

    constexpr Mixin() = default;
    constexpr Mixin(int b) : b(b) {}
  };

  struct Final2 : Base, Mixin {
    int c;

    constexpr Final2(int a, int b, int c) : Mixin(b), c(c) {}
    constexpr Final2(int a, int b, int c, bool) : c(c) {}
  };

  static_assert(Final2{1, 2, 3}.c == 3, ""); // OK
  static_assert(Final2{1, 2, 3}.b == 2, ""); // OK
  static_assert(Final2{1, 2, 3}.a == 0, ""); // both-error {{not an integral constant expression}} \
                                             // both-note {{read of uninitialized object}} \
                                             // both-note {{temporary created here}}


  struct Mixin3  {
    int b;
  };

  struct Final3 : Base, Mixin3 {
    int c;

    constexpr Final3(int a, int b, int c) : c(c) { this->b = b; }
    constexpr Final3(int a, int b, int c, bool) : c(c) {}
  };

  static_assert(Final3{1, 2, 3}.c == 3, ""); // OK
  static_assert(Final3{1, 2, 3}.b == 2, ""); // OK
  static_assert(Final3{1, 2, 3}.a == 0, ""); // both-error {{not an integral constant expression}} \
                                             // both-note {{read of uninitialized object}} \
                                             // both-note {{temporary created here}}
};

namespace Destructors {

  class Inc final {
  public:
    int &I;
    constexpr Inc(int &I) : I(I) {}
    constexpr ~Inc() {
      I++;
    }
  };

  class Dec final {
  public:
    int &I;
    constexpr Dec(int &I) : I(I) {}
    constexpr ~Dec() {
      I--;
    }
  };



  constexpr int m() {
    int i = 0;
    {
      Inc f1(i);
      Inc f2(i);
      Inc f3(i);
    }
    return i;
  }
  static_assert(m() == 3, "");


  constexpr int C() {
    int i = 0;

    while (i < 10) {
      Inc inc(i);
      continue;
      Dec dec(i);
    }
    return i;
  }
  static_assert(C() == 10, "");


  constexpr int D() {
    int i = 0;

    {
      Inc i1(i);
      {
        Inc i2(i);
        return i;
      }
    }

    return i;
  }
  static_assert(D() == 0, "");

  constexpr int E() {
    int i = 0;

    for(;;) {
      Inc i1(i);
      break;
    }
    return i;
  }
  static_assert(E() == 1, "");

  constexpr int ManualDtor() {
    int i = 0;
    {
      Inc I(i); // both-note {{destroying object 'I' whose lifetime has already ended}}
      I.~Inc();
    }
    return i;
  }
  static_assert(ManualDtor() == 1, ""); // both-error {{not an integral constant expression}} \
                                        // both-note {{in call to 'ManualDtor()'}}

  constexpr void doInc(int &i) {
    Inc I(i);
    return;
  }
  constexpr int testInc() {
    int i = 0;
    doInc(i);
    return i;
  }
  static_assert(testInc() == 1, "");
  constexpr void doInc2(int &i) {
    Inc I(i);
    // No return statement.
  }
   constexpr int testInc2() {
    int i = 0;
    doInc2(i);
    return i;
  }
  static_assert(testInc2() == 1, "");


  namespace DtorOrder {
    class A {
      public:
      int &I;
      constexpr A(int &I) : I(I) {}
      constexpr ~A() {
        I = 1337;
      }
    };

    class B : public A {
      public:
      constexpr B(int &I) : A(I) {}
      constexpr ~B() {
        I = 42;
      }
    };

    constexpr int foo() {
      int i = 0;
      {
        B b(i);
      }
      return i;
    }

    static_assert(foo() == 1337);
  }

  class FieldDtor1 {
  public:
    Inc I1;
    Inc I2;
    constexpr FieldDtor1(int &I) : I1(I), I2(I){}
  };

  constexpr int foo2() {
    int i = 0;
    {
      FieldDtor1 FD1(i);
    }
    return i;
  }

  static_assert(foo2() == 2);

  class FieldDtor2 {
  public:
    Inc Incs[3];
    constexpr FieldDtor2(int &I)  : Incs{Inc(I), Inc(I), Inc(I)} {}
  };

  constexpr int foo3() {
    int i = 0;
    {
      FieldDtor2 FD2(i);
    }
    return i;
  }

  static_assert(foo3() == 3);

  struct ArrD {
    int index;
    int *arr;
    int &p;
    constexpr ~ArrD() {
      arr[p] = index;
      ++p;
    }
  };
  constexpr bool ArrayOrder() {
    int order[3] = {0, 0, 0};
    int p = 0;
    {
      ArrD ds[3] = {
        {1, order, p},
        {2, order, p},
        {3, order, p},
      };
      // ds will be destroyed.
    }
    return order[0] == 3 && order[1] == 2 && order[2] == 1;
  }
  static_assert(ArrayOrder());


  // Static members aren't destroyed.
  class Dec2 {
  public:
    int A = 0;
    constexpr ~Dec2() {
      A++;
    }
  };
  class Foo {
  public:
    static constexpr Dec2 a;
    static Dec2 b;
  };
  static_assert(Foo::a.A == 0);
  constexpr bool f() {
    Foo f;
    return true;
  }
  static_assert(Foo::a.A == 0);
  static_assert(f());
  static_assert(Foo::a.A == 0);


  struct NotConstexpr {
    NotConstexpr() {}
    ~NotConstexpr() {}
  };

  struct Outer {
    constexpr Outer() = default;
    constexpr ~Outer();

    constexpr int foo() {
      return 12;
    }

    constexpr int bar()const  {
      return Outer{}.foo();
    }

    static NotConstexpr Val;
  };

  constexpr Outer::~Outer() {}

  constexpr Outer O;
  static_assert(O.bar() == 12);

  struct S {
    int a;
    constexpr ~S() {}
  };

  constexpr int foo() {
    S s; // both-note {{declared here}}
    s.a = 10;
    s.~S();
    s.a = 11; // both-note {{assignment to object outside its lifetime}}
    return 20;
  }
  static_assert(foo() == 20); // both-error {{not an integral constant expression}} \
                              // both-note {{in call to}}

}

namespace BaseAndFieldInit {
  struct A {
    int a;
  };

  struct B : A {
    int b;
  };

  struct C : B {
    int c;
  };

  constexpr C c = {1,2,3};
  static_assert(c.a == 1 && c.b == 2 && c.c == 3);
}

namespace ImplicitFunction {
  struct A {
    int a; // ref-note {{subobject declared here}}
  };

  constexpr int callMe() {
   A a; // expected-note {{declared here}}
   A b{12};

   /// The operator= call here will fail and the diagnostics should be fine.
   b = a; // ref-note {{subobject 'a' is not initialized}} \
          // expected-note {{read of uninitialized object}} \
          // both-note {{in call to}}

   return 1;
  }
  static_assert(callMe() == 1, ""); // both-error {{not an integral constant expression}} \
                                    // both-note {{in call to 'callMe()'}}
}

namespace std {
  class strong_ordering {
  public:
    int n;
    static const strong_ordering less, equal, greater;
    constexpr bool operator==(int n) const noexcept { return this->n == n;}
    constexpr bool operator!=(int n) const noexcept { return this->n != n;}
  };
  constexpr strong_ordering strong_ordering::less = {-1};
  constexpr strong_ordering strong_ordering::equal = {0};
  constexpr strong_ordering strong_ordering::greater = {1};

  class partial_ordering {
  public:
    long n;
    static const partial_ordering less, equal, greater, equivalent, unordered;
    constexpr bool operator==(long n) const noexcept { return this->n == n;}
    constexpr bool operator!=(long n) const noexcept { return this->n != n;}
  };
  constexpr partial_ordering partial_ordering::less = {-1};
  constexpr partial_ordering partial_ordering::equal = {0};
  constexpr partial_ordering partial_ordering::greater = {1};
  constexpr partial_ordering partial_ordering::equivalent = {0};
  constexpr partial_ordering partial_ordering::unordered = {-127};
} // namespace std

namespace ThreeWayCmp {
  static_assert(1 <=> 2 == -1, "");
  static_assert(1 <=> 1 == 0, "");
  static_assert(2 <=> 1 == 1, "");
  static_assert(1.0 <=> 2.f == -1, "");
  static_assert(1.0 <=> 1.0 == 0, "");
  static_assert(2.0 <=> 1.0 == 1, "");
  constexpr int k = (1 <=> 1, 0); // both-warning {{comparison result unused}}
  static_assert(k== 0, "");

  static_assert(__builtin_nanf("") <=> __builtin_nanf("") == -127, "");

  /// Pointers.
  constexpr int a[] = {1,2,3};
  constexpr int b[] = {1,2,3};
  constexpr const int *pa1 = &a[1];
  constexpr const int *pa2 = &a[2];
  constexpr const int *pb1 = &b[1];
  static_assert(pa1 <=> pb1 != 0, ""); // both-error {{not an integral constant expression}} \
                                       // both-note {{has unspecified value}}
  static_assert(pa1 <=> pa1 == 0, "");
  static_assert(pa1 <=> pa2 == -1, "");
  static_assert(pa2 <=> pa1 == 1, "");
}

namespace ConstexprArrayInitLoopExprDestructors
{
  struct Highlander {
      int *p = 0;
      constexpr Highlander() {}
      constexpr void set(int *p) { this->p = p; ++*p; if (*p != 1) throw "there can be only one"; }
      constexpr ~Highlander() { --*p; }
  };

  struct X {
      int *p;
      constexpr X(int *p) : p(p) {}
      constexpr X(const X &x, Highlander &&h = Highlander()) : p(x.p) {
          h.set(p);
      }
  };

  constexpr int f() {
      int n = 0;
      X x[3] = {&n, &n, &n};
      auto [a, b, c] = x;
      return n;
  }

  static_assert(f() == 0);
}

namespace NonPrimitiveOpaqueValue
{
  struct X {
    int x;
    constexpr operator bool() const { return x != 0; }
  };

  constexpr int ternary() { return X(0) ?: X(0); }

  static_assert(!ternary(), "");
}

namespace TryCatch {
  constexpr int foo() {
    int a = 10;
    try {
      ++a;
    } catch(int m) {
      --a;
    }
    return a;
  }
  static_assert(foo() == 11);
}

namespace IgnoredConstantExpr {
  consteval int immediate() { return 0;}
  struct ReferenceToNestedMembers {
    int m;
    int a = ((void)immediate(), m);
    int b = ((void)immediate(), this->m);
  };
  struct ReferenceToNestedMembersTest {
    void* m = nullptr;
    ReferenceToNestedMembers j{0};
  } test_reference_to_nested_members;
}

namespace RewrittenBinaryOperators {
  template <class T, T Val>
  struct Conv {
    constexpr operator T() const { return Val; }
    operator T() { return Val; }
  };

  struct X {
    constexpr const Conv<int, -1> operator<=>(X) { return {}; }
  };
  static_assert(X() < X(), "");
}

namespace GH61417 {
struct A {
  unsigned x : 1;
  unsigned   : 0;
  unsigned y : 1;

  constexpr A() : x(0), y(0) {}
  bool operator==(const A& rhs) const noexcept = default;
};

void f1() {
  constexpr A a, b;
  constexpr bool c = (a == b); // no diagnostic, we should not be comparing the
                               // unnamed bit-field which is indeterminate
}

void f2() {
    A a, b;
    bool c = (a == b); // no diagnostic nor crash during codegen attempting to
                       // access info for unnamed bit-field
}
}

namespace FailingDestructor {
  struct D {
    int n;
    bool can_destroy;

    constexpr ~D() {
      if (!can_destroy)
        throw "oh no";
    }
  };
  template<D d>
  void f() {} // both-note {{non-type template argument is not a constant expression}}

  void g() {
    f<D{0, false}>(); // both-error {{no matching function}}
  }
}


void overflowInSwitchCase(int n) {
  switch (n) {
  case (int)(float)1e300: // both-error {{constant expression}} \
                          // both-note {{value +Inf is outside the range of representable values of type 'int'}}
    break;
  }
}

namespace APValues {
  int g;
  struct A { union { int n, m; }; int *p; int A::*q; char buffer[32]; };
  template<A a> constexpr const A &get = a;
  constexpr const A &v = get<A{}>;
  constexpr const A &w = get<A{1, &g, &A::n, "hello"}>;
}

namespace InitFromAPValues {
  template <auto a> struct S {
    static constexpr auto &ref = a;
  };

  union U1 { int x, y; };
  static_assert(S<U1{1}>::ref.x == 1);
  static_assert(S<U1{1}>::ref.y == 1); // both-error {{static assertion expression is not an integral constant expression}} \
                                       // both-note {{read of member 'y' of union with active member 'x' is not allowed in a constant expression}}

  union U2 {
    bool x;
    constexpr U2() {}
  };
  static_assert(S<U2{}>::ref.x); // both-error {{static assertion expression is not an integral constant expression}} \
                                 // both-note {{read of member 'x' of union with no active member is not allowed in a constant expression}}

  union U3 {
    struct S { int x; };
    S s;
  };
  static_assert(S<U3{2}>::ref.s.x == 2);
}

namespace self_referencing {
  struct S {
    S* ptr = nullptr;
    constexpr S(int i) : ptr(this) {
      if (this == ptr && i)
        ptr = nullptr;
    }
    constexpr ~S() {}
  };

  void test() {
    S s(1);
  }
}

namespace GH64949 {
  struct f {
    int g; // both-note {{subobject declared here}}
    constexpr ~f() {}
  };

  class h {
  public:
    consteval h(char *) {}
    f i;
  };

  void test() { h{nullptr}; } // both-error {{call to consteval function 'GH64949::h::h' is not a constant expression}} \
                              // both-note {{subobject 'g' is not initialized}} \
                              // both-warning {{expression result unused}}
}

/// This used to cause an assertion failure inside EvaluationResult::checkFullyInitialized.
namespace CheckingNullPtrForInitialization {
  struct X {
    consteval operator const char *() const {
      return nullptr;
    }
  };
  const char *f() {
    constexpr X x;
    return x;
  }
}

namespace VariadicCallOperator {
  class F {
  public:
    constexpr void operator()(int a, int b, ...) {}
  };
  constexpr int foo() {
    F f;

    f(1,2, 3);
    return 1;
  }
  constexpr int A = foo();
}

namespace DefinitionLoc {

  struct NonConstexprCopy {
    constexpr NonConstexprCopy() = default;
    NonConstexprCopy(const NonConstexprCopy &);
    constexpr NonConstexprCopy(NonConstexprCopy &&) = default;

    int n = 42;
  };

  NonConstexprCopy::NonConstexprCopy(const NonConstexprCopy &) = default; // both-note {{here}}

  constexpr NonConstexprCopy ncc1 = NonConstexprCopy(NonConstexprCopy());
  constexpr NonConstexprCopy ncc2 = ncc1; // both-error {{constant expression}} \
                                          // both-note {{non-constexpr constructor}}
}

namespace VirtDtor {
  class B {
  public:
    constexpr B(char *p) : p(p) {}
    virtual constexpr ~B() {
      *p = 'B';
      ++p;
    }

    char *p;
  };

  class C : public B {
  public:
    constexpr C(char *p) : B(p) {}
    virtual constexpr ~C() override {
      *p = 'C';
      ++p;
    }
  };

  union U {
    constexpr U(char *p) : c(p) {}
    constexpr ~U() {}

    C c;
  };

  constexpr int test(char a, char b) {
    char buff[2] = {};
    U u(buff);

    /// U is a union, so it won't call the destructor of its fields.
    /// We do this manually here. Explicitly calling ~C() here should
    /// also call the destructor of the base classes however.
    u.c.~C();

    return buff[0] == a && buff[1] == b;
  }

  static_assert(test('C', 'B'));
}

namespace TemporaryInNTTP {
  template<auto n> struct B { /* ... */ };
  struct J1 {
    J1 *self=this;
  };
  /// FIXME: The bytecode interpreter emits a different diagnostic here.
  /// The current interpreter creates a fake MaterializeTemporaryExpr (see EvaluateAsConstantExpr)
  /// which is later used as the LValueBase of the created APValue.
  B<J1{}> j1;  // ref-error {{pointer to temporary object is not allowed in a template argument}} \
               // expected-error {{non-type template argument is not a constant expression}} \
               // expected-note {{pointer to temporary is not a constant expression}} \
               // expected-note {{created here}}
  B<2> j2; /// Ok.
}

namespace LocalDestroy {
  /// This is reduced from a libc++ test case.
  /// The local f.TI.copied points to the local variable Copied, and we used to
  /// destroy Copied before f, causing problems later on when a DeadBlock had a
  /// pointer pointing to it that was already destroyed.
  struct TrackInitialization {
    bool *copied_;
  };
  struct TrackingPred : TrackInitialization {
    constexpr TrackingPred(bool *copied) : TrackInitialization(copied) {}
  };
  struct F {
    const TrackingPred &TI;
  };
  constexpr int f() {
    bool Copied = false;
    TrackingPred TI(&Copied);
    F f{TI};
    return 1;
  }
  static_assert(f() == 1);
}

namespace PseudoDtor {
  constexpr int f1() {
   using T = int;
   int a = 0; // both-note {{declared here}}
   a.~T();
   return a; // both-note {{read of object outside its lifetime}}
  }
  static_assert(f1() == 0); // both-error {{not an integral constant expression}} \
                            // both-note {{in call to}}

  constexpr int f2() {
   using T = int;
   int a = 0; // both-note {{declared here}}
   a.~T();
   a = 0; // both-note {{assignment to object outside its lifetime}}
   return a;
  }
  static_assert(f2() == 0); // both-error {{not an integral constant expression}} \
                            // both-note {{in call to}}

#ifdef NEW_INTERP
  /// FIXME: Currently crashes with the current interpreter, see https://github.com/llvm/llvm-project/issues/53741
  constexpr int f3() {
   using T = int;
   0 .~T();
   return 0;
  }
  static_assert(f3() == 0);
#endif
}

namespace NastyChar {
  struct nasty_char {
    template <typename T> friend auto operator<=>(T, T) = delete;
    template <typename T> friend void operator+(T &&) = delete;
    template <typename T> friend void operator-(T &&) = delete;
    template <typename T> friend void operator&(T &&) = delete;

    char c;
  };


  template <unsigned N> struct ToNastyChar {
    constexpr ToNastyChar(const char (&r)[N]) {
      for (unsigned I = 0; I != N; ++I)
        text[I] = nasty_char{r[I]};
    }
    nasty_char text[N];
  };

  template <unsigned N> ToNastyChar(const char (&)[N]) -> ToNastyChar<N>;

  template <ToNastyChar t> constexpr auto to_nasty_char() { return t; }
  constexpr auto result = to_nasty_char<"12345">();
}

namespace TempDtor {
  struct A {
    int n;
  };
  constexpr A &&a_ref = A(); // both-note {{temporary created here}}
  constexpr void destroy_extern_2() { // both-error {{never produces a constant expression}}
    a_ref.~A(); // both-note {{destruction of temporary is not allowed in a constant expression outside the expression that created the temporary}}
  }
}

namespace OnePastEndDtor {
  struct A {int n; };
  constexpr void destroy_past_end() { // both-error {{never produces a constant expression}}
    A a;
    (&a+1)->~A(); // both-note {{destruction of dereferenced one-past-the-end pointer}}
  }
}

namespace Virtual {
  struct NonZeroOffset { int padding = 123; };

  constexpr void assert(bool b) { if (!b) throw 0; }

  // Ensure that we pick the right final overrider during construction.
  struct A {
    virtual constexpr char f() const { return 'A'; }
    char a = f();
    constexpr ~A() { assert(f() == 'A'); }
  };
  struct NoOverrideA : A {};
  struct B : NonZeroOffset, NoOverrideA {
    virtual constexpr char f() const { return 'B'; }
    char b = f();
    constexpr ~B() { assert(f() == 'B'); }
  };
  struct NoOverrideB : B {};
  struct C : NonZeroOffset, A {
    virtual constexpr char f() const { return 'C'; }
    A *pba;
    char c = ((A*)this)->f();
    char ba = pba->f();
    constexpr C(A *pba) : pba(pba) {}
    constexpr ~C() { assert(f() == 'C'); }
  };
  struct D : NonZeroOffset, NoOverrideB, C { // both-warning {{inaccessible}}
    virtual constexpr char f() const { return 'D'; }
    char d = f();
    constexpr D() : C((B*)this) {}
    constexpr ~D() { assert(f() == 'D'); }
  };
  constexpr int n = (D(), 0);

  constexpr D d;
  static_assert(((B&)d).a == 'A');
  static_assert(((C&)d).a == 'A');
  static_assert(d.b == 'B');
  static_assert(d.c == 'C');
  // During the construction of C, the dynamic type of B's A is B.
  static_assert(d.ba == 'B');
  static_assert(d.d == 'D');
  static_assert(d.f() == 'D');
  constexpr const A &a = (B&)d;
  constexpr const B &b = d;
  static_assert(a.f() == 'D');
  static_assert(b.f() == 'D');


  class K {
  public:
    int a = f();

    virtual constexpr int f() const { return 10; }
  };

  K k;
  static_assert(k.f() == 10); // both-error {{not an integral constant expression}} \
                              // both-note {{virtual function called on object 'k' whose dynamic type is not constant}}

  void f() {
    constexpr K k;
    static_assert(k.f() == 10);
  }

  void f2() {
    K k;
    static_assert(k.f() == 10); // both-error {{not an integral constant expression}} \
                                // both-note {{virtual function called on object 'k' whose dynamic type is not constant}}
  }
  
  static_assert(K().f() == 10);

  void f3() {
    static_assert(K().f() == 10);
  }

  class L : public K {
  public:
    int b = f();
    int c =((L*)this)->f();
  };

  constexpr L l;
  static_assert(l.a == 10);
  static_assert(l.b == 10);
  static_assert(l.c == 10);
  static_assert(l.f() == 10);

  struct M {
    K& mk = k;
  };
  static_assert(M{}.mk.f() == 10); // both-error {{not an integral constant expression}} \
                                   // both-note {{virtual function called on object 'k' whose dynamic type is not constant}}

  struct N {
    K* mk = &k;
  };
  static_assert(N{}.mk->f() == 10); // both-error {{not an integral constant expression}} \
                                    // both-note {{virtual function called on object 'k' whose dynamic type is not constant}}

  extern K o;
  static_assert(o.f() == 10); // both-error {{not an integral constant expression}} \
                              // both-note {{virtual function called on object 'o' whose dynamic type is not constant}}
  static K p;
  static_assert(p.f() == 10); // both-error {{not an integral constant expression}} \
                              // both-note {{virtual function called on object 'p' whose dynamic type is not constant}}
  
  void f4() {
    static K p;
    static_assert(p.f() == 10); // both-error {{not an integral constant expression}} \
                                // both-note {{virtual function called on object 'p' whose dynamic type is not constant}}
  }
  
  const K q;
  static_assert(q.f() == 10); // both-error {{not an integral constant expression}} \
                              // both-note {{virtual function called on object 'q' whose dynamic type is not constant}}

  void f5() {
    const K q;
    static_assert(q.f() == 10); // both-error {{not an integral constant expression}} \
                                // both-note {{virtual function called on object 'q' whose dynamic type is not constant}}
  }
}

namespace DiscardedTrivialCXXConstructExpr {
  struct S {
    constexpr S(int a) : x(a) {}
    int x;
  };

  constexpr int foo(int x) { // ref-error {{never produces a constant expression}}
    throw S(3); // both-note {{not valid in a constant expression}} \
                // ref-note {{not valid in a constant expression}}
    return 1;
  }

  constexpr int y = foo(12); // both-error {{must be initialized by a constant expression}} \
                             // both-note {{in call to}}
}

namespace VirtualFunctionCallThroughArrayElem {
  struct X {
    constexpr virtual int foo() const {
      return 3;
    }
  };
  constexpr X xs[5];
  static_assert(xs[3].foo() == 3);

  constexpr X xs2[1][2];
  static_assert(xs2[0].foo() == 3); // both-error {{is not a structure or union}}
  static_assert(xs2[0][0].foo() == 3);

  struct Y: public X {
    constexpr int foo() const override {
      return 1;
    }
  };
  constexpr Y ys[20];
  static_assert(ys[12].foo() == static_cast<const X&>(ys[12]).foo());

  X a[3][4];
  static_assert(a[2][3].foo()); // both-error {{not an integral constant expression}} \
                                // both-note {{virtual function called on object 'a[2][3]' whose dynamic type is not constant}}
}

namespace NonPureVirtualCall {
  struct A {
    constexpr virtual void call(int) = 0;
    constexpr void call2() { call(0); }
  };

  struct B : A {
    constexpr void call(int) override {}
  };

  consteval void check() {
    B b;
    b.call2();
  }

  int main() { check(); }
}

namespace DyamicCast {
  struct X {
    virtual constexpr ~X() {}
  };
  struct Y : X {};
  constexpr Y y;
  constexpr const X *p = &y;
  constexpr const Y *q = dynamic_cast<const Y*>(p);
}

namespace ConditionalTemporaries {
  class F {
  public:
    constexpr F(int a ) {this->a = a;}
    constexpr ~F() {}
    int a;
  };
  constexpr int foo(bool b) {
    return b ? F{12}.a : F{13}.a;
  }
  static_assert(foo(false)== 13);
  static_assert(foo(true)== 12);

  struct S {
    int *p;
    constexpr S() { p = new int(); }
    constexpr ~S() { delete p; }
  };

  constexpr bool func(S &s1, S s2) {
    return true;
  }

  constexpr bool test() {
    S s1;
    func(s1, {}) ? void() : void();
    return true;
  }
  static_assert(test());
}

namespace PointerCmp {
  struct  K {
    struct  {
      double a;
      alignas(8) int b;
    } m;
    char c;
  };
  constexpr K k{1,2, 3};
  static_assert((void*)(&k.m.a + 1) == (void*)&k.m.b);
  static_assert((void*)(&k.m + 1) == (void*)&k.c);
  static_assert((void*)(&k + 1) != (void*)(&k.c + 1));

  struct  K2 {
    struct  {
      int a;
      alignas(8) int b;
    } m;
    double c;
  };
  constexpr K2 k2{1,2, 3};
  static_assert((void*)(&k2.m.a + 1) != (void*)&k2.m.b);
  static_assert((void*)(&k2.m.a + 1) < (void*)&k2.m.b);
  static_assert((void*)(&k2.m + 1) == (void*)&k2.c);
  static_assert((void*)(&k2 + 1) == (void*)(&k2.c + 1));


  struct tuple {
    int a;
    int b;
  };

  constexpr tuple tpl{1,2};
  static_assert((void*)&tpl == (void*)&tpl.a);


  struct B {
    int a;
  };

  struct tuple2 : public B {
    int b;
  };
  constexpr tuple2 tpl2{1,2};
  static_assert((void*)&tpl2 == (void*)&tpl2.a);

  struct  A {
    int i[3];
    double c;
  };
  constexpr A a{1,2, 3};
  static_assert((void*)(&a.i + 1) != (void*)(&a.i[1])); // expected-error {{static assertion failed}}
  static_assert((void*)(&a.i[2] + 1) == (void*)(&a.i[3]));
}

namespace ExpandOnOPTEPointers {

  template <class _BidirectionalIterator>
  constexpr void inplace_merge(_BidirectionalIterator __first,
                               _BidirectionalIterator __middle) {

    if (__first != __middle)
      ++__first;
  }
  template <class> struct bidirectional_iterator {
    int *it_;
    constexpr void operator++() { ++it_; }

    friend constexpr bool operator!=(bidirectional_iterator x,
                                     bidirectional_iterator y) {
      return x.it_ != y.it_;
    }
  };
  constexpr bool test() {
    int *ia = new int[0];
    inplace_merge(bidirectional_iterator<int *>(ia), bidirectional_iterator<int *>(ia + 0));
    delete[] ia;
    return true;
  }
  static_assert(test());
}

namespace ConstIntPotentialConstantExpr {
  /// NO error about a constexpr function that's never a constant expression.
  constexpr int Const() {
    const int a = 10; // both-note {{declared const here}}
    a = 20; // both-error {{cannot assign to variable 'a' with const-qualified type 'const int'}}
    return 1;
  }
}

namespace IndirectFieldInitializer {
  struct A {
    struct {
      union {
        int x = x = 3;
      };
    };
    constexpr A() {}
  };
  static_assert(A().x == 3, "");
}

namespace Covariant {
  struct A {
    int a;
    constexpr virtual const A* getA() const = 0;
  };
  struct B { int b; };

  struct C: A, B {
    constexpr const C* getA() const override {
      return this;
    }
  };
  constexpr  C c{};
  static_assert(c.getA() == &c);
}

namespace InvalidOMPRequiredSimdAlign {
  typedef decltype(sizeof(int)) T;
  constexpr T foo(T x) { return __builtin_omp_required_simd_align * 42; } // both-error {{indirection requires pointer operand}}
}

namespace StoreCannotDeref {
  constexpr void foo() { // both-error {{never produces a constant expression}}
    int l = 10;
    int *n = &l;
    int *m = (int *)&n; // both-note {{cast that performs the conversions of a reinterpret_cast}}
    *m = 42;
  }
}

namespace FuncPtrRef {
  const int &foo(int &&);
  constexpr bool bullet_five_tests() {
    using FooType = const int &(int &&);
    FooType &fn = foo;
    return true;
  }
  static_assert(bullet_five_tests());
}

namespace ConstWrites {
  struct basic_string {
    unsigned char a;
    constexpr basic_string() {
      a = false;
    }
  };
  struct array {
    basic_string str;
  };

  constexpr bool tests() {
    const array right{};
    return true;
  }
  static_assert(tests());

  struct A {
    int n;
    constexpr A() : n(1) { n = 2; }
  };
  struct B {
    const A a;
    constexpr B(bool mutate) {
      if (mutate)
        const_cast<A &>(a).n = 3; // both-note {{modification of object of const-qualified type 'const int'}}
    }
  };
  constexpr B b(false);
  static_assert(b.a.n == 2, "");
  constexpr B bad(true); // both-error {{must be initialized by a constant expression}} \
                         // both-note {{in call to 'B(true)'}}
}

namespace SubPtr {
#define fold(x) (__builtin_constant_p(x) ? (x) : (x))
  struct A { int a; };

  struct B : A {
    char Padding[12] = {};
    constexpr B() : A{127} {}
  };

  struct C : B {
    int c;
    constexpr C(int) : B(), c(1000) {}
  };

  constexpr C c(123);

  static_assert(fold((&c.c - &c.a)) == 4, "");
  static_assert(fold(((char*)&c.c - (char*)&c.a)) == 16, "");

  constexpr const B* b1 = (B*)&c;
  constexpr const B* b2 = (B*)&c + 1;
  static_assert(fold((char*)b2) - fold((char*)b1) == sizeof(B), "");


  constexpr int arr[] = {1,2,3};
  static_assert(&arr[1] - &arr[0] == 1, "");
  static_assert(&arr[3] - &arr[0] == 3, "");

  constexpr double arr2[] = {1,2,3};
  static_assert(&arr2[1] - &arr2[0] == 1, "");
  static_assert(&arr2[3] - &arr2[0] == 3, "");

  struct S {
    char c[3];
    int a;
  };
  constexpr S s[] = {{}, {}};
  static_assert(&s[1] - &s[0] == 1, "");
  static_assert(&s[2] - &s[0] == 2, "");
  static_assert(fold((char*)&s[1]) - fold((char*)&s[0]) ==     sizeof(S), "");
  static_assert(fold((char*)&s[2]) - fold((char*)&s[0]) == 2 * sizeof(S), "");


  constexpr int m = 10;
  constexpr const int *p = &m;
  constexpr const int *p2 = &m + 1;
  static_assert( p2 - p == 1, "");


  struct Ints {
    int a;
    int b;
  };
  constexpr Ints I = {};
  static_assert(&I.a + 1 - &I.a == 1, "");


  constexpr int **intptr[] = {nullptr};
  static_assert(&intptr[1] - &intptr[0] == 1, "");

  constexpr int dynAlloc() {
    int **p = new int*[1];
    int r = &p[1] - &p[0];
    delete[] p;

    return r;
  }
  static_assert(dynAlloc() == 1);
}

namespace InvalidVirtualCall {
  struct A {
    virtual void foo(); // both-note {{overridden virtual function is here}}
  };

  struct B : A {
    constexpr void bar() { foo(); } // both-error {{never produces a constant expression}} \
                                    // both-note {{non-constexpr function 'foo' cannot be used in a constant expression}}
    static void foo(); // both-error {{'static' member function 'foo' overrides a virtual function in a base class}} \
                       // both-note {{declared here}}
  };
}

namespace FailInTrivialCopy {

  struct S {
    S &operator=(const S &) = default;
    int val; // ref-note {{subobject declared here}}
  };

  constexpr bool foo() {
    S s1; // expected-note {{declared here}}
    S s2{42};
    s2 = s1; // expected-note {{read of uninitialized object}} \
             // ref-note {{subobject 'val' is not initialized}} \
             // both-note {{in call to}}
    return true;
  }

  static_assert(foo(), ""); // both-error {{not an integral constant expression}} \
                            // both-note {{in call to}}
}

namespace DiscardedConstevalStruct {
  struct S { int x; };
  consteval S make() { return S{42}; }

  void discard_cast() {
    (void)make();
  }

  int discard_comma() {
    return (make(), 0); // both-warning {{left operand of comma operator has no effect}}
  }
}

namespace ConditionalOperatorInBORHS {
  struct S { int x; };

  struct a {
    int c = 12;

    constexpr int e() {

      0 && (0 ? 0 : 0); // both-warning {{use of logical '&&' with constant operand}} \
                        // both-note {{use '&' for a bitwise operation}} \
                        // both-note {{remove constant to silence this warning}} \
                        // both-warning {{expression result unused}}

      int f = c;

      return (f);
    }
  };
  static_assert(a{}.e() == 12);
}

namespace BaseRedecl {
  struct S;
  struct A {
    constexpr char foo() const { return 'A'; }
    constexpr ~A() {}
  };
  struct S : A {};
  struct B : S {};
  struct N : B {};
  struct C : A {
    A *a;
    constexpr C(A *a) : a(a) {}
  };
  struct D : N, C {
    constexpr D() : C((B *)this) {}
  };

  constexpr D d;
}

namespace Temporary {
  typedef decltype(sizeof(char)) size_t;

  struct B0 {
    constexpr B0() {}
  };
  struct B1 : B0 {
    constexpr B1(int a = 42, const char *b = "foo") : a(a), b(b) {}
    int a;
    const char *b;
  };
  struct B2 : B0 {
    constexpr B2(const size_t &r) : r(r) {} // both-error {{reference member 'r' binds to a temporary object whose lifetime would be shorter than the lifetime of the constructed}} \
                                            // both-note {{temporary created here}}
    const int &r; // both-note {{reference member declared here}}
  };
  struct D : B1, B2 {
    constexpr D() : B1(76), B2(a) {}
    int c = r; // both-note {{read of object outside its lifetime is not allowed in a constant expression}}
  };

  constexpr D d; // both-error {{must be initialized by a constant expression}} \
                 // both-note {{in call to}} \
                 // ref-note {{declared here}}
  static_assert(&d.r == &d.a, ""); // ref-error {{not an integral constant expression}} \
                                   // ref-note {{initializer of 'd' is not a constant expression}} \
                                   // expected-error {{failed due to requirement}}
}

namespace NullExprInVistDRE {
  template <class T> struct Storage {
    T value;
    constexpr ~Storage(){}
  };
  int test_array_destruction_order_log;
  Storage test_array_destruction_order_storage{&test_array_destruction_order_log};
}
