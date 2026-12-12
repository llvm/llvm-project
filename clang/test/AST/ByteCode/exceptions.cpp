// RUN: %clang_cc1 -fcxx-exceptions -std=c++26 -fexperimental-new-constant-interpreter -verify %s

namespace std {
  class exception {
  public:
    constexpr exception() noexcept {};
    // constexpr exception(const exception&) noexcept;
    // constexpr exception& operator=(const exception&) noexcept;
    constexpr virtual ~exception() {};
    // constexpr virtual const char* what() const noexcept;
  };

  template <typename T> struct remove_reference { using type = T; };
  template <typename T> struct remove_reference<T &> { using type = T; };
  template <typename T> struct remove_reference<T &&> { using type = T; };
  template <typename T>
  constexpr typename std::remove_reference<T>::type&& move(T &&t) noexcept {
    return static_cast<typename std::remove_reference<T>::type &&>(t);
  }
};


class Bad : std::exception {};

namespace Simple {
  constexpr int a() {
    try {
    } catch(int e){
      return 12;
    }
    return -2;
  }
  static_assert(a() == -2);

  constexpr int b() {
    try {
      throw 12;
    } catch(int e){
      return 12;
    }
    return -2;
  }
  static_assert(b() == 12);

  constexpr int c() {
    int m = 12;
    try {
      throw 12;
    } catch(int e){
      m = 140;
    }
    return m;
  }
  static_assert(c() == 140);

  constexpr int d() {
    int m = 12;
    try {
      throw 12;
    } catch(int e){
      m = 140;
    } catch (float f) {
      m = 15;
    }
    return m;
  }
  static_assert(d() == 140);

  constexpr int e() {
    int m = 12;
    try {
      throw 12;
    } catch(int e){
      m = e + 2;
    }
    return m;
  }
  static_assert(e() == 14);

  constexpr int f() {
    int m = 12;
    try {
      throw 12;
    } catch(...){
      m = 100;
    }
    return m;
  }
  static_assert(f() == 100);

  constexpr int g() {
    int m = 12;
    try {
      throw Bad();
    } catch(Bad &B){
      m = 100;
    }
    return m;
  }
  static_assert(g() == 100);

  constexpr int h() {
    int m = 12;
    try {
      throw ++m;
    } catch(...){
    }
    return m;
  }
  static_assert(h() == 13);

  constexpr int i(bool b) {
    try {
      if (b)
        throw 12;
      else
        throw 14.0f;
    } catch (int) {
      return 100;
    } catch (float) {
      return 200;
    }
    return 0;
  }
  static_assert(i(true) == 100);
  static_assert(i(false) == 200);
}

namespace Uncaught {

  constexpr int a() {
    throw 12; // expected-note {{uncaught exception of type 'int': '12'}}
    return 0;
  }
  static_assert(a() == 13); // expected-error {{not an integral constant expression}}
}

namespace NoFrame {
  static_assert((1, throw 2, 3) == 1); // expected-error {{not an integral constant expression}} \
                                       // expected-note {{uncaught exception of type 'int': '2'}} \
                                       // expected-warning {{left operand of comma operator has no effect}}

}

namespace CleanupAfterThrowingCall {
  constexpr int a() {
    throw 12;
    return -12;
  }
  constexpr int test() {
    try {
      a();
    } catch (int i) {
      return 26;
    }

    return 120;
  }
  static_assert(test() == 26);

  constexpr int b2() {
    throw 1.0;
    return 1;
  }
  constexpr int a2() {
    b2();
    throw 12;
    return -12;
  }
  constexpr int test2() {

    try {
      a2();
    } catch (int i) {
      return 26;
    } catch (double d ){
      return (int)(d * 2);
    }

    return 120;
  }
  static_assert(test2() == 2);
}

namespace Dtors {
  class Inc {
    public:
    int &m;
    constexpr Inc(int &m) : m(m) {}
    constexpr ~Inc() { ++m; }
  };

  constexpr int test1() {
    int m = 10;
    Inc _(m);

    try {
      throw 12;
    } catch (int) {
      return m;
    }
  }
  static_assert(test1() == 10);

  constexpr int test2() {
    int m = 10;
    try {
      Inc _(m);
      throw 12;
    } catch (int) {
    }
    return m;
  }
  static_assert(test2() == 11);

  struct checker {
    int & counter;
    constexpr ~checker() {
      ++counter;
    }
  };

  constexpr int test() {
    int counter = 0;
    {
      try {
        auto c1 = checker{counter};
        throw 42;
      } catch (...) {
        return counter * 7;
      }
    }
    return counter * 3;
  }

  constexpr int destruction_counter = test();
  static_assert(destruction_counter == 7);
}

namespace Dtors2 {
  struct S {
    int *Dtors;
    int X;
    constexpr ~S() { ++*Dtors; }
  };

  constexpr int g() { return 1; }

  constexpr int f() {
    int Dtors = 0;
    try {
      throw S{&Dtors, 5};
    } catch (S &s) {
      g();
      if (Dtors != 0)
        return -1;  // Exception destroyed early.
      return s.X;
    }
    return 0;
  }
  static_assert(f() == 5);
}

namespace CatchArray {
  template <typename T> consteval T test(T head, auto... tail) {
    const T array[] = {head, tail...};
    try {
      throw array;
    } catch (const T (&arr)[5]) {
      return -2;
    } catch (const T * ptr) {
      return *ptr;
    } catch (...) {
      return -1;
    }
  }

  constexpr auto r0 = test(1,2,3,4,5,6);
  static_assert(r0 == 1);

  constexpr auto r1 = test(1,2,3,4,5);
  static_assert(r1 == 1);

  constexpr auto r2 = test(1,2,3,4);
  static_assert(r2 == 1);

  constexpr auto r3 = test(7,1,2,3,4,5,6);
  static_assert(r3 == 7);

  constexpr auto r4 = test(8,1,2,3,4,5);
  static_assert(r4 == 8);

  constexpr auto r5 = test(9,1,2,3,4);
  static_assert(r5 == 9);
}

namespace CatchVoidPtr {
  consteval int test() {
    int p = 3;
    try {
      throw &p;
    } catch (void * ptr) {
      return *static_cast<int *>(ptr);
    }
  }
  static_assert(test() == 3);

  constexpr void t() {
    int p = 3; // expected-note {{declared here}}
    throw &p;
  }
  consteval int test2() {
    try {
      t();
    } catch (void * ptr) {
      return *static_cast<int *>(ptr); // expected-note {{read of object outside its lifetime is not allowed in a constant expression}}
    }
  }
  static_assert(test2() == 3); // expected-error {{not an integral constant expression}} \
                               // expected-note {{in call to}}
}

namespace Nullptr {
  consteval int test_nullptr() {
    try {
      throw nullptr;
    } catch (const int * ex) {
      return true;
    } catch (...) {
      return false;
    }
  }
  static_assert(test_nullptr());

  consteval int test_zero() {
    try {
      throw 0;
    } catch (const int * ex) {
      return false;
    } catch (...) {
      return true;
    }
  }
  static_assert(test_zero());


  constexpr int reference() {
    try {
      throw nullptr;
    } catch (const int *&a) {
      return 20;
    }
    return -1;
  }
  static_assert(reference() == 20);

  class A {};
  class B : public A {};

  constexpr int test() {
    try {
      throw (B*)nullptr;
    } catch (A*) {
      return 10;
    }
    return 100;
  }
  static_assert(test() == 10);
}

namespace CatchAll {
  template <typename T, typename... Args> consteval int test(Args && ... args) {
    try {
      throw T{args...};
    } catch (unsigned v) {
      return static_cast<int>(v) * 2;
    } catch (int v) {
      return v * 3;
    } catch (bool v) {
      return static_cast<int>(v) * 5;
    } catch (...) {
      return -1;
    }
    return 0;
  }

  static_assert(test<unsigned>(42u) == 84);
  static_assert(test<int>(13) == 39);
  static_assert(test<bool>(true) == 5);
  static_assert(test<long>(42) == -1);
}

namespace Copy {
  class Child {};
  constexpr int test() {

    try {
      throw Child{};
    } catch (Child C) {
      return 20;
    }
    return 30;
  }
  static_assert(test() == 20);

  constexpr int a(){
      throw Child{};
  }
  constexpr int test2() {

    try {
      a();
    } catch (Child C) {
      return 20;
    }
    return 30;
  }
  static_assert(test2() == 20);
}

namespace Inheritance {
  class Parent2 {
  public:
    int F = 5;
    constexpr int getFive() { return F; }
  };
  class Parent : public Parent2{
  };
  class Child : public Parent {};

  constexpr int foo() {
    try {
      throw Child{};
    } catch (Parent2 P) {
      return P.getFive() + 9;
    }
    return 0;
  }
  static_assert(foo() == 14);

  constexpr int foo2() {
    Child C{};
    try {
      throw &C;
    } catch (Parent2 *P) {
      return P->getFive() + 12;
    }
    return 0;
  }
  static_assert(foo2() == 17);

  constexpr int a() {
    throw Child{};
  };
  constexpr int foo3() {
    try {
      a();
    } catch (Parent2 P) {
      return P.getFive();
    }
    return 0;
  }
  static_assert(foo3() == 5);

  constexpr int b(Child *C) {
    throw C;
  };

  constexpr int foo4() {
    Child C{};
    try {
      b(&C);
    } catch (Parent *P) {
      return P->getFive();
    }
    return 0;
  }
  static_assert(foo4() == 5);

  constexpr int doublePointer() {
    auto s = Child{};
    auto *ss = &s;

    try {
      throw &ss;;
    } catch (Parent**) {
      return 2;
    } catch(...) {
      return 1;
    }
    return -1;
  }
  static_assert(doublePointer() == 1);



  class Base {};
  class S : private Base {};
  constexpr int foo5() {
    try {
      throw S{}; // expected-note {{uncaught exception of type 'S': '&S{}'}}
    } catch (Base) {
      return 10;
    }
    return -1;
  }
  static_assert(foo5() == -1); // expected-error {{not an integral constant expression}}

  constexpr int foo6() {
    auto s = Child{};
    try {
      throw &s;
    } catch (Child*) {
      return 2;
    } catch(...) {
      return 1;
    }

    return -1;
  }
  static_assert(foo6() == 2);

  constexpr int foo7() {
    try {
      throw Child{};
    } catch (Child*) {
      return 2;
    } catch(...) {
      return 1;
    }

    return -1;
  }
  static_assert(foo7() == 1);

  constexpr int foo8() {
    auto s = Child{};
    try {
      throw &s;
    } catch (Parent&) {
      return 2;
    } catch(...) {
      return 1;
    }

    return -1;
  }
  static_assert(foo8() == 1);

  constexpr int foo9() {
    auto s = Child{};
    try {
      throw (Child&)s;
    } catch (Parent&) {
      return 2;
    } catch(...) {
      return 1;
    }

    return -1;
  }
  static_assert(foo9() == 2);

  constexpr int foo10() {
    auto s = Child{};
    try {
      throw (Child&)s;
    } catch (Parent) {
      return 2;
    } catch(...) {
      return 1;
    }

    return -1;
  }
  static_assert(foo10() == 2);

  constexpr int foo11() {
    auto s = Child{};
    try {
      throw (Child&&)s;
    } catch (Parent2) {
      return 2;
    } catch(...) {
      return 1;
    }

    return -1;
  }
  static_assert(foo11() == 2);


  constexpr int foo12() {
    auto s = Child{};
    try {
      throw s;
    } catch (Parent&&) { // expected-error {{cannot catch exceptions by rvalue reference}}
      return 2;
    } catch(...) {
      return 1;
    }

    return -1;
  }
  static_assert(foo12() == 2);

  struct B {};
  struct D : B {};
  /// [except.handle]p3 only allows cv B* or const B*& to match, but GCC and
  /// Clang codegen also match B*&; we do the same.
  constexpr int h() {
    try {
      throw (D *)nullptr;         // D *
    } catch (B *&) {
      return 1;
    } catch (...) {
      return 2;
    }
    return 0;
  }
  static_assert(h() == 1);
}

namespace Pointers {
  static constexpr auto via_const_catch = 2;
  static constexpr auto via_childs_get_value = 3;
  static constexpr auto via_special_child_catch = 5;

  struct parent {
    int value;
    explicit constexpr parent(int v) noexcept: value{v} { }
    constexpr virtual int get_value() const noexcept {
      return value;
    }
    constexpr virtual ~parent() = default;
  };

  struct modifying_child: parent {
    explicit constexpr modifying_child(int v) noexcept: parent{v} { }
    constexpr int get_value() const noexcept override {
      return value * via_childs_get_value;
    }
  };

  struct ordinary_child: parent {
    explicit constexpr ordinary_child(int v) noexcept: parent{v} { }
  };

  struct special_child: parent {
    explicit constexpr special_child(int v) noexcept: parent{v} { }
  };

  consteval int test(void (*fnc)()) {
    int result = 0;
    try {
      fnc();
    } catch (special_child * sch) {
      result = sch->get_value() * via_special_child_catch;
      delete sch;
    } catch (const special_child * sch) {
      result = sch->get_value() * via_special_child_catch * via_const_catch;
      delete sch;
    } catch (parent * exc) {
      result = exc->get_value();
      delete exc;
    } catch (const parent * exc) {
      result = exc->get_value() * via_const_catch;
      delete exc;
    }
    return result;
  }

  constexpr auto r1 = test([] { throw new parent{1}; });
  static_assert(r1 == 1);

  constexpr auto r2 = test([] { throw new modifying_child{3}; });
  static_assert(r2 == 3 * via_childs_get_value);

  constexpr auto r3 = test([] { throw new ordinary_child{5}; });
  static_assert(r3 == 5);

  constexpr auto r4 = test([] { throw new special_child{17}; });
  static_assert(r4 == 17 * via_special_child_catch);

  constexpr int pointeeCatch() {
    int x = 10;
    try {
      throw &x; // expected-note {{uncaught exception of type 'int *': '&x'}}
    } catch (int ) {
      return 10;
    }
    return 1;
  }

  static_assert(pointeeCatch() == 1); // expected-error {{not an integral constant expression}}

  constexpr int g() {
    int x = 0;
    int *p = &x;
    try {
      throw &p;
    } catch (const int **) {
      return 1;
    } catch (...) {
      return 2;
    }
    return 0;
  }
  static_assert(g() == 2);

  constexpr int constPtr() {
    try {
      throw (const void*)nullptr;
    } catch(void*) {
      return 1;
    } catch(...) {
      return 2;
    }
    return -1;
  }
  static_assert(constPtr() == 2);

  /// cv void* only catches object pointers with an at most as qualified
  /// pointee.
  constexpr int toConstVoid() {
    int x = 0;
    try {
      throw &x;
    } catch (const void *) {
      return 1;
    } catch (...) {
      return 2;
    }
  }
  static_assert(toConstVoid() == 1);

  constexpr int i = 0;
  constexpr int topLevelConst() {
    try {
      throw &i;
    } catch (void *const) {
      return 1;
    } catch (...) {
      return 2;
    }
  }
  static_assert(topLevelConst() == 2);

  constexpr int volatileVoid() {
    try {
      throw (volatile int *)nullptr;
    } catch (const void *) {
      return 1;
    } catch (const volatile void *) {
      return 2;
    }
  }
  static_assert(volatileVoid() == 2);

  constexpr void fn() {}
  constexpr int funcPtr() {
    try {
      throw &fn;
    } catch (void *) {
      return 1;
    } catch (...) {
      return 2;
    }
  }
  static_assert(funcPtr() == 2);

}

namespace References1 {
  class Parent {
  public:
    int F = 10;
    constexpr int getTen() { return F; }
  };

  class Child : public Parent {
    public:
    int F = 5;
    constexpr int getFive() { return F; }

  };

  constexpr int foo() {
    try {
      throw Child{};
    } catch (Child &C) {
      return C.getFive();
    }
    return 0;
  }
  static_assert(foo() == 5);

  constexpr int nested() {
    throw Child{};
    return 1;
  };
  constexpr int foo2() {
    try {
      nested();
    } catch (Child &C) {
      return C.getFive();
    }
    return 0;
  }
  static_assert(foo2() == 5);

  constexpr int foo3() {
    try {
      throw Child{};
    } catch (Parent &P) {
      return P.getTen();
    }
    return 0;
  }
  static_assert(foo3() == 10);

  constexpr int foo4() {
    try {
      nested();
    } catch (Parent &P) {
      return P.getTen();
    }
    return 0;
  }
  static_assert(foo4() == 10);

  constexpr int foo5() {
    try {
      throw 13;
    } catch (const int &a) {
      return 25;
    }
    return -1;
  }
  static_assert(foo5() == 25);

  consteval int reference_test(const int & ref) {
      try {
          throw ref;
      } catch (const int & exc_ref) {
          if (exc_ref != ref) {
              return 3;
          } else if (&exc_ref != &ref) {
              return 2;
          }
          return 1;
      }
  }
  static_assert(reference_test(10) == 2);

  consteval bool copy_test(const int & ref) {
      try {
          throw ref;
      } catch (const int exc_ref) {
          if (exc_ref != ref) {
              return 3;
          } else if (&exc_ref == &ref) {
              return 2;
          }
          return 1;
      }
  }
  static_assert(copy_test(10) == 1);

  consteval bool conversion_test(const int & ref) {
      try {
          throw ref;
      } catch (const long exc_ref) {
          if (exc_ref != ref) {
              return 3;
          } else if (static_cast<const void *>(&exc_ref) == static_cast<const void *>(&ref)) {
              return 2;
          }
          return 4;
      } catch (int) {
          return 1;
      }
  }
  static_assert(conversion_test(10) == 1);
}

namespace References2 {
  static constexpr auto via_const_catch = 2;
  static constexpr auto via_childs_get_value = 3;
  static constexpr auto via_special_child_catch = 5;

  struct parent {
    int value;
    explicit constexpr parent(int v) noexcept: value{v} { }
    constexpr virtual int get_value() const noexcept {
      return value;
    }
    constexpr virtual ~parent() = default;
  };

  struct modifying_child: parent {
    explicit constexpr modifying_child(int v) noexcept: parent{v} { }
    constexpr int get_value() const noexcept override {
      return value * via_childs_get_value;
    }
  };

  struct ordinary_child: parent {
    explicit constexpr ordinary_child(int v) noexcept: parent{v} { }
  };

  struct special_child: parent {
    explicit constexpr special_child(int v) noexcept: parent{v} { }
  };

  consteval int test(void (*fnc)()) {
    int result = 0;
    try {
      fnc();
    } catch (special_child & sch) {
      result = sch.get_value() * via_special_child_catch;
    } catch (const special_child & sch) {
      result = sch.get_value() * via_special_child_catch * via_const_catch;
    } catch (parent & exc) {
      result = exc.get_value();
    } catch (const parent & exc) {
      result = exc.get_value() * via_const_catch;
    }
    return result;
  }

  constexpr auto r1 = test([] { throw parent{1}; });
  static_assert(r1 == 1);

  constexpr auto r2 = test([] { throw modifying_child{3}; });
  static_assert(r2 == 3 * via_childs_get_value);

  constexpr auto r3 = test([] { throw ordinary_child{5}; });
  static_assert(r3 == 5);

  constexpr auto r4 = test([] { throw special_child{17}; });
  static_assert(r4 == 17 * via_special_child_catch);
}

namespace Comma {
  constexpr int catch_it() {
    try {
      return (1, throw 2, 3); // expected-warning {{left operand of comma operator has no effect}}
    } catch (int v) {
      return v;
    }
  }
  static_assert(catch_it() == 2);
}

namespace Lifetime {
  [[noreturn]] constexpr auto create(int v) -> int {
    throw v; // expected-note {{uncaught exception of type 'int': '42'}} \
             // expected-note {{uncaught exception of type 'int': '56'}} \
             // expected-note {{uncaught exception of type 'int': '32'}} \
             // expected-note {{uncaught exception of type 'int': '4'}} \
             // expected-note {{uncaught exception of type 'int': '1'}}
  }

  constexpr int convert(int x) {
    return x;
  }

  constexpr auto value1 = convert(create(42)); // expected-error {{must be initialized by a constant expression}}


  struct wrapper {
    int value;
  };

  constexpr auto value2 = wrapper{create(56)}; // expected-error {{must be initialized by a constant expression}}
  constexpr auto value3 = wrapper(create(32)); // expected-error {{must be initialized by a constant expression}}
  constexpr auto value4 = (1,2,3,create(4)); // expected-error {{must be initialized by a constant expression}}

  constexpr int fnc() {
    const auto v = create(1);
    return v;
  }

  constexpr auto value5 = fnc(); // expected-error {{must be initialized by a constant expression}}
}

namespace TheWorst {
  constexpr int zomg() try {
    throw 12;
  } catch (int i) {
    return 13;
  }

  constexpr int c() {
    return zomg();
  }
  static_assert(c() == 13);


  struct hanaxception {
    int v;
  };

  struct checker {
    int value;
    constexpr checker(int v) try : value{v} {
      if (v > 10) {
        throw hanaxception{v};
      }
    } catch (const hanaxception h) {
    }
  };

  constexpr int test() {
    try {
      auto c = checker{11};
    } catch(...) {}
    return 42;
  }
  constexpr int constructor_test = test();
  static_assert(constructor_test == 42);
}

namespace Destructors {
  struct F {
    constexpr ~F() noexcept(false){
      throw 42; // expected-note {{uncaught exception of type 'int': '42'}}
    }
  };
  constexpr int test() {
    try {
      F f;
      return 1337;
    } catch (int i) {
      return i;
    }

    return 12;
  }
  static_assert(test() == 42);

  constexpr int test2() {
    F f;
    return 1337;
  }
  static_assert(test2() == 42); // expected-error {{not an integral constant expression}}


  constexpr int test3() {
    int n = 0;
    struct D {
      int *p;
      constexpr D(int *p) : p(p) {}
      constexpr ~D() { ++*p; }
    };
    try {
      throw D{&n};
    } catch (...) {
    } // The exception object should be destroyed here.
    return n;
  }
  static_assert(test3() == 1);

  class Base {
  public:
    int &p;
    constexpr ~Base() {
      ++p;
    }
  };

  class P : public Base {
  public:
    int &q;
    constexpr P(int &p, int &q) : Base(p), q(q) {}
    constexpr ~P() {
      ++q;
    }
  };

  constexpr int test4() {
    int p = 0;
    int q = 0;

    try {
      throw P(p, q);
    } catch (P &P) {
    } catch (Base &B) {
    }
    return (p * 10) + q;
  }

  static_assert(test4() == 11);
}

namespace Destructors2 {
  struct S {
    int &d;
    int &c;
    int &m;

    constexpr S(int& d, int &c, int &m) : d(d), c(c), m(m) {}
    constexpr ~S() { ++d; }
    constexpr S(const S& s) : d(s.d), c(s.c), m(s.m) {
      ++c;
    }
    constexpr S(S&& s) : d(s.d), c(s.c), m(s.m) {
      ++m;
    }
  };

  constexpr int inner(int &d, int &c, int &m) {
    try {
      throw S{d, c, m};
    } catch (S& s) {
      throw s; // Here is the one and only call to D::D(D&).
      // First ~D call is here.
    }
    return -1;
  }

  constexpr int outer (){
    int d = 0; // destructors
    int c = 0; // copy ctors
    int m = 0; // move ctors


    try {
      inner(d, c, m);
    } catch(S& s) {
      // Second call is here.
    }
    return (d * 100) + (c * 10) + m;
  }
  static_assert(outer() == 210);


  constexpr int inner2(int &d, int &c, int &m) {
    try {
      throw S{d, c, m};
    } catch (S& s) {
      throw;
    }
    return -1;
  }

  constexpr int outer2(){
    int d = 0; // destructors
    int c = 0; // copy ctors
    int m = 0; // move ctors


    try {
      inner2(d, c, m);
    } catch(S& s) {
      // Second call is here.
    }
    return (d * 100) + (c * 10) + m;
  }
  static_assert(outer2() == 100);

}

namespace Noexcept {
  constexpr void throw_exception_here() noexcept(false) {
    throw 42;
  }

  constexpr int test() noexcept {
    throw_exception_here(); // expected-note {{uncaught exception in noexcept function}}
    return 42;
  }
  constexpr int value = test(); // expected-error {{must be initialized by a constant expression}} \
                                // expected-note {{in call to}}

  /// No handler matches: diagnosed where the exception entered the function,
  /// not at the try statement.
  constexpr int unmatchedCall() noexcept {
    try {
      throw_exception_here(); // expected-note {{uncaught exception in noexcept function}}
    } catch (float) {
    }
    return 42;
  }
  constexpr int value2 = unmatchedCall(); // expected-error {{must be initialized by a constant expression}} \
                                          // expected-note {{in call to}}

  constexpr int unmatchedThrow() noexcept {
    try {
      try {
        throw 1; // expected-note {{uncaught exception in noexcept function}}
      } catch (char) {
      }
    } catch (float) {
    }
    return 42;
  }
  constexpr int value3 = unmatchedThrow(); // expected-error {{must be initialized by a constant expression}} \
                                           // expected-note {{in call to}}
}

namespace Move {
  struct foo {
    int value;
    constexpr foo(int v): value{v} {}
    constexpr foo(foo && other): value{other.value + 1} {}
    constexpr int get() const {
        return value;
    }
  };

  consteval int testMove() {
      try {
          throw std::move(foo{1});
      } catch (const foo & f) {
          return f.get();
      }
      return 8;
  }
  static_assert(testMove() == 2);
}

#if 0
namespace UncaughtExceptions {
  constexpr int foo() {
    try {
      throw 42;
    } catch (...) {
      return __builtin_uncaught_exceptions();
    }
    return -1;
  }
  static_assert(foo() == 0);

  struct F{
    constexpr ~F() {
      if (__builtin_uncaught_exceptions() != 0) {
        __builtin_abort(); // expected-note {{subexpression not valid in a constant expression}}
      }
    }
  };
  constexpr int foo2() {

    try {
      F f; // expected-note {{in call to}}
      throw 42;
    } catch (...) {
      return 0;
    }

    return -1;
  }
  static_assert(foo2() == 0); // expected-error {{not an integral constant expression}} \
                              // expected-note {{in call to}}

  constexpr int foo3() {
    try {
      throw 42;
    } catch (int) {
      return __builtin_uncaught_exceptions();
    }
    return -1;
  }
  static_assert(foo3() == 0);
}
#endif

namespace Uncaught2 {
  class E : std::exception {
    constexpr const char *what() const noexcept {
      return "SOME EXCEPTION WHADDAYAKNOW";
    }
  };
  constexpr int foo() {
    // FIXME: Call what() instead(?)
    throw E(); // expected-note {{uncaught exception of type 'E': '&E()'}}
    return 1;
  }
  static_assert(foo() == 1); // expected-error {{static assertion expression is not an integral constant expression}}


}

namespace UnusualTypes {
  constexpr int foo1() {
    throw (int[]){1,2,3}; // expected-note {{uncaught exception of type 'int *': '&(int[3]){1, 2, 3}[0]'}}
    return 1;
  }
  static_assert(foo1() == 1); // expected-error {{not an integral constant expression}}


  constexpr int foo2() {
    throw 1i; // expected-note {{uncaught exception of type '_Complex int': '&1i'}}
    return 1;
  }
  static_assert(foo2() == 1); // expected-error {{not an integral constant expression}}
}

namespace VirtCallOnException {
  struct A {
    virtual constexpr int getNumber()const  { return 10; }
  };
  struct B : A {};
  struct C : B {
    constexpr int getNumber() const override {
      return 100;
    }
  };

  constexpr int foo() {
    try {
      throw C{};
    } catch (A& a) {
      return a.getNumber();
    }
    return 1;
  }
  static_assert(foo() == 100);

}

namespace VirtCall {
  struct A {
    virtual constexpr int getNumber()const  { return 10; }
  };
  struct B : A {};
  struct C : B {
    constexpr int getNumber() const override {
      return 100;
    }
  };

  constexpr void nested() {
    throw C{};
  }

  struct F {
    constexpr virtual int foo() {
      throw C{};
      return 0;
    }
  };

  constexpr int foo() {
    try {
      F f;
      f.foo();
    } catch (A& a) {
      return a.getNumber();
    }
    return 1;
  }
  static_assert(foo() == 100);
}

namespace Variadic {
  constexpr void variadic(...) {
    throw 123;
  }
  constexpr int foo() {
    try {
      variadic(1,2,3,4);
    } catch (int a) {
      return a;
    }
    return 1;
  }
  static_assert(foo() == 123);
}

namespace StmtExpr {
  constexpr int foo() {
    try {
    return  ({
       int a = 123;
       throw 100; // expected-note {{this use of statement expressions is not supported in a constant expression}}
       12;
       })
      == 12;
    } catch (int) {
      return 200;
    }

    return -1;
  }
  static_assert(foo() == 200); // expected-error {{not an integral constant expression}} \
                               // expected-note {{in call to}}
}

namespace TryBody {
  constexpr int t() {
    throw 100;
  };

  constexpr int test() try {
    t();
    return 1;
  } catch (...) {

    return 20;
  }
  static_assert(test() == 20);
}

namespace ReThrow {
  constexpr int t() {
    throw 100;
  };

  constexpr int test() {
    try {
      t();
      return 1;
    } catch (...) {
      throw;
      return -4;
    }
    return -10;
  }
  constexpr int test2() {
    try {
      test();
    } catch (int a) {
      return a;
    }
    return -1;
  }
  static_assert(test2() == 100);


  constexpr int test3() {
    throw; // expected-note {{rethrow with no active exception}}
  }
  static_assert(test3() == 100); // expected-error {{static assertion expression is not an integral constant expression}} \
                                 // expected-note {{in call to}}

  constexpr int test4() {
    try {
      throw 100; // expected-note {{uncaught exception of type 'int': '100'}}
    } catch(int) {
      throw;
    }
  }
  static_assert(test4() == 100); // expected-error {{static assertion expression is not an integral constant expression}}
}

namespace PointerInThrownValue {
  /// Used to crash because of lifetime issues between the Pointer
  /// saved in ThrownValue and the InterpState.
  struct P    {};
  struct C : P{
    constexpr C() {}
  };
  constexpr int foo() {

      try {
      } catch (int e) {
      }

    try {
      auto thrower = []() { throw C(); };
      thrower();
    } catch (const P&) {
      return 100;
    }

    return -1;
  }
  static_assert(foo() == 100);
}

namespace CatchAfterCallWithExceptionAlreadySet {
  struct P {};
  struct C : P{
    constexpr C() {}
  };
  constexpr int foo() {

      try {
        throw 42;
      } catch (int e) {
      }
    try {
      auto thrower = []() { throw C(); };
      thrower();
    } catch (const P&) {
      return 100;
    }

    return -1;
  }
}

namespace PtrIntoLocal {
  constexpr int foo() {
    try {
      throw "help";
    } catch (const char *p) {
      return (int)p[2];
    }
    return -1;
  }
  static_assert(foo() == 'l');
}

namespace NestedTry {
  constexpr int func(int n, int m) {
    return 10;
  }
  constexpr int foo() {
    try {
      int a;
      a = 10;
      try {
        int b;
        b = 20;
        func(10, ({throw 30; 20;})); // expected-note {{this use of statement expressions is not supported in a constant expression}}
        throw b;


      } catch(...) {
        throw;
      }
    } catch(int x) {
      return x;
    }
    return -1;
  }
  static_assert(foo() == 30); // expected-error {{not an integral constant expression}} \
                              // expected-note {{in call to}}

}

namespace ThrowWithActiveException {
  struct S {
    constexpr ~S() noexcept(false) {
      throw 2; // expected-note {{throw while another exception is already active}}
    }
  };

  constexpr int f() {
    try {
      S s;
      throw 1; // expected-note {{currently active exception thrown here}}
    } catch (...) {
    }
    return 0;
  }
  static_assert(f() == 0); // expected-error {{not an integral constant expression}} \
                           // expected-note {{in call to}}
}

namespace DifferentCastAfterRethrow {
  struct A {};
  struct B : A {};
  struct C : B {};

  constexpr void a() {
    throw C{};
  };
  constexpr void b() {
    try {
      a();
    } catch (A) {
      throw;
    }
  }
  constexpr int c() {
    try {
      b();
    } catch (B) {
      return 10;
    } catch (...) {
      return -2;
    }
    return -1;
  }
  static_assert(c() == 10);
}

namespace MemberPointers {
  struct S {
    int m, n;
  };
  // constexpr int S::*pm = &S::m;
  constexpr int S::* foo() {
    try {
      throw &S::m;
    } catch (int S::* pm) {
      return pm;
    }
    return nullptr;
  }
  static_assert(foo() == &S::m);

  constexpr int S::* foo2() {
    try {
      throw &S::m;
    } catch (int S::* &pm) {
      return pm;
    }
    return nullptr;
  }
  static_assert(foo2() == &S::m);

  /// Here, we catch the null pointer as a reference-to-member-pointer.
  /// [except.handle]p3 only allows this for const references, but GCC and
  /// Clang (at runtime and GCC also at compile time) accept it and bind pm to a
  /// null member pointer; we do the same.
  constexpr int S::* foo3() {
    try {
      throw nullptr;
    } catch (int S::* &pm) {
      return pm;
    }
    return &S::m;
  }
  static_assert(foo3() == nullptr);
}

namespace FunctionPointers {
#define fold(x) (__builtin_constant_p(x) ? (x) : (x))
  extern int zomg();

  constexpr int foo() {
    try {
      throw &zomg;
    } catch (int (*)()) {
      return 2;
    } catch (const int ) {
      return 0;
    }
    return -1;
  }
  static_assert(foo() == 2);

  /// void* doesn't catch function pointers.
  constexpr int foo2() {
    try {
      throw &zomg;
    } catch (void* p) {
      return 1;
    } catch (...) {
      return 2;
    }
    return -1;
  }
  static_assert(foo2() == 2);


  extern int zomg2() noexcept;
  constexpr int foo3() {
    try {
      throw &zomg;
    } catch ( int (*)()) {
      return 13;
    }
    return -1;
  }
  static_assert(foo3() == 13);

  constexpr int foo4() {
    try {
      throw &zomg2;
    } catch ( int (*)() noexcept) {
      return 13;
    }
    return -1;
  }
  static_assert(foo4() == 13);

  constexpr int foo5() {
    try {
      throw &zomg; // expected-note {{uncaught exception of type 'int (*)()': '&zomg'}}
    } catch ( int (*) () noexcept ) {
      return 13;
    }
    return -1;
  }
  static_assert(foo5() == 0); // expected-error {{not an integral constant expression}}

  constexpr int intfunc() { return 1; }
  constexpr int foo6() {
    try {
      throw &intfunc;                 /// int (*)()
    } catch (void (*)(int)) {
      return 1;
    } catch (int (*)()) {
      return 2;
    }
    return 0;
  }
  static_assert(foo6() == 2);



}

namespace CopCtors {
  struct S {
    int &ConstCC;
    int &CC;

    constexpr S(int &CC, int &ConstCC) : CC(CC), ConstCC(ConstCC) {}

    constexpr S(const S& s) :CC(s.CC), ConstCC(s.ConstCC) {
      ++ConstCC;
    }
    constexpr S(S& s) :CC(s.CC), ConstCC(s.ConstCC) {
      ++CC;
    }
  };

  constexpr int foo() {
    int CopyCtorCalled = 0;
    int ConstCopyCtorCalled = 0;
    try {
      throw S(CopyCtorCalled, ConstCopyCtorCalled);
    } catch (S) {
    }
    return CopyCtorCalled + (ConstCopyCtorCalled * 10);
  }
  static_assert(foo() == 1);

  constexpr int foo2() {
    int CopyCtorCalled = 0;
    int ConstCopyCtorCalled = 0;
    auto M = S(CopyCtorCalled, ConstCopyCtorCalled);
    try {
      throw M;
    } catch (S) {
    }
    return CopyCtorCalled + (ConstCopyCtorCalled * 10);
  }
  static_assert(foo2() == 2);

  constexpr int foo3() {
    int CopyCtorCalled = 0;
    int ConstCopyCtorCalled = 0;

    const auto M = S(CopyCtorCalled, ConstCopyCtorCalled);
    try {
      throw M;
    } catch (S) {
    }

    return CopyCtorCalled + (ConstCopyCtorCalled * 10);
  }
  static_assert(foo3() == 11);

  struct E {
    bool copied = false;
    constexpr E(int) {}
    constexpr E(const E&) { copied = true; }
  };
  constexpr int f() try {
    throw E(1);
  } catch (E e) {
    return e.copied ? 42 : 0;
  }
  static_assert(f() == 42);
}

namespace CopyCtors2 {
  struct S {
    int &ConstCC;
    int &ConstVolatileCC;
    int &VolatileCC;
    int &CC;

    constexpr S(int &CC, int &ConstCC, int &ConstVolatileCC, int &VolatileCC) : CC(CC), ConstCC(ConstCC), ConstVolatileCC(ConstVolatileCC), VolatileCC(VolatileCC) {}
    constexpr S(S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      ++CC;
    }
    constexpr S(const S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      ++ConstCC;
    }
    constexpr S(const volatile S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      ++ConstVolatileCC;
    }
    constexpr S(volatile S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      ++VolatileCC;
    }
  };

  constexpr int foo1() {
    int CopyCtorCalled = 0;
    int ConstCopyCtorCalled = 0;
    int ConstVolatileCopyCtorCalled = 0;
    int VolatileCopyCtorCalled = 0;

    auto M = S(CopyCtorCalled, ConstCopyCtorCalled, ConstVolatileCopyCtorCalled, VolatileCopyCtorCalled);
    try {
      throw M;
    } catch (S) {
    }

    return (VolatileCopyCtorCalled * 1000) + (ConstVolatileCopyCtorCalled * 100) + (ConstCopyCtorCalled * 10) + CopyCtorCalled;
  }
  static_assert(foo1() == 2);

  constexpr int foo2() {
    int CopyCtorCalled = 0;
    int ConstCopyCtorCalled = 0;
    int ConstVolatileCopyCtorCalled = 0;
    int VolatileCopyCtorCalled = 0;

    const auto M = S(CopyCtorCalled, ConstCopyCtorCalled, ConstVolatileCopyCtorCalled, VolatileCopyCtorCalled);
    try {
      throw M;
    } catch (S) {
    }
    return (VolatileCopyCtorCalled * 1000) + (ConstVolatileCopyCtorCalled * 100) + (ConstCopyCtorCalled * 10) + CopyCtorCalled;
  }
  static_assert(foo2() == 11);
}

/// There is no copy ctor taking a const parameter, so we have no exact match for the qualifiers of the thrown value. However, there is one taking a const volatile, so we pick that one.
/// This matches GCC's behavior, except that gcc errors because of the volatile read.
namespace CopyCtors3 {
  struct S {
    int &ConstCC;
    int &ConstVolatileCC;
    int &VolatileCC;
    int &CC;

    constexpr S(int &CC, int &ConstCC, int &ConstVolatileCC, int &VolatileCC) : CC(CC), ConstCC(ConstCC), ConstVolatileCC(ConstVolatileCC), VolatileCC(VolatileCC) {}
    constexpr S(S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      ++CC;
    }
    // constexpr S(const S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      // ++ConstCC;
    // }
    constexpr S(volatile S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      ++VolatileCC;
    }
    constexpr S(const volatile S& s) :CC(s.CC), ConstCC(s.ConstCC), ConstVolatileCC(s.ConstVolatileCC), VolatileCC(s.VolatileCC) {
      ++ConstVolatileCC;
    }
  };

  constexpr int foo3() {
    int CopyCtorCalled = 0;
    int ConstCopyCtorCalled = 0;
    int ConstVolatileCopyCtorCalled = 0;
    int VolatileCopyCtorCalled = 0;

    const auto M = S(CopyCtorCalled, ConstCopyCtorCalled, ConstVolatileCopyCtorCalled, VolatileCopyCtorCalled);
    try {
      throw M;
    } catch (S) {
    }

    return (VolatileCopyCtorCalled * 1000) + (ConstVolatileCopyCtorCalled * 100) + (ConstCopyCtorCalled * 10) + CopyCtorCalled;
  }
  static_assert(foo3() == 101);
}

namespace QualificationConversion {
  constexpr int foo() {
    int a = 100;
    try {
      throw &a;
    } catch ( const int *k) {
      return *k;
    }
    return -1;
  }
  static_assert(foo() == 100);

  constexpr int foo2() {
    const int a = 100;
    try {
      throw &a;
    } catch ( const int *k) {
      return *k;
    }
    return -1;
  }
  static_assert(foo2() == 100);


  constexpr int foo3() {
    const int a = 100;
    try {
      throw &a; // expected-note {{uncaught exception of type 'const int *': '&a'}}
    } catch (int *k) {
      return *k;
    }
    return -1;
  }
  static_assert(foo3() == -1); // expected-error {{not an integral constant expression}}

}

namespace EvalEmitter {
  int add(int a, int b) { return a + b; }
  int f(int x) {
    return add(({
      try { x = 1; } catch (...) { x = 2; }
      x;
    }), 0) + 1;
  }
}

namespace CatchOffsetRethrow {
  struct A { int a = 1; };
  struct B { int b = 2; };
  struct C : A, B { int c = 3;};
  constexpr int f() try {
    try {
      throw C{};
    } catch (B &) {
      throw;
    };
  } catch (C c) {
    return c.c;
  }
  static_assert(f() == 3);
}

namespace RethrowNoActiveException {
  constexpr int f() try {
    try {
      throw 1;
    } catch (int) {
    }
    throw; // expected-note {{rethrow with no active exception}}
  } catch (int) {
    return 42;
  }
  static_assert(f() == 42); // expected-error {{not an integral constant expression}} \
                            // expected-note {{in call to}}

}

namespace Cleanup {
  struct D {
    int *r;
    constexpr ~D() { ++*r; }
  };
  constexpr void g(int &n) {
    try {
      throw D{&n};
    } catch (...) {
      return;
    }
  }
  constexpr int ret_in_handler() {
    int n = 0;
    g(n);
    return n;
  }
  static_assert(ret_in_handler() == 1);


  constexpr int destroy_twice() {
    int n = 0;
    try { throw D{&n}; } catch (...) {}
    try { throw 1; } catch (...) {}
    return n;
  }
  static_assert(destroy_twice() == 1);
}

namespace Const {
  constexpr int foo() {
    try {
      throw 10;
    } catch (int m) {
      ++m;
      return m;
    }
    return -1;
  }
  static_assert(foo() == 11);

  constexpr int foo2() {
    try {
      throw 10;
    } catch (const int m) {
      ++((int&)m); // expected-note {{modification of object of const-qualified type 'const int' is not allowed in a constant expression}}
      return m;
    }
    return -1;
  }
  static_assert(foo2() == 11); // expected-error {{not an integral constant expression}} \
                               // expected-note {{in call to}}
}

namespace Mutable {
  struct S {
    mutable int m;
  };
  constexpr int foo() {
    try {
      throw S{10};
    } catch (S& s) {
      return s.m;
    }
    return -1;
  }
  static_assert(foo() == 10);
}

namespace Scope1 {
  struct Inc {
    int &m;
    int v;
    constexpr Inc(int &m, int v = 1) : m(m), v(v) {}
    constexpr ~Inc() { m += v; }
  };

  constexpr int f() {
    int m = 10;
    try {

      {
        Inc _(m,3);
        {
          Inc aaa(m);
          throw 12;
        }
      }

    } catch (int) {
      return m;
    }
    return -100;
  }
  static_assert(f() == 14);
}

namespace Scope2 {
  struct Inc {
    int &m;
    int v;
    constexpr Inc(int &m, int v = 1) : m(m), v(v) {}
    constexpr ~Inc() { m += v; }
  };

  /// We have to copy the value of m into the exception object _before_ calling local destructors that might modify it.
  constexpr int f() {
    int m = 10;
    try {
      {
        Inc _(m,3);
        {
          Inc aaa(m);
          throw m;
        }
      }
    } catch (int k) {
      return k;
    }

    return -100;
  }
  static_assert(f() == 10);
}

namespace Scope3 {
  struct Inc {
    int &m;
    int v;
    constexpr Inc(int &m, int v = 1) : m(m), v(v) {}
    constexpr ~Inc() { m += v; }
  };
  constexpr int g() {
    int m = 10;
    try {
      Inc _(m);
      {
        Inc _(m);
        throw 12;
      }
    } catch (int) {
      return m;
    }
  }
  static_assert(g() == 12);
}

namespace Lifetime {
  constexpr int foo() {
    int *p;
    try {
      int m = 10; // expected-note {{declared here}}
      p = &m;
      throw 10;
    } catch(int) {
      return *p; // expected-note {{read of object outside its lifetime is not allowed in a constant expression}}
    }

    return -10;
  }
  static_assert(foo() == 10); // expected-error {{not an integral constant expression}} \
                              // expected-note {{in call to}}
}

namespace LifetimeCall {
  constexpr void t() { throw 1; }

  constexpr int foo() {
    int *p;
    try {
      int m = 10; // expected-note {{declared here}}
      p = &m;
      t();
    } catch(int) {
      return *p; // expected-note {{read of object outside its lifetime is not allowed in a constant expression}}
    }

    return -10;
  }
  static_assert(foo() == 10); // expected-error {{not an integral constant expression}} \
                              // expected-note {{in call to}}
}

namespace CallPtr {
  constexpr int zomg() noexcept {
    throw 'a'; // expected-note {{uncaught exception in noexcept function}}
    return 1;
  }
  constexpr int test1() {
    auto c = &zomg;
    return c(); // expected-note {{in call to}}
  }
  static_assert(test1() == 1); // expected-error {{not an integral constant expression}} \
                               // expected-note {{in call to}}

  constexpr int zomg2() noexcept {
    try {
      throw 'a';
    } catch (char) {
      return 3;
    }
    return 1;
  }
  constexpr int test2() {
    auto c = &zomg2;
    return c();
  }
  static_assert(test2() == 3);

  constexpr int zomg3() {
    throw 'a';
    return 1;
  }
  constexpr int test3() {
    auto c = &zomg3;
    try {
      return c();
    } catch (char) {
      return 10;
    }
    return -1;
  }
  static_assert(test3() == 10);
}

namespace ThrowInCtor {
  struct S {
    constexpr S() {
      throw 12;
    }
    constexpr S(int) {}
  };

  constexpr int foo() {
    S{2};
    try {
      S{};
    } catch(int) {
      return 1;
    }
    return 2;
  }
  static_assert(foo() == 1);
}

namespace NoLeakHere {
  struct bytes {
    using size_t = unsigned int;
    unsigned char d[4];

    constexpr unsigned char operator[](size_t index) {
      return d[index]; // expected-note {{read of uninitialized object}}
    }
  };
  constexpr auto f = []() constexpr {
    constexpr struct { unsigned short b1; unsigned char b0;  } B = {0xc0ff, 0xee};
    return __builtin_bit_cast(bytes, B);
  };
  constexpr auto _bad = f()[3]; // expected-error {{initialized by a constant expression}} \
                                // expected-note {{in call to}} \
                                // expected-note {{temporary created here}}
}

namespace CatchScopeDestroy {
  struct S {
    int *p;
    int inc = 1;
    constexpr S(int *p) : p(p) {}
    constexpr S(const S &o) : p(o.p), inc(10) {}
    constexpr ~S() { *p += inc; }
  };

  constexpr int fallOff() {
    int n = 0;
    try {
      throw S{&n};
    } catch (S s) {
    }
    return n;
  }
  static_assert(fallOff() == 11);

  constexpr void ret(int &n) {
    try {
      throw S{&n};
    } catch (S s) {
      return;
    }
  }
  constexpr int viaReturn() {
    int n = 0;
    ret(n);
    return n;
  }
  static_assert(viaReturn() == 11);
}

namespace ThrowingCtorInitializers {
  constexpr int thrower() { throw 1; }

  struct InitThrows {
    int m;
    constexpr InitThrows(bool &c) try : m(thrower()) {
    } catch (...) {
      c = true;
    }
  };
  constexpr bool initCaught() {
    bool c = false;
    try {
      InitThrows a(c);
    } catch (...) {
    }
    return c;
  }
  static_assert(initCaught());

  /// Catch handlers in ctors need to rethrow at the end.
  struct BodyThrows {
    constexpr BodyThrows() try {
      throw 1;
    } catch (...) {
    }
  };
  constexpr int bodyRethrows() {
    try {
      BodyThrows b;
    } catch (int) {
      return 12;
    }
    return 0;
  }
  static_assert(bodyRethrows() == 12);

}

namespace ThrowingDtors {
  struct S {
    constexpr ~S() noexcept(false) {
      throw -1;
    }
  };

  struct F {
    S s;

    constexpr ~F() try {
      // Field is destroyed.
    } catch(...) {
      return;
    }
  };

  constexpr int test() {
    {
      F f;
    }
    return 12;
  }
  static_assert(test() == 12);

  struct DtorThrows {
    constexpr ~DtorThrows() noexcept(false) try {
      throw 1;
    } catch (...) {
    }
  };
  constexpr int dtorRethrows() {
    try {
      DtorThrows d;
    } catch (int) {
      return 1;
    }
    return 0;
  }
  static_assert(dtorRethrows() == 1);

}

namespace NestedException {
  struct E { int x; };
  struct F {};

  /// Inner exception must not destroy the outer one.
  constexpr int innerInHandler() {
    try {
      throw E{5};
    } catch (E &e) {
      try {
        throw F();
      } catch (F &) {
      }
      return e.x;
    }
    return 0;
  }
  static_assert(innerInHandler() == 5);

  /// Outer exception is still rethrowable after inner one is handled.
  constexpr int rethrowAfterInner() {
    try {
      try {
        throw E{7};
      } catch (E &) {
        try {
          throw F();
        } catch (F &) {
        }
        throw;
      }
    } catch (E &e) {
      return e.x;
    }
    return 0;
  }
  static_assert(rethrowAfterInner() == 7);

  /// Throw and catch inside a destructor run during unwinding.
  struct G {
    constexpr ~G() {
      try {
        throw 1;
      } catch (int) {
      }
    }
  };
  constexpr int throwDuringUnwind() {
    try {
      G g;
      throw E{3};
    } catch (E &e) {
      return e.x;
    }
    return 0;
  }
  static_assert(throwDuringUnwind() == 3);
}

namespace DestroyedException {
  constexpr int foo() {
    int *p;
    try {
      throw 12; // expected-note {{declared here}}
    } catch (int& s) {
        p = &s;
    }
    *p = 10; // expected-note {{assignment to object outside its lifetime}}
    return 0;
  }
  static_assert(foo() == 0); // expected-error {{not an integral constant expression}} \
                             // expected-note {{in call to}}
}

namespace ExceptionDoubleDestroy {
  constexpr int f() {
    try {
      throw 1;
    } catch (...) {
      try {
        throw;
      } catch (...) {
      }
    }
    return 0;
  }
  static_assert(f() == 0);
}

namespace RethrowCleanup {
  struct Inc {
    int &a;
    constexpr Inc(int &a) : a(a) {}
    constexpr ~Inc() { ++a; }
  };

  constexpr int f() {
    int a = 0;
    try {
      throw 1;
    } catch (...) {
      try {
        Inc I(a);
        throw;
      } catch (...) {
      }
    }
    return a;
  }
  static_assert(f() == 1);
}

namespace {
constexpr void g() { throw 2; }
constexpr int f() {
  try {

    try {
      throw 1;
    } catch (int) {
      g();
    }

  } catch (int a) {
    return a;
  }
  return 0;
}
static_assert(f() == 2);
}


namespace RethrowInCallee {
  constexpr void rethrow() { throw; }
  constexpr int f() {
    try {

      try {
        throw 1;
      } catch (...) {
        rethrow();
        return 10;
      }

    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(f() == 1);
}

namespace ReplaceException {
  constexpr void replace() { try { throw; } catch (...) { throw 2; } }
  constexpr int g() {
    try {
      try { throw 1; }
      catch (...) { replace(); return 10; }
    } catch (int i) { return i; }
    return 0;
  }
  static_assert(g() == 2);
}

namespace SwallowException {
  constexpr void swallow() {
    try {
      throw;
    } catch (...) {
    }
  }
  constexpr int h() {
    try {
      throw 1;
    } catch (...) {
      swallow();
      return 1;
    }
    return 0;
  }
  static_assert(h() == 1);
}

namespace Rethrow2 {
  constexpr void rethrow() {
    throw;
  }
  constexpr int f() {
    try {
      try {
        throw 1;
      } catch (...) {
        rethrow();
        return 10;
      }

    } catch (int i) {
      return i;

    }
    return 0;
  }
  static_assert(f() == 1);
}

/// A nested handler catching the rethrown exception must not end its lifetime.
namespace SwallowThenUse {
  struct E {
    int *Dtors;
    int V;
    constexpr ~E() { ++*Dtors; }
  };
  constexpr void swallow() {
    try { throw; } catch (...) {}
  }

  constexpr int f() {
    try {
      throw 1;
    } catch (int &e) {
      swallow();
      return e;
    }
    return 0;
  }
  static_assert(f() == 1);

  constexpr int g() {
    int Dtors = 0;
    int V = 0;
    try {
      throw E{&Dtors, 5};
    } catch (E &e) {
      swallow();
      V = e.V;
    }
    return V * 10 + Dtors;
  }
  static_assert(g() == 51);
}

/// Rethrows exiting several handlers.
namespace RethrowNestedHandlers {
  // Rethrow from a handler nested in a handler of the same exception.
  constexpr int f() {
    try {
      try { throw 1; }
      catch (int &) { try { throw; } catch (...) { throw; } }
    } catch (int i) { return i; }
    return 0;
  }
  static_assert(f() == 1);

  struct E {
    int *Dtors;
    int V;
    constexpr ~E() { ++*Dtors; }
  };

  // Outer handler's different exception is destroyed when the inner rethrow exits it.
  constexpr int g() {
    int DA = 0, DB = 0, V = 0;
    try {
      try { throw E{&DA, 1}; }
      catch (E &) {
        try { throw E{&DB, 2}; }
        catch (E &) { throw; }
      }
    } catch (E &e) { V = e.V; if (DA != 1 || DB != 0) return -1; }
    return V * 100 + DA * 10 + DB;
  }
  static_assert(g() == 211);

  // Function-try-block: by-value catch param destroyed before implicit rethrow.
  struct S {
    int X;
    constexpr S(int *D) try : X(0) { throw E{D, 3}; } catch (E e) {}
  };
  constexpr int h() {
    int D = 0;
    try { S s(&D); } catch (E &e) { if (D != 1) return -1; }
    return D;
  }
  static_assert(h() == 2);
}

/// No handler matches; locals outside the try must still be destroyed.
namespace UnmatchedTryOuterDtor {
  struct S {
    int *p;
    constexpr ~S() { ++*p; }
  };
  constexpr int f(int &n) {
    S outer{&n};
    try {
      throw 1;
    } catch (float) {}
    return 0;
  }
  constexpr int test() {
    int n = 0;
    try {
      f(n);
    } catch (int) {}
    return n;
  }
  static_assert(test() == 1);

  /// Same, but propagating from a call and through nested try blocks.
  constexpr void thrower() { throw 1; }
  constexpr int nested() {
    int n = 0;
    try {
      S a{&n};
      try {
        S b{&n};
        try {
          thrower();
        } catch (float) {}
      } catch (char) {}
    } catch (int) {}
    return n;
  }
  static_assert(nested() == 2);
}

/// Like ThrowWithActiveException, but the first exception comes from a call.
namespace ThrowWithActiveExceptionFromCall {
  struct S {
    constexpr ~S() noexcept(false) {
      throw 2; // expected-note {{throw while another exception is already active}}
    }
  };
  constexpr void g() {
    throw 1; // expected-note {{currently active exception thrown here}}
  }
  constexpr int f() {
    try {
      S s;
      g();
    } catch (...) {
    }
    return 0;
  }
  static_assert(f() == 0); // expected-error {{not an integral constant expression}} \
                           // expected-note {{in call to}}
}

namespace DeleteThrowingDtor {
  struct T {
    constexpr ~T() noexcept(false) { throw 1; }
  };
  struct S {
    int *p;
    constexpr ~S() { ++*p; }
  };
  constexpr void h() {}

  /// The exception escapes the delete-expression; 'h()' isn't reached.
  constexpr int single() {
    try {
      T *p = new T;
      delete p;
      h();
      return 0;
    } catch (int i) {
      return i;
    }
    return 2;
  }
  static_assert(single() == 1);

  /// Locals between the delete and the handler are destroyed.
  constexpr int unwinds() {
    int n = 0;
    try {
      S s{&n};
      T *p = new T;
      delete p;
    } catch (int) {
    }
    return n;
  }
  static_assert(unwinds() == 1);

  /// Propagates out of a function.
  constexpr void del(T *p) { delete p; }
  constexpr int fromCall() {
    try {
      del(new T);
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(fromCall() == 1);

  /// Only one element throws; the others are still destroyed.
  struct U {
    int *p;
    bool Throws;
    constexpr ~U() noexcept(false) {
      ++*p;
      if (Throws)
        throw 3; // expected-note {{throw while another exception is already active}} \
                 // expected-note {{currently active exception thrown here}}
    }
  };
  constexpr int array() {
    int n = 0;
    try {
      U *p = new U[3]{{&n, false}, {&n, true}, {&n, false}};
      delete[] p;
    } catch (int i) {
      return n * 10 + i;
    }
    return -1;
  }
  static_assert(array() == 33);

  /// Two elements throw: terminate.
  constexpr int array2() {
    int n = 0;
    try {
      U *p = new U[2]{{&n, true}, {&n, true}};
      delete[] p;
    } catch (int) {
    }
    return 0;
  }
  static_assert(array2() == 0); // expected-error {{not an integral constant expression}} \
                                // expected-note {{in call to}}
}

/// The exception object's destructor throws when its handler exits.
namespace ThrowingExceptionDtor {
  struct X {
    int v;
    constexpr ~X() noexcept(false) {
      throw 2; // expected-note {{throw while another exception is already active}}
    }
  };

  /// Propagates from the handler's end.
  constexpr int fallthrough() {
    try {
      try {
        throw X{1};
      } catch (X &) {
      }
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(fallthrough() == 2);

  /// Same, leaving the handler via return; locals outside are destroyed.
  struct S {
    int *p;
    constexpr ~S() { ++*p; }
  };
  constexpr int ret(int &n) {
    S s{&n};
    try {
      throw X{1};
    } catch (...) {
      return 5;
    }
    return 0;
  }
  constexpr int viaReturn() {
    int n = 0;
    try {
      ret(n);
    } catch (int i) {
      return n * 10 + i;
    }
    return -1;
  }
  static_assert(viaReturn() == 12);

  /// The handler exits by unwinding: terminate.
  constexpr int unwinding() {
    try {
      try {
        throw X{1};
      } catch (X &) {
        throw 3; // expected-note {{currently active exception thrown here}}
      }
    } catch (...) {
    }
    return 0;
  }
  static_assert(unwinding() == 0); // expected-error {{not an integral constant expression}} \
                                   // expected-note {{in call to}}
}

/// An initializer throws; the unconstructed object must not be destroyed.
namespace UnconstructedLocal {
  struct S {
    int *p;
    constexpr ~S() { ++*p; }
  };
  constexpr S mayThrow(int *p) {
    throw 1;
    return S{p};
  }

  constexpr int var() {
    int n = 0;
    try {
      S a = mayThrow(&n);
    } catch (...) {
    }
    return n;
  }
  static_assert(var() == 0);

  /// Locals constructed before the throwing initializer are destroyed.
  constexpr int earlier() {
    int n = 0;
    try {
      S a{&n};
      S b = mayThrow(&n);
    } catch (...) {
    }
    return n;
  }
  static_assert(earlier() == 1);

  constexpr int ref() {
    int n = 0;
    try {
      const S &r = mayThrow(&n);
    } catch (...) {
    }
    return n;
  }
  static_assert(ref() == 0);

  constexpr int discarded() {
    int n = 0;
    try {
      (void)S(mayThrow(&n));
    } catch (...) {
    }
    return n;
  }
  static_assert(discarded() == 0);
}

/// A later initializer throws; already constructed subobjects are destroyed,
/// in reverse order.
namespace PartialAggregateInit {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  constexpr S mayThrow(int *) {
    throw 1;
    return S{nullptr, 0};
  }

  struct P {
    S a, b, c;
  };
  constexpr int fields() {
    int log = 0;
    try {
      P p = {S{&log, 1}, S{&log, 2}, mayThrow(&log)};
    } catch (...) {
    }
    return log;
  }
  static_assert(fields() == 21);

  constexpr int array() {
    int log = 0;
    try {
      S arr[3] = {S{&log, 1}, S{&log, 2}, mayThrow(&log)};
    } catch (...) {
    }
    return log;
  }
  static_assert(array() == 21);

  /// Mixed with primitives and a temporary.
  struct Q {
    int i;
    S a;
    int j;
    S b;
  };
  constexpr int mixed() {
    int log = 0;
    try {
      const Q &q = {1, S{&log, 1}, 2, mayThrow(&log)};
    } catch (...) {
    }
    return log;
  }
  static_assert(mixed() == 1);

  /// Bases.
  struct B {
    S s;
  };
  struct D : B {
    S t;
  };
  constexpr int base() {
    int log = 0;
    try {
      D d = {{S{&log, 1}}, mayThrow(&log)};
    } catch (...) {
    }
    return log;
  }
  static_assert(base() == 1);

  /// Nested: the inner aggregate is complete, the outer one isn't.
  struct N {
    P p;
    S s;
  };
  constexpr int nested() {
    int log = 0;
    try {
      N n = {{S{&log, 1}, S{&log, 2}, S{&log, 3}}, mayThrow(&log)};
    } catch (...) {
    }
    return log;
  }
  static_assert(nested() == 321);

  /// The throw happens inside the inner aggregate.
  constexpr int nestedInner() {
    int log = 0;
    try {
      S arr[2][2] = {{S{&log, 1}, S{&log, 2}}, {S{&log, 3}, mayThrow(&log)}};
    } catch (...) {
    }
    return log;
  }
  static_assert(nestedInner() == 321);

  /// Array filler: the explicitly initialized element is destroyed when the
  /// filler throws.
  struct F {
    int *log;
    constexpr F(int *log) : log(log) {}
    constexpr F() : log(nullptr) { throw 1; }
    constexpr ~F() { ++*log; }
  };
  constexpr int filler() {
    int log = 0;
    try {
      F arr[4] = {F{&log}};
    } catch (...) {
    }
    return log;
  }
  static_assert(filler() == 1);

  /// Nothing throws: everything destroyed exactly once, at scope end.
  constexpr int noThrow() {
    int log = 0;
    {
      P p = {S{&log, 1}, S{&log, 2}, S{&log, 3}};
    }
    return log;
  }
  static_assert(noThrow() == 321);
}

/// A new-expression's initializer throws: constructed elements are destroyed
/// and the storage is freed ([expr.new]p26).
namespace NewInitializerThrows {
  constexpr int thrower() {
    throw 1;
    return 0;
  }

  struct T {
    int v;
    constexpr T(int v) : v(v) {}
  };
  constexpr int single() {
    try {
      T *p = new T(thrower());
      delete p;
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(single() == 1);

  constexpr int prim() {
    try {
      int *p = new int(thrower());
      delete p;
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(prim() == 1);

  constexpr int direct() {
    try {
      T *p = new T((throw 2, 1));
      delete p;
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(direct() == 2);

  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  constexpr int array() {
    int log = 0;
    try {
      S *p = new S[3]{S{&log, 1}, S{&log, 2}, {&log, thrower()}};
      delete[] p;
    } catch (int) {
    }
    return log;
  }
  static_assert(array() == 21);

  /// Runtime size: the elements built by the loop are destroyed, in reverse.
  struct U {
    int *log;
    int id;
    constexpr U(int *l, int i) : log(l), id(i) {}
    constexpr U() : log(nullptr), id(0) { throw 3; }
    constexpr ~U() { *log = *log * 10 + id; }
  };
  constexpr int runtimeFiller(int n) {
    int log = 0;
    try {
      U *p = new U[n]{{&log, 1}, {&log, 2}};
      delete[] p;
    } catch (int) {
    }
    return log;
  }
  static_assert(runtimeFiller(4) == 21);

  constexpr int runtimeCtor(int n) {
    try {
      U *p = new U[n];
      delete[] p;
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(runtimeCtor(3) == 3);

  constexpr int noThrow(int n) {
    int log = 0;
    U *p = new U[n]{{&log, 1}, {&log, 2}};
    delete[] p;
    return log;
  }
  static_assert(noThrow(2) == 21);

  /// The new-expression completed; only the later throw unwinds.
  constexpr int after() {
    T *p = nullptr;
    try {
      p = new T(1);
      thrower();
    } catch (int) {
      delete p;
      return 1;
    }
    return 0;
  }
  static_assert(after() == 1);
}

/// A constructor throws: the members constructed so far are destroyed, in
/// reverse order, and the object's own destructor isn't run.
namespace CtorThrowsMemberCleanup {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  constexpr int thrower() {
    throw 1;
    return 0;
  }

  struct C {
    S a;
    S b;
    int c;
    constexpr C(int *log) : a{log, 1}, b{log, 2}, c(thrower()) {}
  };
  constexpr int memberInit() {
    int log = 0;
    try {
      C c(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(memberInit() == 21);

  struct C2 {
    S a;
    S b;
    S c;
    constexpr C2(int *log) : a{log, 1}, b{log, 2}, c{log, thrower()} {}
  };
  constexpr int memberInit2() {
    int log = 0;
    try {
      C2 c(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(memberInit2() == 21);

  /// Default member initializers.
  struct D {
    int *log;
    S a{log, 1};
    S b{log, thrower()};
    constexpr D(int *l) : log(l) {}
  };
  constexpr int implicitInit() {
    int log = 0;
    try {
      D d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(implicitInit() == 1);

  /// The body throws.
  struct CB {
    S a;
    S b;
    constexpr CB(int *log) : a{log, 1}, b{log, 2} { throw 1; }
    constexpr ~CB() { *a.log = 99; }
  };
  constexpr int body() {
    int log = 0;
    try {
      CB c(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(body() == 21);

  /// Function-try-block: members are destroyed before the handler runs.
  struct F {
    S a;
    S b;
    constexpr F(int *log) try : a{log, 1}, b{log, thrower()} {
    } catch (...) {
      *log += 100;
    }
  };
  constexpr int fnTry() {
    int log = 0;
    try {
      F f(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(fnTry() == 101);

  constexpr int viaNew() {
    int log = 0;
    try {
      C *p = new C(&log);
      delete p;
    } catch (...) {
    }
    return log;
  }
  static_assert(viaNew() == 21);

  /// Neither normal completion nor a return from the body destroys members.
  struct R {
    S a;
    S b;
    constexpr R(int *log, bool Ret) : a{log, 1}, b{log, 2} {
      if (Ret)
        return;
    }
  };
  constexpr int noThrow(bool Ret) {
    int log = 0;
    {
      R r(&log, Ret);
    }
    return log;
  }
  static_assert(noThrow(false) == 21);
  static_assert(noThrow(true) == 21);
}

/// A constructor throws after a base was constructed: the base is destroyed,
/// after the members.
namespace CtorThrowsBaseCleanup {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  constexpr int thrower() {
    throw 1;
    return 0;
  }

  struct BB {
    S s;
  };
  struct DB : BB {
    S t;
    constexpr DB(int *log, int) : BB{{log, 1}}, t{log, (throw 1, 2)} {}
  };
  constexpr int base() {
    int log = 0;
    try {
      DB d(&log, 0);
    } catch (...) {
    }
    return log;
  }
  static_assert(base() == 1);

  struct B1 {
    S s;
    constexpr B1(int *log) : s{log, 1} {}
  };
  struct B2 {
    S s;
    constexpr B2(int *log) : s{log, thrower()} {}
  };
  struct D2 : B1, B2 {
    constexpr D2(int *log) : B1(log), B2(log) {}
  };
  constexpr int secondBase() {
    int log = 0;
    try {
      D2 d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(secondBase() == 1);

  struct D3 : B1 {
    S t;
    constexpr D3(int *log) : B1(log), t{log, 2} { throw 1; }
  };
  constexpr int bodyOrder() {
    int log = 0;
    try {
      D3 d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(bodyOrder() == 21);

  /// The base initializer's temporary is destroyed at the end of its
  /// full-expression, the base on the later throw.
  struct BT {
    S s;
    constexpr BT(int *log, const S &) : s{log, 1} {}
  };
  struct DT : BT {
    S t;
    constexpr DT(int *log) : BT(log, S{log, 5}), t{log, thrower()} {}
  };
  constexpr int temp() {
    int log = 0;
    try {
      DT d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(temp() == 51);
}

/// Virtual bases are destroyed last, and only by the most-derived object's
/// constructor.
namespace CtorThrowsVirtualBaseCleanup {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  constexpr int thrower() {
    throw 1;
    return 0;
  }

  struct VB {
    S s;
    constexpr VB(int *log) : s{log, 1} {}
  };
  struct DV : virtual VB {
    S t;
    constexpr DV(int *log) : VB(log), t{log, thrower()} {}
  };
  constexpr int virtMember() {
    int log = 0;
    try {
      DV d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(virtMember() == 1);

  /// Members, then non-virtual bases, then virtual bases.
  struct NB {
    S s;
    constexpr NB(int *log) : s{log, 2} {}
  };
  struct DO : virtual VB, NB {
    S t;
    constexpr DO(int *log) : VB(log), NB(log), t{log, 3} { throw 1; }
  };
  constexpr int order() {
    int log = 0;
    try {
      DO d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(order() == 321);

  struct L : virtual VB {
    constexpr L(int *log) : VB(log) {}
  };
  struct R : virtual VB {
    constexpr R(int *log) : VB(log) {}
  };
  struct Diamond : L, R {
    S t;
    constexpr Diamond(int *log) : VB(log), L(log), R(log), t{log, thrower()} {}
  };
  constexpr int diamond() {
    int log = 0;
    try {
      Diamond d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(diamond() == 1);

  /// The base subobject's constructor throws; it doesn't own the virtual base.
  struct LT : virtual VB {
    S u;
    constexpr LT(int *log) : VB(log), u{log, thrower()} {}
  };
  struct DSub : LT {
    constexpr DSub(int *log) : VB(log), LT(log) {}
  };
  constexpr int subobject() {
    int log = 0;
    try {
      DSub d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(subobject() == 1);

  struct VB2 {
    S s;
    constexpr VB2(int *log) : s{log, thrower()} {}
  };
  struct DV2 : virtual VB, virtual VB2 {
    constexpr DV2(int *log) : VB(log), VB2(log) {}
  };
  constexpr int secondVirtual() {
    int log = 0;
    try {
      DV2 d(&log);
    } catch (...) {
    }
    return log;
  }
  static_assert(secondVirtual() == 1);
}

/// Catching as a virtual base, or as a base of one.
namespace VirtualBases {
  struct A { int a = 3; };
  struct VB : A { int v = 7; constexpr virtual ~VB() {} };
  struct VD : virtual VB { int w = 1; };
  struct M : VD { int m = 2; };

  constexpr int virtCatch() {
    try { throw VD{}; } catch (VB &b) { return b.v; }
  }
  static_assert(virtCatch() == 7);

  constexpr int indirect() {
    try { throw M{}; } catch (VB &b) { return b.v; }
  }
  static_assert(indirect() == 7);

  constexpr int baseOfVirtual() {
    try { throw VD{}; } catch (A &x) { return x.a; }
  }
  static_assert(baseOfVirtual() == 3);

  constexpr int byValue() {
    try { throw VD{}; } catch (VB b) { return b.v; }
  }
  static_assert(byValue() == 7);

  constexpr int pointer() {
    VD d;
    try { throw &d; } catch (VB *b) { return b->v; }
  }
  static_assert(pointer() == 7);

  /// The pointee is a base subobject; its virtual base lives in M's layout.
  constexpr int pointerToSubobject() {
    M m;
    VD *p = &m;
    try { throw p; } catch (VB *b) { return b->v; }
  }
  static_assert(pointerToSubobject() == 7);

  constexpr int pointerBaseOfVirtual() {
    M m;
    VD *p = &m;
    try { throw p; } catch (A *x) { return x->a; }
  }
  static_assert(pointerBaseOfVirtual() == 3);
}

/// A destructor throws on a normal exit: everything not yet destroyed is
/// destroyed exactly once, including an already constructed return value.
namespace NormalExitDtorThrows {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  struct TD {
    constexpr ~TD() noexcept(false) { throw 16; }
  };

  constexpr S rv(int *log) {
    S a{log, 1};
    TD td;
    return S{log, 7};
  }
  constexpr int returnValue() {
    int log = 0;
    try {
      S s = rv(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnValue() == 71);

  constexpr S rvNoThrow(int *log) {
    S a{log, 1};
    return S{log, 7};
  }
  constexpr int returnValueNoThrow() {
    int log = 0;
    {
      S s = rvNoThrow(&log);
    }
    return log;
  }
  static_assert(returnValueNoThrow() == 17);

  constexpr int blockEnd() {
    int log = 0;
    try {
      S o{&log, 1};
      {
        TD td;
      }
    } catch (int) {
    }
    return log;
  }
  static_assert(blockEnd() == 1);

  constexpr int sameScope() {
    int log = 0;
    try {
      S a{&log, 1};
      TD td;
      S b{&log, 2};
    } catch (int) {
    }
    return log;
  }
  static_assert(sameScope() == 21);

  constexpr int breakWalk() {
    int log = 0;
    try {
      S o{&log, 1};
      for (;;) {
        S a{&log, 2};
        {
          TD td;
          S b{&log, 3};
          break;
        }
      }
    } catch (int) {
    }
    return log;
  }
  static_assert(breakWalk() == 321);

  constexpr int returnWalkImpl(int *log) {
    S o{log, 1};
    {
      TD td;
      S b{log, 3};
      return 0;
    }
  }
  constexpr int returnWalk() {
    int log = 0;
    try {
      returnWalkImpl(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnWalk() == 31);

  constexpr int use(const TD &) { return 0; }
  constexpr int temporary() {
    int log = 0;
    try {
      S a{&log, 1};
      use(TD{});
    } catch (int) {
    }
    return log;
  }
  static_assert(temporary() == 1);

  /// The exit leaves the inner try before ~TD() throws, so the inner
  /// handler doesn't catch it.
  constexpr int returnFromTryImpl(int *log) {
    S o{log, 1};
    TD td;
    try {
      S b{log, 3};
      return 0;
    } catch (...) {
      *log = -1;
    }
    return 1;
  }
  constexpr int returnFromTry() {
    int log = 0;
    try {
      returnFromTryImpl(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnFromTry() == 31);

  constexpr S rvFromTry(int *log) {
    S a{log, 1};
    TD td;
    try {
      return S{log, 7};
    } catch (...) {
      *log = -1;
    }
    return S{log, 0};
  }
  constexpr int returnValueFromTry() {
    int log = 0;
    try {
      S s = rvFromTry(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnValueFromTry() == 71);

  constexpr int breakFromTry() {
    int log = 0;
    try {
      S o{&log, 1};
      for (;;) {
        S a{&log, 2};
        TD td;
        try {
          S b{&log, 3};
          break;
        } catch (...) {
          log = -1;
        }
      }
    } catch (int) {
    }
    return log;
  }
  static_assert(breakFromTry() == 321);

  constexpr int continueFromTry() {
    int log = 0;
    try {
      S o{&log, 1};
      for (int i = 0; i < 1; ++i) {
        TD td;
        try {
          S b{&log, 3};
          continue;
        } catch (...) {
          log = -1;
        }
      }
    } catch (int) {
    }
    return log;
  }
  static_assert(continueFromTry() == 31);

  /// The return leaves the handler; the exception object is destroyed first.
  constexpr int returnFromHandlerImpl(int *log) {
    S o{log, 1};
    TD td;
    try {
      throw 1.0;
    } catch (double) {
      S b{log, 3};
      return 0;
    }
    return 1;
  }
  constexpr int returnFromHandler() {
    int log = 0;
    try {
      returnFromHandlerImpl(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnFromHandler() == 31);

  /// The return leaves two try blocks at once.
  constexpr int returnFromNestedTryImpl(int *log) {
    S o{log, 1};
    TD td;
    try {
      try {
        S b{log, 3};
        return 0;
      } catch (...) {
        *log = -1;
      }
    } catch (...) {
      *log = -2;
    }
    return 1;
  }
  constexpr int returnFromNestedTry() {
    int log = 0;
    try {
      returnFromNestedTryImpl(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnFromNestedTry() == 31);

  /// A try block's own locals are destroyed inside it.
  constexpr int tryLocal() {
    int R = 0;
    try {
      TD td;
    } catch (int) {
      R = 7;
    }
    return R;
  }
  static_assert(tryLocal() == 7);

  /// Destruction order on a return from a try: a, then td throws, then the
  /// returned object.
  constexpr S rvFromTryOrder(int *log) {
    TD td;
    S a{log, 1};
    try {
      return S{log, 7};
    } catch (...) {
      *log = -1;
    }
    return S{log, 0};
  }
  constexpr int returnValueFromTryOrder() {
    int log = 0;
    try {
      S s = rvFromTryOrder(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnValueFromTryOrder() == 17);

  /// The return stays inside the constructor's function-try-block: its
  /// handler runs after the members are destroyed, then rethrows.
  struct C {
    S m;
    constexpr C(int *log) try : m{log, 1} {
      TD td;
      S b{log, 3};
      return;
    } catch (...) {
      *log = *log * 10 + 5;
    }
  };
  constexpr int ctorTryReturn() {
    int log = 0;
    try {
      C c(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(ctorTryReturn() == 315);

  /// A destructor body throws: the members are still destroyed.
  struct DT {
    int *log;
    S m;
    constexpr ~DT() noexcept(false) { throw 16; }
  };
  constexpr int dtorThrows() {
    int log = 0;
    try {
      DT d{&log, {&log, 1}};
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(dtorThrows() == 19);

  /// The destructor's function-try-block handler runs after the members are
  /// destroyed. Falling off its end rethrows.
  struct DTry {
    int *log;
    S m;
    constexpr ~DTry() noexcept(false) try {
      TD td;
      S b{log, 3};
      return;
    } catch (...) {
    }
  };
  constexpr int dtorTryRethrow() {
    int log = 0;
    try {
      DTry d{&log, {&log, 1}};
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(dtorTryRethrow() == 319);

  /// A return in the handler doesn't rethrow.
  struct DTryReturn {
    int *log;
    S m;
    constexpr ~DTryReturn() try {
      TD td;
      S b{log, 3};
      return;
    } catch (...) {
      return;
    }
  };
  constexpr int dtorTryReturnInHandler() {
    int log = 0;
    { DTryReturn d{&log, {&log, 1}}; }
    return log;
  }
  static_assert(dtorTryReturnInHandler() == 31);

  /// A member destructor throws: the remaining members and bases are still
  /// destroyed, also when the destructor body is left by a return.
  struct B {
    int *log;
    constexpr ~B() { *log = *log * 10 + 4; }
  };
  struct TM {
    constexpr ~TM() noexcept(false) { throw 16; }
  };
  struct P : B {
    S a;
    TM t;
    S c;
    constexpr P(int *log) : B{log}, a{log, 1}, c{log, 3} {}
    constexpr ~P() noexcept(false) {}
  };
  constexpr int memberThrows() {
    int log = 0;
    try {
      P p(&log);
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(memberThrows() == 3149);

  struct P2 : B {
    S a;
    TM t;
    S c;
    constexpr P2(int *log) : B{log}, a{log, 1}, c{log, 3} {}
    constexpr ~P2() noexcept(false) {
      S x{this->a.log, 5};
      return;
    }
  };
  constexpr int memberThrowsAfterReturn() {
    int log = 0;
    try {
      P2 p(&log);
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(memberThrowsAfterReturn() == 53149);
}

/// No handler of the inner try matches and it has nothing to clean up, so
/// the enclosing try's handlers are tried.
namespace UnmatchedNested {
  constexpr int f() {
    int R = 0;
    try {
      try {
        throw 1;
      } catch (float) {
        R = -1;
      }
    } catch (int) {
      R = 5;
    }
    return R;
  }
  static_assert(f() == 5);
}

/// Once the target constructor completes, an exception from the delegating
/// constructor's body runs the destructor.
namespace DelegatingCtor {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  struct B {
    int *log;
    constexpr ~B() { *log = *log * 10 + 4; }
  };

  struct Del : B {
    S m;
    constexpr Del(int *log, int) : B{log}, m{log, 1} {}
    constexpr Del(int *log) : Del(log, 0) { throw 16; }
  };
  constexpr int bodyThrows() {
    int log = 0;
    try {
      Del d(&log);
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(bodyThrows() == 149);

  /// As a base subobject; the derived member isn't constructed yet.
  struct Derived : Del {
    S d;
    constexpr Derived(int *log) : Del(log), d{log, 5} {}
  };
  constexpr int asBase() {
    int log = 0;
    try {
      Derived x(&log);
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(asBase() == 149);

  /// The object is destroyed before the function-try-block handler runs.
  struct DelTry : B {
    S m;
    constexpr DelTry(int *log, int) : B{log}, m{log, 1} {}
    constexpr DelTry(int *log) try : DelTry(log, 0) {
      throw 16;
    } catch (...) {
      *log = *log * 10 + 6;
    }
  };
  constexpr int withTry() {
    int log = 0;
    try {
      DelTry x(&log);
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(withTry() == 1469);

  /// A return doesn't destroy the object.
  struct DelRet : B {
    S m;
    constexpr DelRet(int *log, int) : B{log}, m{log, 1} {}
    constexpr DelRet(int *log) : DelRet(log, 0) { return; }
  };
  constexpr int withReturn() {
    int log = 0;
    { DelRet x(&log); }
    return log;
  }
  static_assert(withReturn() == 14);
}

/// An element destructor throws: the remaining elements are still destroyed.
namespace ArrayDestruction {
  struct TE {
    int *log;
    int id;
    bool t;
    constexpr ~TE() noexcept(false) {
      *log = *log * 10 + id;
      if (t)
        throw 16; // #te-throw
    }
  };
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };

  constexpr int local(int T) {
    int log = 0;
    try {
      TE a[3] = {{&log, 1, T == 0}, {&log, 2, T == 1}, {&log, 3, T == 2}};
    } catch (int) {
    }
    return log;
  }
  static_assert(local(0) == 321);
  static_assert(local(1) == 321);
  static_assert(local(2) == 321);

  constexpr int multiDim(int T) {
    int log = 0;
    try {
      TE a[2][2] = {{{&log, 1, false}, {&log, 2, T == 0}},
                    {{&log, 3, T == 1}, {&log, 4, false}}};
    } catch (int) {
    }
    return log;
  }
  static_assert(multiDim(0) == 4321);
  static_assert(multiDim(1) == 4321);

  struct AM {
    TE a[3];
    constexpr ~AM() noexcept(false) {}
  };
  constexpr int member() {
    int log = 0;
    try {
      AM m{{{&log, 1, false}, {&log, 2, true}, {&log, 3, false}}};
    } catch (int) {
    }
    return log;
  }
  static_assert(member() == 321);

  constexpr void returnExitImpl(int *log) {
    S o{log, 5};
    TE a[2] = {{log, 1, false}, {log, 2, true}};
    return;
  }
  constexpr int returnExit() {
    int log = 0;
    try {
      returnExitImpl(&log);
    } catch (int) {
    }
    return log;
  }
  static_assert(returnExit() == 215);

  /// A second element throwing during unwinding terminates.
  constexpr int twoThrow() {
    int log = 0;
    try {
      TE a[2] = {{&log, 1, true}, {&log, 2, true}};
    } catch (int) {
    }
    return log;
  }
  static_assert(twoThrow() == 21); // expected-error {{not an integral constant expression}} \
                                   // expected-note {{in call to}}
  // expected-note@#te-throw {{throw while another exception is already active}}
  // expected-note@#te-throw {{currently active exception thrown here}}
}

namespace Misc {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  struct T {
    int *log;
    int id;
    constexpr T(int *log, int id, bool Throw) : log(log), id(id) {
      if (Throw)
        throw 16;
    }
    constexpr ~T() { *log = *log * 10 + id; }
  };
  constexpr bool mayThrow(bool B) {
    if (B)
      throw 16;
    return true;
  }
  constexpr int use(const S &, bool) { return 0; }

  /// An element constructor throws: the constructed elements are destroyed.
  constexpr int arrayCtor() {
    int log = 0;
    try {
      T a[3] = {{&log, 1, false}, {&log, 2, false}, {&log, 3, true}};
    } catch (int) {
    }
    return log;
  }
  static_assert(arrayCtor() == 21);

  constexpr int newArrayCtor() {
    int log = 0;
    try {
      T *p = new T[3]{{&log, 1, false}, {&log, 2, false}, {&log, 3, true}};
      delete[] p;
    } catch (int) {
    }
    return log;
  }
  static_assert(newArrayCtor() == 21);

  constexpr int newCtor() {
    int log = 0;
    try {
      T *p = new T{&log, 1, true};
      delete p;
    } catch (int) {
      return 7;
    }
    return 0;
  }
  static_assert(newCtor() == 7);

  /// Temporaries of the full-expression are destroyed.
  constexpr int fullExpr() {
    int log = 0;
    try {
      use(S{&log, 1}, mayThrow(true));
    } catch (int) {
    }
    return log;
  }
  static_assert(fullExpr() == 1);

  constexpr int conditional(bool B) {
    int log = 0;
    try {
      use(B ? S{&log, 1} : S{&log, 2}, mayThrow(true));
    } catch (int) {
    }
    return log;
  }
  static_assert(conditional(true) == 1);
  static_assert(conditional(false) == 2);

  constexpr int rangeFor() {
    int log = 0;
    try {
      S arr[2] = {{&log, 1}, {&log, 2}};
      for (const S &s : arr) {
        S x{&log, 5};
        mayThrow(s.id == 2);
      }
    } catch (int) {
    }
    return log;
  }
  static_assert(rangeFor() == 5521);

  struct E {
    int *log;
    constexpr E(int *log) : log(log) {}
    constexpr E(const E &o) : log(o.log) { *log = *log * 10 + 1; }
    constexpr ~E() { *log = *log * 10 + 2; }
  };
  /// The catch parameter is a copy, destroyed before the exception object.
  constexpr int catchByValue() {
    int log = 0;
    try {
      throw E{&log};
    } catch (E e) {
      *e.log = *e.log * 10 + 3;
    }
    return log;
  }
  static_assert(catchByValue() == 1322);

  struct P {
    S a;
    S b;
  };
  constexpr int structuredBinding() {
    int log = 0;
    try {
      auto [x, y] = P{{&log, 1}, {&log, 2}};
      mayThrow(true);
    } catch (int) {
    }
    return log;
  }
  static_assert(structuredBinding() == 21);

  constexpr int defArg(int x = (throw 3, 0)) { return x; }
  constexpr int defaultArg() {
    try {
      return defArg();
    } catch (int i) {
      return i;
    }
  }
  static_assert(defaultArg() == 3);

  constexpr int rethrowLocal() {
    int log = 0;
    try {
      try {
        throw 1;
      } catch (...) {
        S h{&log, 4};
        throw;
      }
    } catch (int i) {
      log = log * 10 + i;
    }
    return log;
  }
  static_assert(rethrowLocal() == 41);

  constexpr void inner(int *log) {
    S s{log, 1};
    throw 2;
  }
  constexpr void middle(int *log) {
    S s{log, 3};
    inner(log);
  }
  constexpr int twoFrames() {
    int log = 0;
    try {
      middle(&log);
    } catch (int i) {
      log = log * 10 + i;
    }
    return log;
  }
  static_assert(twoFrames() == 132);
}

namespace Misc2 {
  struct S {
    int *log;
    int id;
    constexpr ~S() { *log = *log * 10 + id; }
  };
  struct TD {
    constexpr ~TD() noexcept(false) { throw 16; }
  };

  /// The break leaves the inner try before ~TD() throws.
  constexpr int switchBreak() {
    int log = 0;
    try {
      S o{&log, 1};
      switch (1) {
      case 1: {
        TD td;
        try {
          S b{&log, 3};
          break;
        } catch (...) {
          log = -1;
        }
      }
      }
    } catch (int) {
    }
    return log;
  }
  static_assert(switchBreak() == 31);

  constexpr int lifetimeExtended() {
    int log = 0;
    try {
      S o{&log, 1};
      const TD &r = TD{};
      S b{&log, 3};
    } catch (int) {
    }
    return log;
  }
  static_assert(lifetimeExtended() == 31);

  constexpr int lambda() {
    int log = 0;
    try {
      [&] {
        S o{&log, 1};
        TD td;
        try {
          S b{&log, 3};
          return;
        } catch (...) {
          log = -1;
        }
      }();
    } catch (int) {
    }
    return log;
  }
  static_assert(lambda() == 31);

  /// The rethrow refers to the outer handler's exception.
  constexpr int nestedRethrow() {
    int r = 0;
    try {
      try {
        throw 1;
      } catch (int) {
        try {
          throw 2.0;
        } catch (double) {
          r += 10;
        }
        throw;
      }
    } catch (int i) {
      r += i;
    }
    return r;
  }
  static_assert(nestedRethrow() == 11);

  struct EB {
    int v;
  };
  struct ED : EB {
    constexpr ED() : EB{7} {}
  };
  constexpr int catchBase() {
    try {
      throw ED{};
    } catch (const EB &e) {
      return e.v;
    }
    return 0;
  }
  static_assert(catchBase() == 7);

  constexpr int deleteThrows() {
    struct X {
      int *log;
      constexpr ~X() noexcept(false) {
        *log = 5;
        throw 16;
      }
    };
    int log = 0;
    try {
      X *p = new X{&log};
      delete p;
    } catch (int) {
      log = log * 10 + 9;
    }
    return log;
  }
  static_assert(deleteThrows() == 59);

  /// A throw in a handler leaves it, destroying its locals.
  constexpr int throwInHandler() {
    int log = 0;
    try {
      S o{&log, 1};
      try {
        throw 1;
      } catch (int) {
        S h{&log, 2};
        throw 2;
      }
    } catch (int i) {
      log = log * 10 + i;
    }
    return log;
  }
  static_assert(throwInHandler() == 212);

  constexpr int loopExits() {
    int r = 0;
    for (int i = 0; i < 3; ++i) {
      try {
        if (i == 0)
          continue;
        if (i == 1)
          throw i;
        break;
      } catch (int) {
        r += 10;
      }
    }
    return r;
  }
  static_assert(loopExits() == 10);
}

/// An exception escaping the copy of a catch parameter terminates.
namespace CatchParamCopyThrows {
  struct C {
    constexpr C() {}
    constexpr C(const C &) {
      throw 2; // expected-note {{throw while another exception is already active}}
    }
  };
  constexpr int f() {
    try {
      try {
        throw C{}; // expected-note {{currently active exception thrown here}}
      } catch (C c) {
        return 1;
      }
    } catch (int) {
      return 2;
    }
    return 3;
  }
  static_assert(f() == 2); // expected-error {{not an integral constant expression}} \
                           // expected-note {{in call to}}
}

/// Handlers of reference-to-pointer type bind to the converted pointer.
/// Like GCC and Clang, this also applies to non-const references, even though
/// [except.handle]p3 only allows conversions for const T&.
namespace PointerRefHandlers {
  struct X { int x = 5; };
  struct B { int a = 1; };
  struct D : X, B {};
  struct VD : virtual B { int w = 1; };
  struct M : VD {};
  struct S { int i = 4; };

  constexpr int constRef() {
    D d;
    try {
      throw &d;
    } catch (B *const &bp) {
      return bp->a;
    } catch (...) {
      return 2;
    }
  }
  static_assert(constRef() == 1);

  constexpr int nonConstRef() {
    D d;
    try {
      throw &d;
    } catch (B *&bp) {
      return bp->a;
    } catch (...) {
      return 2;
    }
  }
  static_assert(nonConstRef() == 1);

  /// The pointee is a base subobject; its virtual base lives in M's layout.
  constexpr int virtualBase() {
    M m;
    VD *p = &m;
    try {
      throw p;
    } catch (B *const &bp) {
      return bp->a;
    } catch (...) {
      return 2;
    }
  }
  static_assert(virtualBase() == 1);

  constexpr int qualification() {
    int i = 3;
    try {
      throw &i;
    } catch (const int *const &p) {
      return *p;
    } catch (...) {
      return 2;
    }
  }
  static_assert(qualification() == 3);

  constexpr int voidRef() {
    int i = 0;
    try {
      throw &i;
    } catch (void *&p) {
      return p == &i;
    } catch (...) {
      return 2;
    }
  }
  static_assert(voidRef() == 1);

  constexpr int nullPtr() {
    try {
      throw nullptr;
    } catch (B *const &bp) {
      return bp == nullptr;
    } catch (...) {
      return 2;
    }
  }
  static_assert(nullPtr() == 1);

  constexpr int memberPtr() {
    S s;
    try {
      throw &S::i;
    } catch (int S::*const &mp) {
      return s.*mp;
    } catch (...) {
      return 2;
    }
  }
  static_assert(memberPtr() == 4);

  /// The converted pointer is an object with a type; bit_cast reads it.
  constexpr bool bitCast() {
    try {
      throw (int *)nullptr;
    } catch (int *&p) {
      return __builtin_bit_cast(__INTPTR_TYPE__, p) == 0; // expected-note {{bit_cast from a pointer type is not allowed in a constant expression}}
    }
  }
  static_assert(bitCast()); // expected-error {{not an integral constant expression}} \
                            // expected-note {{in call to}}
}

/// A member of an anonymous struct is destroyed when a later member
/// initializer throws.
namespace AnonStructMemberCleanup {
  struct S {
    int *p;
    constexpr S(int v) : p(new int(v)) {
      if (v == 9) {
        delete p;
        throw 1;
      }
    }
    constexpr ~S() { delete p; }
  };

  struct A {
    struct {
      S s;
    };
    S t;
    constexpr A() : s(1), t(9) {}
  };

  constexpr int f() {
    try {
      A a;
    } catch (int) {
      return 1;
    }
    return 0;
  }
  static_assert(f() == 1);

  /// Nested anonymous structs.
  struct N {
    struct {
      struct {
        S s;
      };
    };
    S t;
    constexpr N() : s(1), t(9) {}
  };

  constexpr int nested() {
    try {
      N n;
    } catch (int) {
      return 1;
    }
    return 0;
  }
  static_assert(nested() == 1);

  /// An anonymous union before the anonymous struct.
  struct U {
    union {
      int i;
    };
    struct {
      S s;
    };
    S t;
    constexpr U() : i(0), s(1), t(9) {}
  };

  constexpr int afterUnion() {
    try {
      U u;
    } catch (int) {
      return 1;
    }
    return 0;
  }
  static_assert(afterUnion() == 1);

  /// No throw: s is destroyed exactly once, by ~A().
  struct B {
    struct {
      S s;
    };
    S t;
    constexpr B() : s(1), t(2) {}
  };
  constexpr int noThrow() {
    B b;
    return *b.s.p + *b.t.p;
  }
  static_assert(noThrow() == 3);
}

namespace CopyCtorWithCleanup {
  struct Tmp { constexpr ~Tmp() {} };
  struct C {
    int v = 3;
    constexpr C() {}
    constexpr C(const C &o, Tmp = Tmp()) : v(o.v) {}
  };
  constexpr int f() { try { throw C{}; } catch (C c) { return c.v; } }
  static_assert(f() == 3);
}

/// "throw;" needs an active handler. A handler is active only once its
/// parameter is initialized ([except.handle]p8).
namespace RethrowWithoutActiveHandler {
  /// The catch parameter's copy constructor rethrows.
  struct C {
    constexpr C() {}
    constexpr C(const C &) {
      throw; // expected-note {{rethrow with no active exception}}
    }
  };
  constexpr int copyRethrows() {
    try {
      throw C();
    } catch (C c) { // expected-note {{in call to}}
      return 1;
    }
    return 0;
  }
  static_assert(copyRethrows() == 1); // expected-error {{not an integral constant expression}} \
                                      // expected-note {{in call to}}

  /// A destructor run during unwinding rethrows; the exception is in flight,
  /// not handled.
  constexpr void rethrow() {
    throw; // expected-note 2{{rethrow with no active exception}}
  }
  struct D {
    constexpr ~D() { rethrow(); } // expected-note {{in call to}}
  };
  constexpr int dtorRethrows() {
    try {
      D d; // expected-note {{in call to}}
      throw 2;
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(dtorRethrows() == 2); // expected-error {{not an integral constant expression}} \
                                      // expected-note {{in call to}}

  /// Like above, but the destructor would catch its own rethrow. The
  /// propagating exception must not be caught (and destroyed) by it.
  struct E {
    constexpr ~E() {
      try {
        rethrow(); // expected-note {{in call to}}
      } catch (...) {
      }
    }
  };
  constexpr int dtorCatchesRethrow() {
    try {
      E e; // expected-note {{in call to}}
      throw 2;
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(dtorCatchesRethrow() == 2); // expected-error {{not an integral constant expression}} \
                                            // expected-note {{in call to}}

  /// An outer handler is active, so the rethrow is valid; but the exception
  /// escapes the inner handler's parameter initialization, which terminates.
  struct C2 {
    constexpr C2() {}
    constexpr C2(const C2 &) { throw; }
  };
  constexpr int outerActive() {
    try {
      throw C2(); // expected-note {{throw while another exception is already active}}
    } catch (C2 &) {
      try {
        throw;
      } catch (C2 c) {
        return 1;
      }
    }
    return 0;
  }
  static_assert(outerActive() == 1); // expected-error {{not an integral constant expression}} \
                                     // expected-note {{in call to}}
}

/// "throw;" rethrows the currently handled exception: the one of the most
/// recently activated handler that is still active ([except.handle]p10),
/// not the newest exception.
namespace CurrentlyHandledException {
  /// Handler for 1 is active; ~S runs while 2 unwinds, rethrows 1 and
  /// catches it itself.
  struct S {
    int *Out;
    constexpr ~S() {
      try {
        throw;
      } catch (int x) {
        *Out = x;
      }
    }
  };
  constexpr int inDtor() {
    int seen = 0;
    try {
      try {
        throw 1;
      } catch (int) {
        S s{&seen};
        throw 2;
      }
    } catch (int y) {
      return seen * 10 + y;
    }
    return 0;
  }
  static_assert(inDtor() == 12);

  /// The rethrown 1 escapes ~T while 2 unwinds: terminate.
  struct T {
    constexpr ~T() noexcept(false) { throw; }
  };
  constexpr int escapes() {
    try {
      try {
        throw 1; // expected-note {{throw while another exception is already active}}
      } catch (int) {
        T t;
        throw 2; // expected-note {{currently active exception thrown here}}
      }
    } catch (int y) {
      return y;
    }
    return 0;
  }
  static_assert(escapes() == 2); // expected-error {{not an integral constant expression}} \
                                 // expected-note {{in call to}}

  /// Nested handlers of one exception: the inner handler exits, the outer one
  /// is still active.
  constexpr int nestedSame() {
    try {
      try {
        throw 3;
      } catch (int) {
        try {
          throw;
        } catch (int i) {
          if (i != 3)
            return -1;
        }
        throw;
      }
    } catch (int i) {
      return i;
    }
    return 0;
  }
  static_assert(nestedSame() == 3);
}
