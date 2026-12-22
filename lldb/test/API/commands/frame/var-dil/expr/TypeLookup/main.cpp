namespace A {
struct X {
  struct Foo {
    int i;
    typedef int Int;
  };
  static int Func() { return 1; }
  static int Var;
};
int X = 5; // Checks that it's not ambiguous to have a variable and a struct
           // of the same name.
struct Y {
  class Bar {
    float f;
  };
};
struct Bar {
  int i;
};
typedef struct TD {
  int i;
} TD;
enum Enum { eZero = 0 };
typedef int Int;
typedef float Float;
} // namespace A
namespace B {
namespace Y {
class Bar {
  float f;
};
} // namespace Y
typedef long Int;
} // namespace B

namespace C {
struct Z {
  struct Foo {
    int i;
  };
};
} // namespace C

void stop() {}

A::X::Foo axfoo;
A::Y::Bar aybar;
A::Bar abar;
A::TD atd;
A::Enum aenum = A::Enum::eZero;
int A::X::Var = 0;
A::X::Foo::Int axfi;
A::Int ai;
A::Float af;
B::Y::Bar bybar;
B::Int bi;
C::Z::Foo czfoo;

using namespace A;

struct S {
  int Z = 0; // Verifies that a member field X doesn't interfere with the
             // lookup of the same name.
  void method() {
    stop(); // 'field' breakpoint
  }
};

int main(int argc, char **argv) {
  int X = 1; // Verifies that a local variable X doesn't interfere with the
             // context lookup of the same name.
  X::Var = X::Func();
  stop(); // Set a breakpoint here
  S s;
  s.method();
  return 0;
  // The namespaces are searched regardless of where the `using` directive is.
  using namespace B;
}

using namespace C;
