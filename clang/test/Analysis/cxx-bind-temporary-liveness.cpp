// RUN: %clang_analyze_cc1 -std=c++14 -analyzer-checker=core,cplusplus.NewDeleteLeaks,debug.ExprInspection -verify %s
// RUN: %clang_analyze_cc1 -std=c++17 -analyzer-checker=core,cplusplus.NewDeleteLeaks,debug.ExprInspection -verify %s
// RUN: %clang_analyze_cc1 -std=c++20 -analyzer-checker=core,cplusplus.NewDeleteLeaks,debug.ExprInspection -verify %s

// Prvalues of a class with a destructor are used in two ways below:
// - To initialize array elements and aggregate members. The class owns memory,
//   and the analyzer used to lose the initializer values, which caused false
//   leak reports.
// - As by-value arguments of calls. The analyzer used to lose the argument
//   value for calls through a function pointer, so the callee saw an
//   unconstrained value and the analyzer explored infeasible paths.

void clang_analyzer_eval(bool);

struct Ctrl { int refs = 1; };
void release(Ctrl *); // opaque

struct SP {
  Ctrl *c;
  SP() : c(new Ctrl) {}
  SP(SP &&o) : c(o.c) { o.c = nullptr; }
  ~SP() { if (c) release(c); }
};

SP make() { return SP(); }

struct Agg1 { SP x; };
struct Agg2 { SP x; SP y; };

void local() { SP a = make(); }
void array_one()       { SP a[1]{SP()}; }
void array_direct()    { SP a[2]{SP(), SP()}; }
void array_three()     { SP a[3]{SP(), SP(), SP()}; }
void array_returned()  { SP a[2]{make(), make()}; }
void member_direct()   { Agg2 a{SP(), SP()}; }
void member_returned() { Agg1 a{make()}; }
void nested()          { Agg2 a[2]{{SP(), SP()}, {make(), make()}}; }
void conditional(bool b) { SP a[2]{b ? SP() : make(), SP()}; }
void lambda_captures() { auto l = [x = SP(), y = SP()] {}; }

#if __cplusplus >= 202002L
void designated()       { Agg2 a{.x = SP(), .y = SP()}; }
void paren_member()     { Agg2 a(SP{}, SP{}); }
void paren_member_returned() { Agg2 a(make(), make()); }
void paren_array()      { SP a[2](SP{}, SP{}); }
void paren_array_returned()  { SP a[2](make(), make()); }
void paren_new()        { Agg2 *p = new Agg2(SP{}, SP{}); delete p; }
#endif

// A real leak must still be reported.
void real_leak() {
  Ctrl *p = new Ctrl;
} // expected-warning{{Potential leak of memory pointed to by 'p'}}

struct S {
  int x, y;
  S(int x, int y) : x(x), y(y) {}
  ~S() {}
};

int g;

void callee(S s) { g = s.x; }

struct O {
  void method(S s) { g = s.x; }
  virtual void virt(S s) { g = s.x; }
};

struct C {
  int x;
  C(S s) : x(s.x) {}
};

void function_pointer() {
  g = 0;
  void (*fp)(S) = callee;
  fp(S(1, 2));
  clang_analyzer_eval(g == 1); // expected-warning{{TRUE}}
  clang_analyzer_eval(g == 0); // expected-warning{{FALSE}}
  clang_analyzer_eval(g == 2); // expected-warning{{FALSE}}
}

void method() {
  g = 0;
  O o;
  o.method(S(1, 2));
  clang_analyzer_eval(g == 1); // expected-warning{{TRUE}}
  clang_analyzer_eval(g == 0); // expected-warning{{FALSE}}
  clang_analyzer_eval(g == 2); // expected-warning{{FALSE}}
}

void virtual_known_object() {
  g = 0;
  O o;
  o.virt(S(1, 2));
  clang_analyzer_eval(g == 1); // expected-warning{{TRUE}}
  clang_analyzer_eval(g == 0); // expected-warning{{FALSE}}
  clang_analyzer_eval(g == 2); // expected-warning{{FALSE}}
}

void constructor() {
  C c(S(1, 2));
  clang_analyzer_eval(c.x == 1); // expected-warning{{TRUE}}
  clang_analyzer_eval(c.x == 0); // expected-warning{{FALSE}}
  clang_analyzer_eval(c.x == 2); // expected-warning{{FALSE}}
}
