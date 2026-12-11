// RUN: %clang_analyze_cc1 -std=c++17 -analyzer-checker=core,cplusplus.NewDeleteLeaks -verify %s

// Initialize array elements and aggregate members from prvalues of a class that
// owns memory and has a destructor. The analyzer used to lose the initializer
// values, which caused false leak reports.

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

// A real leak must still be reported.
void real_leak() {
  Ctrl *p = new Ctrl;
} // expected-warning{{Potential leak of memory pointed to by 'p'}}
