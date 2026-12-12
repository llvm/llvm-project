// RUN: %clang_analyze_cc1 -std=c++17 -Wno-objc-root-class \
// RUN:   -analyzer-checker=core,debug.ExprInspection -verify %s

// The value of a property getter returning a class with a destructor must stay
// live until the enclosing expression consumes (aka. reads/uses) it.

void clang_analyzer_dump(const void *);

struct Ctrl { int refs = 1; };
void release(Ctrl *);

struct SP {
  Ctrl *c;
  SP() : c(new Ctrl) {}
  SP(SP &&o) : c(o.c) { o.c = nullptr; }
  ~SP() { if (c) release(c); }
};

// Declares class Foo with a read-only property 'sp'.
// Reading 'f.sp' calls the getter method 'sp', like 'f->sp()' would in C++.
// In the AST, 'f.sp' is a PseudoObjectExpr whose result is that call,
// an ObjCMessageExpr wrapped in a CXXBindTemporaryExpr because SP has a
// destructor.
@interface Foo
@property (readonly) SP sp;
@end

// The getter's body, visible so the analyzer can inline it.
@implementation Foo
- (SP)sp { return SP(); }
@end

void statementExpression(Foo *f) {
  // The last statement of a GNU statement expression is not consumed
  // (aka. read/used) by a parent expression, so dead bindings are purged right
  // before 'f.sp'.
  SP a = ({ f.sp; });
  clang_analyzer_dump(a.c); // expected-warning{{&HeapSymRegion{conj_$}}
}
