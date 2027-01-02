// RUN: %clang_cc1 -fsyntax-only -verify=both,eager -Wthread-safety -Wdirect-ivar-access -Wno-objc-root-class %s
// RUN: %clang_cc1 -fsyntax-only -verify=both -fexperimental-late-parse-attributes -Wthread-safety -Wdirect-ivar-access -Wno-objc-root-class %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define GUARDED_BY(x) __attribute__((guarded_by(x)))

struct CAPABILITY("mutex") Mutex {
  int dummy;
};

struct Mutex gMu;

@interface ParseTest {
@public
  struct Mutex _mu1;
  int _forwardVal GUARDED_BY(_mu2); // eager-error{{use of undeclared identifier '_mu2'}}
  struct Mutex _mu2;
  int _okVal GUARDED_BY(_mu1);
  int _plainVal;
@protected
  struct Mutex _protMu;
@private
  struct Mutex _privMu;
}
- (void)directIvarAccessInAttr;
@end

@interface ParseTest () {
  int _extGuardedByInterfaceIvar GUARDED_BY(_mu1);
  int _extGuardedByPrivateIvar GUARDED_BY(_privMu);
}
@end

@implementation ParseTest {
  int _implGuardedByInterfaceIvar GUARDED_BY(_mu1);
}
- (void)directIvarAccessInAttr {
  // Attribute expressions must not trigger -Wdirect-ivar-access.
  void (*fn1)(void) REQUIRES(_mu1) = 0;
  void (*fn2)(void) REQUIRES(self->_mu1) = 0;
  (void)fn1;
  (void)fn2;
  (void)_plainVal; // both-warning{{instance variable '_plainVal' is being directly accessed}}
}
@end

// Unevaluated attribute on a C function referencing another object's ivar must
// not trigger -Wdirect-ivar-access.
void fnOnOther(ParseTest *other) REQUIRES(other->_mu1);

@interface SubParseTest : ParseTest {
  int _subGuardedByProtected GUARDED_BY(_protMu);
  int _subGuardedByPrivate GUARDED_BY(_privMu); // both-error{{instance variable '_privMu' is private}}
}
@end

// Misplaced ivar in a non-extension category must not emit a secondary
// ignored-attribute warning from late-parsed attributes.
@interface ParseTest (BadCat) {
  int _badCatIvar GUARDED_BY(gMu); // both-error{{instance variables may not be placed in categories}}
}
@end
