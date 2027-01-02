// RUN: %clang_cc1 -fsyntax-only -verify=both,eager -Wthread-safety -Wdirect-ivar-access -Wno-objc-root-class %s
// RUN: %clang_cc1 -fsyntax-only -verify=both -fexperimental-late-parse-attributes -Wthread-safety -Wdirect-ivar-access -Wno-objc-root-class %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define SHARED_CAPABILITY(x) __attribute__((shared_capability(x)))
#define LOCKABLE __attribute__((lockable))
#define REENTRANT_CAPABILITY __attribute__((reentrant_capability))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define TRY_ACQUIRE(...) __attribute__((try_acquire_capability(__VA_ARGS__)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define ASSERT_CAP(...) __attribute__((assert_capability(__VA_ARGS__)))
#define EXCLUDES(...) __attribute__((locks_excluded(__VA_ARGS__)))
#define RETURN_CAP(x) __attribute__((lock_returned(x)))
#define NO_THREAD_SAFETY_ANALYSIS __attribute__((no_thread_safety_analysis))
#define GUARDED_BY(x) __attribute__((guarded_by(x)))

struct CAPABILITY("mutex") Mutex {
  int dummy;
};

struct Mutex gMu;

@interface ParseTest {
  struct Mutex _mu1;
  int _forwardVal GUARDED_BY(_mu2); // eager-error{{use of undeclared identifier '_mu2'}}
  struct Mutex _mu2;
  int _okVal GUARDED_BY(_mu1);
}

// Attribute expressions must not trigger -Wdirect-ivar-access.
- (void)requiresBareIvar REQUIRES(_mu1);
- (void)requiresSelfIvar REQUIRES(self->_mu1);

// Forward reference to property & method declared later in @interface.
- (void)requiresProp REQUIRES(self.laterProp);
- (void)requiresNegProp REQUIRES(!self.laterProp);
- (struct Mutex *)returnPropCap RETURN_CAP(self.laterProp);
- (void)requiresLaterMethod REQUIRES([self laterMethod]);
- (struct Mutex *)laterMethod RETURN_CAP(&_mu1);

// Pre-selector attribute referencing a method parameter.
- (void) REQUIRES(m) preSelectorParam:(struct Mutex *)m;

// Late-parsed method parameter attributes referencing 'self', ivars,
// forward properties, sibling parameters, and pointee parameters.
- (void)cbSelfIvar:(void (*)(void)) REQUIRES(self->_mu1) cb;
- (void)cbBareIvar:(void (*)(void)) REQUIRES(_mu1) cb;
- (void)cbForwardProp:(void (*)(void)) REQUIRES(self.laterProp) cb;
- (void)cbSiblingParam:(void (*)(void)) REQUIRES(m) cb withLock:(struct Mutex *)m;
- (void)cbPointeeParam:(void (*)(struct Mutex *p)) REQUIRES(p) cb;
- (void)cbPointeeShadowIvar:(void (*)(struct Mutex *_okVal)) REQUIRES(_okVal) cb; // both-warning{{local declaration of '_okVal' hides instance variable}}
- (void)cbBadParamType:(int) REQUIRES(_mu1) x; // both-warning{{'requires_capability' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}

// Declared after methods above to verify forward property lookup.
@property (nonatomic, readonly) struct Mutex *laterProp;
@property (nonatomic, readonly) int intProp;
@property (class, nonatomic, readonly) struct Mutex *clsLock;

// Pseudo-object property with non-capability type resolves to its underlying type.
- (void)badPropCap REQUIRES(self.intProp); // both-warning{{'requires_capability' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}

// ParamIdx validation
- (void)goodIdx:(struct Mutex *)m ACQUIRE(1);
- (void)badIdxType:(int)x ACQUIRE(1); // both-warning{{'acquire_capability' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
- (void)zeroIdx:(struct Mutex *)m ACQUIRE(0); // both-error{{'acquire_capability' attribute parameter 1 is out of bounds: can only be 1, since there is one parameter}}
- (void)oobIdx:(struct Mutex *)m ACQUIRE(2); // both-error{{'acquire_capability' attribute parameter 1 is out of bounds: can only be 1, since there is one parameter}}
- (void)noParams ACQUIRE(1); // both-error{{'acquire_capability' attribute parameter 1 is out of bounds: no parameters to index into}}

// Type checking of arguments
- (void)badCapArg:(int)x REQUIRES(x); // both-warning{{'requires_capability' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
- (void)badTryAcquireSuccess:(struct Mutex *)m TRY_ACQUIRE("yes", m); // both-error{{'try_acquire_capability' attribute requires parameter 1 to be int or bool}}
- (void)okNoAnalysis NO_THREAD_SAFETY_ANALYSIS;
- (void)badNoAnalysisArgs __attribute__((no_thread_safety_analysis(1))); // both-error{{'no_thread_safety_analysis' attribute takes no arguments}}

+ (void)classMethodIvar REQUIRES(_mu1); // both-error{{instance variable '_mu1' accessed in class method}}
+ (void)classMethodProp REQUIRES(self.clsLock);

@end

@interface SubParseTest : ParseTest
@property (nonatomic, readonly) struct Mutex *subInstProp;
+ (void)classMethodInstProp REQUIRES(self.subInstProp); // both-error{{property 'subInstProp' not found on object of type 'Class'}}
@end

// @implementation-only method and parameter attributes, including forward
// references to ivars synthesized later in the @implementation.
@interface ImplLateAttrTest
@property (nonatomic, assign) struct Mutex synthProp;
@property (nonatomic, readonly) struct Mutex *laterProp;
@end

@implementation ImplLateAttrTest
- (void)implMethod REQUIRES(_synthMu) {}
- (void)implParam:(void (*)(void)) REQUIRES(_synthMu) cb { (void)cb; }
@synthesize synthProp = _synthMu;
@end

@interface ImplLateAttrTest (Cat)
@end

@implementation ImplLateAttrTest (Cat)
- (void)catMethod REQUIRES(self.laterProp) {}
@end

// In @protocol methods, implicit 'self' has type 'id' (not 'id<Proto>'), so
// dot-syntax 'self.prop' fails to resolve while '[self prop]' and parameter
// references work; conforming @interfaces can use 'self.prop' directly.
@protocol LockPropertyProtocol
@property (nonatomic, readonly) struct Mutex *pLock;
- (void)protoParam:(struct Mutex *)m REQUIRES(m);
- (void)protoMsgGetter REQUIRES([self pLock]);
- (void)protoDotGetter REQUIRES(self.pLock); // both-error{{property 'pLock' not found on object of type 'id'}}
@end

@interface ProtocolAdopter <LockPropertyProtocol>
- (void)adopterDotGetter REQUIRES(self.pLock);
@end

@interface IvarParseTest {
@public
  struct Mutex _mu1;
  int _plainVal;
@protected
  struct Mutex _protMu;
@private
  struct Mutex _privMu;
}
- (void)directIvarAccessInAttr;
@end

@interface IvarParseTest () {
  int _extGuardedByInterfaceIvar GUARDED_BY(_mu1);
  int _extGuardedByPrivateIvar GUARDED_BY(_privMu);
}
@end

@implementation IvarParseTest {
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
void fnOnOther(IvarParseTest *other) REQUIRES(other->_mu1);

@interface SubIvarParseTest : IvarParseTest {
  int _subGuardedByProtected GUARDED_BY(_protMu);
  int _subGuardedByPrivate GUARDED_BY(_privMu); // both-error{{instance variable '_privMu' is private}}
}
@end

// Misplaced ivar in a non-extension category must not emit a secondary
// ignored-attribute warning from late-parsed attributes.
@interface IvarParseTest (BadCat) {
  int _badCatIvar GUARDED_BY(gMu); // both-error{{instance variables may not be placed in categories}}
}
@end

// Attributes on non-method subjects
int globalVar NO_THREAD_SAFETY_ANALYSIS; // both-warning{{'no_thread_safety_analysis' attribute only applies to functions and Objective-C methods}}
typedef int BadType REQUIRES(gMu); // both-warning{{'requires_capability' attribute only applies to functions, Objective-C methods, variables, and non-static data members}}

// Capability attributes on Objective-C interfaces and argumentless methods
CAPABILITY("mutex")
@interface GoodCapInterface
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
- (int)tryLock TRY_ACQUIRE(1);
- (void)assertHeld ASSERT_CAP();
+ (void)classAcquire ACQUIRE(); // both-warning{{'acquire_capability' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}
@end

SHARED_CAPABILITY("mutex")
@interface GoodSharedCapInterface
- (void)lock ACQUIRE();
@end

LOCKABLE
@interface GoodLockableInterface
- (void)lock ACQUIRE();
@end

CAPABILITY("mutex") REENTRANT_CAPABILITY
@interface GoodReentrantInterface
- (void)lock ACQUIRE();
@end

@interface GoodSubCapInterface : GoodCapInterface
- (void)subLock ACQUIRE();
@end

REENTRANT_CAPABILITY CAPABILITY("mutex") // both-warning{{'reentrant_capability' attribute on 'WrongOrderReentrantInterface' must be preceded by 'capability' attribute}}
@interface WrongOrderReentrantInterface
@end

REENTRANT_CAPABILITY // both-warning{{'reentrant_capability' attribute on 'MissingCapReentrantInterface' must be preceded by 'capability' attribute}}
@interface MissingCapReentrantInterface
@end

@interface NotACapability
- (void)badAcquire ACQUIRE(); // both-warning{{'acquire_capability' attribute without capability arguments refers to 'this', but 'NotACapability' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
- (void)badRelease RELEASE(); // both-warning{{'release_capability' attribute without capability arguments refers to 'this', but 'NotACapability' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
- (int)badTryAcquire TRY_ACQUIRE(1); // both-warning{{'try_acquire_capability' attribute without capability arguments refers to 'this', but 'NotACapability' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
- (void)badAssert ASSERT_CAP(); // both-warning{{'assert_capability' attribute without capability arguments refers to 'this', but 'NotACapability' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
@end

@protocol LockProtocol
- (void)protoAcquire ACQUIRE(); // both-warning{{'acquire_capability' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}
@end

@class FwdCapInterface;

void takeNonCap(NotACapability *n) REQUIRES(n); // both-warning{{'requires_capability' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'NotACapability *'}}
void takeFwdCap(FwdCapInterface *f) REQUIRES(f);

// Forward @class followed by CAPABILITY @interface with argumentless methods.
@class FwdDefinedCap;
CAPABILITY("mutex")
@interface FwdDefinedCap
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
@end

// Category on a non-capability class cannot use argumentless ACQUIRE().
@interface NotACapability (BadCat)
- (void)badCatAcquire ACQUIRE(); // both-warning{{'acquire_capability' attribute without capability arguments refers to 'this', but 'NotACapability' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
@end

// Invalid subjects for CAPABILITY, LOCKABLE, and REENTRANT_CAPABILITY.
CAPABILITY("mutex") // both-error{{'capability' attribute only applies to structs, unions, classes, typedefs, and Objective-C interfaces}}
@protocol BadProtoCap
@end

LOCKABLE // both-warning{{'lockable' attribute only applies to structs, unions, classes, and Objective-C interfaces}}
@protocol BadProtoLockable
@end

REENTRANT_CAPABILITY // both-warning{{'reentrant_capability' attribute only applies to structs, unions, classes, typedefs, and Objective-C interfaces}}
@protocol BadProtoReentrant
@end

CAPABILITY("mutex") // both-error{{'capability' attribute only applies to structs, unions, classes, typedefs, and Objective-C interfaces}}
@interface NotACapability (BadCapCat)
@end

LOCKABLE // both-warning{{'lockable' attribute only applies to structs, unions, classes, and Objective-C interfaces}}
@interface NotACapability (BadLockableCat)
@end

@interface EmptyPlain
@end

CAPABILITY("mutex") // both-error{{'capability' attribute only applies to structs, unions, classes, typedefs, and Objective-C interfaces}}
@implementation EmptyPlain
@end

// Function-pointer ivars with argumentless capability attributes.
CAPABILITY("mutex")
@interface CapIvarFnPtr {
  void (*_acquire)(void) ACQUIRE();
  void (*_release)(void) RELEASE();
}
@end

@interface NonCapIvarFnPtr {
  void (*_acquire)(void) ACQUIRE(); // both-warning{{'acquire_capability' attribute without capability arguments refers to the object it is called through, but 'NonCapIvarFnPtr' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
  void (*_release)(void) RELEASE(); // both-warning{{'release_capability' attribute without capability arguments refers to the object it is called through, but 'NonCapIvarFnPtr' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
}
@end
