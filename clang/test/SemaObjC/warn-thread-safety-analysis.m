// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -Wthread-safety-beta -Wthread-safety-pointer -Wthread-safety-negative -Wno-objc-root-class %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define REQUIRES_SHARED(...) __attribute__((requires_shared_capability(__VA_ARGS__)))
#define ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define ACQUIRE_SHARED(...) __attribute__((acquire_shared_capability(__VA_ARGS__)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define RELEASE_SHARED(...) __attribute__((release_shared_capability(__VA_ARGS__)))
#define RETURN_CAP(x) __attribute__((lock_returned(x)))
#define NO_THREAD_SAFETY_ANALYSIS __attribute__((no_thread_safety_analysis))
#define GUARDED_BY(...) __attribute__((guarded_by(__VA_ARGS__)))
#define GUARDED_VAR __attribute__((guarded_var))
#define PT_GUARDED_BY(...) __attribute__((pt_guarded_by(__VA_ARGS__)))
#define PT_GUARDED_VAR __attribute__((pt_guarded_var))

struct CAPABILITY("mutex") Mutex {
  int dummy;
};

void mtx_lock(struct Mutex *m) ACQUIRE(m);
void mtx_lock_shared(struct Mutex *m) ACQUIRE_SHARED(m);
void mtx_unlock(struct Mutex *m) RELEASE(m);
void mtx_unlock_shared(struct Mutex *m) RELEASE_SHARED(m);

struct Mutex mu1;

int Foo_fun1(int i) __attribute__((requires_capability(mu1))) {
  return i;
}

@interface Widget {
@public
  struct Mutex _mu;
  struct Mutex _mu2;
  int _count GUARDED_BY(_mu);
  int _multi GUARDED_BY(_mu, _mu2);
  int *_ptr PT_GUARDED_BY(_mu);
  int _anyVar GUARDED_VAR;
  int *_anyPtr PT_GUARDED_VAR;
}
@property (nonatomic, readonly) struct Mutex *lockProp;

- (instancetype)initWithLock;
- (void)dealloc;
- (int *)returnGuardedPtr;
- (void)increment REQUIRES(_mu);
- (int)readShared REQUIRES_SHARED(self->_mu);
- (struct Mutex *)lockMethod RETURN_CAP(&_mu);
- (void)useReturnedLock REQUIRES([self lockMethod]);
- (void)usePropLock REQUIRES(self.lockProp);
- (void)negRequired REQUIRES(!&_mu);
- (void)noAnalysis NO_THREAD_SAFETY_ANALYSIS;
- (void)testIvars:(Widget *)other;
- (void)testUnmatchedUnlockOnExit;
@end

@interface Widget () {
  struct Mutex _extMu;
  int _extVal GUARDED_BY(_extMu);
}
@end

@implementation Widget {
  struct Mutex _implMu;
  int _implOnlyVal GUARDED_BY(_implMu);
}

- (instancetype)initWithLock {
  // init is skipped (matching C++ constructors).
  _count = 0;
  return self;
}

- (void)dealloc {
  // dealloc is skipped (matching C++ destructors).
  _count = 0;
}

- (void)PR19541 {
  Foo_fun1(1); // expected-warning{{calling function 'Foo_fun1' requires holding mutex 'mu1' exclusively}}
}

- (int *)returnGuardedPtr {
  return &_count; // expected-warning{{returning pointer to variable '_count' requires holding mutex 'self->_mu'}}
}

- (struct Mutex *)lockProp RETURN_CAP(&_mu) {
  return &_mu;
}

- (void)increment {
  _count += 1;
}

- (int)readShared {
  return _count;
}

- (struct Mutex *)lockMethod {
  return &_mu;
}

- (void)useReturnedLock {
  _count += 1;
}

- (void)usePropLock {
  _count += 1;
}

- (void)negRequired {
  mtx_lock(&_mu);
  _count = 1;
  mtx_unlock(&_mu);
}

- (void)noAnalysis {
  _count = 42;
}

- (void)testIvars:(Widget *)other {
  _count = 1; // expected-warning{{writing variable '_count' requires holding mutex 'self->_mu' exclusively}}
  _extVal = 1; // expected-warning{{writing variable '_extVal' requires holding mutex 'self->_extMu' exclusively}}
  _implOnlyVal = 1; // expected-warning{{writing variable '_implOnlyVal' requires holding mutex 'self->_implMu' exclusively}}

  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  _count = 2;
  (void)*_ptr;
  *_ptr = 10;
  mtx_unlock(&_mu);

  mtx_lock_shared(&_mu);
  (void)_count;
  (void)_multi;
  _count = 3; // expected-warning{{writing variable '_count' requires holding mutex 'self->_mu' exclusively}}
  mtx_unlock_shared(&_mu);

  other->_count = 4; // expected-warning{{writing variable '_count' requires holding mutex 'other->_mu' exclusively}}
  mtx_lock(&other->_mu); // expected-warning{{acquiring mutex 'other->_mu' requires negative capability '!other->_mu'}}
  other->_count = 5;
  mtx_unlock(&other->_mu);

  _anyVar = 1; // expected-warning{{writing variable '_anyVar' requires holding any mutex exclusively}}
  *_anyPtr = 1; // expected-warning{{writing the value pointed to by '_anyPtr' requires holding any mutex exclusively}}
}

- (void)testUnmatchedUnlockOnExit {
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}} \
                  // expected-note{{mutex acquired here}}
} // expected-warning{{mutex 'self->_mu' is still held at the end of function}}

@end

@interface SubWidget : Widget
- (void)accessSuperIvar;
- (struct Mutex *)lockMethod RETURN_CAP(&_mu);
- (void)useSuperReturnedLock REQUIRES([super lockMethod]);
@end

@implementation SubWidget
- (void)accessSuperIvar {
  _count = 1; // expected-warning{{writing variable '_count' requires holding mutex 'self->_mu' exclusively}}
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  _count = 2;
  mtx_unlock(&_mu);
}
- (struct Mutex *)lockMethod {
  return &_mu;
}
- (void)useSuperReturnedLock {
  _count += 1;
}
@end

@interface Box {
@public
  int _v;
}
@end

void takeBox(Box *b);

@interface IvarEdgeCases {
@public
  struct Mutex _mu;
  int _x GUARDED_BY(_mu);
  int *_ip PT_GUARDED_BY(_mu);
  Box *_ptBox PT_GUARDED_BY(_mu);
  Box *_gBox GUARDED_BY(_mu);
  id _ptId PT_GUARDED_BY(_mu);
  struct Inner {
    int x GUARDED_BY(_mu);
  } _inner;
@protected
  struct Mutex _protMu;
}
- (Box *)getPtBox;
- (id)getPtId;
- (void)testEdgeCases;
+ (void)classAccessOther:(IvarEdgeCases *)other;
@end

@interface IvarEdgeCases () {
  struct Mutex _extMu;
  int _extByBase GUARDED_BY(_mu);
}
@end

@implementation IvarEdgeCases {
  int _implByBase GUARDED_BY(_mu);
  int _implByExt GUARDED_BY(_extMu);
}

- (Box *)getPtBox {
  return _ptBox; // expected-warning{{returning pointer '_ptBox' requires holding mutex 'self->_mu' exclusively}}
}

- (id)getPtId {
  return _ptId; // expected-warning{{returning pointer '_ptId' requires holding mutex 'self->_mu' exclusively}}
}

- (void)testEdgeCases {
  // ObjC object pointer GUARDED_BY and PT_GUARDED_BY
  _ptBox->_v = 1; // expected-warning{{writing the value pointed to by '_ptBox' requires holding mutex 'self->_mu' exclusively}}
  _gBox->_v = 1; // expected-warning{{reading variable '_gBox' requires holding mutex 'self->_mu'}}
  takeBox(_ptBox); // expected-warning{{passing pointer '_ptBox' requires holding mutex 'self->_mu'}}

  // Nested struct field guarded by enclosing ObjC ivar
  _inner.x = 1; // expected-warning{{writing variable 'x' requires holding mutex 'self->_mu' exclusively}}

  // Cross-container guarded ivars (extension and implementation referencing base/extension mutex)
  _extByBase = 1; // expected-warning{{writing variable '_extByBase' requires holding mutex 'self->_mu' exclusively}}
  _implByBase = 1; // expected-warning{{writing variable '_implByBase' requires holding mutex 'self->_mu' exclusively}}
  _implByExt = 1; // expected-warning{{writing variable '_implByExt' requires holding mutex 'self->_extMu' exclusively}}

  // Non-arrow ObjCIvarRefExpr: (*self)._x
  (*self)._x = 1; // expected-warning{{writing variable '_x' requires holding mutex 'self->_mu' exclusively}}

  // Holding _mu satisfies all of them cleanly
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  _ptBox->_v = 2;
  _gBox->_v = 2;
  takeBox(_ptBox);
  _inner.x = 2;
  _extByBase = 2;
  _implByBase = 2;
  (*self)._x = 2;
  mtx_unlock(&_mu);

  mtx_lock(&_extMu); // expected-warning{{acquiring mutex 'self->_extMu' requires negative capability '!self->_extMu'}}
  _implByExt = 2;
  mtx_unlock(&_extMu);
}

+ (void)classAccessOther:(IvarEdgeCases *)other {
  mtx_lock(&other->_mu); // expected-warning{{acquiring mutex 'other->_mu' requires negative capability '!other->_mu'}}
  other->_x = 1;
  mtx_unlock(&other->_mu);
}

@end

@interface SubIvarEdgeCases : IvarEdgeCases {
  int _subByProt GUARDED_BY(_protMu);
}
- (void)testSubByProt;
@end

@implementation SubIvarEdgeCases
- (void)testSubByProt {
  _subByProt = 1; // expected-warning{{writing variable '_subByProt' requires holding mutex 'self->_protMu' exclusively}}
  mtx_lock(&_protMu); // expected-warning{{acquiring mutex 'self->_protMu' requires negative capability '!self->_protMu'}}
  _subByProt = 2;
  mtx_unlock(&_protMu);
}
@end

@interface FnPtrIvar {
@public
  struct Mutex _mu;
  void (*_cb)(void) __attribute__((requires_capability(_mu)));
  struct Mutex *(*_getLock)(void) __attribute__((lock_returned(_mu)));
  int _val GUARDED_BY(_mu);
}
- (void)testFnPtrIvar;
@end

@implementation FnPtrIvar
- (void)testFnPtrIvar {
  _cb(); // expected-warning{{calling function '_cb' requires holding mutex 'self->_mu' exclusively}}
  mtx_lock(_getLock()); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  _cb();
  _val = 1;
  mtx_unlock(_getLock());
}
@end

void testExternalFnPtrIvar(FnPtrIvar *obj) {
  obj->_cb(); // expected-warning{{calling function '_cb' requires holding mutex 'obj->_mu' exclusively}}
  (*obj->_cb)(); // expected-warning{{calling function '_cb' requires holding mutex 'obj->_mu' exclusively}}
  mtx_lock(obj->_getLock());
  obj->_cb();
  (*obj->_cb)();
  obj->_val = 2;
  mtx_unlock(obj->_getLock());
}

@interface InitDeallocSkipped {
  struct Mutex _mu;
  int _val GUARDED_BY(_mu);
}
- (instancetype)init;
- (instancetype)initWithVal:(int)v;
- (void)dealloc;
- (void)finalize;
- (void)initialSetup;
@end

@implementation InitDeallocSkipped
- (instancetype)init {
  _val = 0; // OK: init is skipped (matching C++ constructors)
  return self;
}
- (instancetype)initWithVal:(int)v {
  _val = v; // OK: OMF_init family is skipped
  return self;
}
- (void)dealloc {
  _val = 0; // OK: dealloc is skipped (matching C++ destructors)
}
- (void)finalize {
  _val = 0; // OK: finalize is skipped
}
- (void)initialSetup {
  _val = 1; // expected-warning{{writing variable '_val' requires holding mutex 'self->_mu' exclusively}}
}
@end

// Plain C function accessing guarded Objective-C ivars (CurrentMethod == nullptr).
void testCFunctionIvarAccess(IvarEdgeCases *obj) {
  obj->_x = 1; // expected-warning{{writing variable '_x' requires holding mutex 'obj->_mu' exclusively}}
  *obj->_ip = 1; // expected-warning{{writing the value pointed to by '_ip' requires holding mutex 'obj->_mu' exclusively}}
  mtx_lock(&obj->_mu);
  obj->_x = 2;
  *obj->_ip = 2;
  mtx_unlock(&obj->_mu);
}

// Chained message sends and ivar accesses through lock_returned("") must not crash.
@interface EmptyLockReturned {
@public
  struct Mutex _mu;
}
- (EmptyLockReturned *)getEmpty RETURN_CAP("");
- (struct Mutex *)realLock;
- (void)useChainedEmpty REQUIRES([[self getEmpty] realLock]);
- (void)useEmptyIvar REQUIRES([self getEmpty]->_mu);
@end

@implementation EmptyLockReturned
- (EmptyLockReturned *)getEmpty { return self; }
- (struct Mutex *)realLock { return &_mu; }
- (void)useChainedEmpty {
  mtx_lock([[self getEmpty] realLock]);
  mtx_lock(&[self getEmpty]->_mu);
}
- (void)useEmptyIvar {}
@end

// Cyclic lock_returned attributes must terminate without stack overflow.
@interface CyclicLockReturned {
  struct Mutex _mu;
}
- (struct Mutex *)lockA RETURN_CAP([self lockB]);
- (struct Mutex *)lockB RETURN_CAP([self lockA]);
- (void)useCyclic REQUIRES([self lockA]); // expected-note{{mutex acquired here}}
@end

@implementation CyclicLockReturned
- (struct Mutex *)lockA { return &_mu; }
- (struct Mutex *)lockB { return &_mu; }
- (void)useCyclic {
  mtx_lock([self lockA]); // expected-warning{{acquiring mutex 'self->lockA()' that is already held}}
}
@end

// Attributes placed in a private class extension on a public @interface method
// must take effect in @implementation and lock_returned translation.
@interface PrivateExtService
- (void)updateState;
- (void)updateWithParam:(struct Mutex *)m;
- (void)skipAnalysis;
- (struct Mutex *)serviceLock;
- (void)useServiceLock REQUIRES([self serviceLock]);
@end

@interface PrivateExtService () {
  struct Mutex _privateMu;
  int _state GUARDED_BY(_privateMu);
}
- (void)updateState REQUIRES(_privateMu);
- (void)updateWithParam:(struct Mutex *)m REQUIRES(m);
- (void)skipAnalysis NO_THREAD_SAFETY_ANALYSIS;
- (struct Mutex *)serviceLock RETURN_CAP(&_privateMu);
@end

@implementation PrivateExtService
- (void)updateState {
  _state = 1;
}
- (void)updateWithParam:(struct Mutex *)m {
  mtx_unlock(m);
  mtx_lock(m);
}
- (void)skipAnalysis {
  _state = 2;
}
- (struct Mutex *)serviceLock {
  return &_privateMu;
}
- (void)useServiceLock {
  _state = 3;
}
@end

// Class and SuperClass message translation keeps distinct subclasses separate
// and resolves [super ...] to the superclass method.
@interface ClsLockBase
+ (struct Mutex *)sharedLock;
@end

@interface ClsLockSubA : ClsLockBase
+ (struct Mutex *)sharedLock;
+ (void)testSuperClassLock;
@end

@interface ClsLockSubB : ClsLockBase
+ (struct Mutex *)sharedLock;
@end

@implementation ClsLockSubA
+ (struct Mutex *)sharedLock { return &mu1; }
+ (void)testSuperClassLock {
  mtx_lock([super sharedLock]);
  mtx_unlock([ClsLockBase sharedLock]); // expected-note{{mutex released here}}

  mtx_lock([ClsLockSubA sharedLock]);
  mtx_unlock([super sharedLock]); // expected-warning{{releasing mutex 'ClsLockBase.sharedLock()' that was not held}}
  mtx_unlock([ClsLockSubA sharedLock]);
}
@end

void testDistinctClassLocks(void) {
  mtx_lock([ClsLockSubA sharedLock]);
  mtx_unlock([ClsLockSubB sharedLock]); // expected-warning{{releasing mutex 'ClsLockSubB.sharedLock()' that was not held}}
  mtx_unlock([ClsLockSubA sharedLock]);
}

// Unannotated message sends, multi-part selectors, overridden methods,
// and OpaqueValueExpr (?:).
@interface MsgTranslationTest {
@public
  struct Mutex _mu;
}
@property (nonatomic, readonly) struct Mutex *m1;
@property (nonatomic, readonly) struct Mutex *m2;
- (struct Mutex *)plainLock;
- (struct Mutex *)lockForKey:(int)k mode:(int)m;
- (void)testMsgTranslation REQUIRES([self plainLock]);
@end

@implementation MsgTranslationTest
- (struct Mutex *)plainLock { return &_mu; }
- (struct Mutex *)lockForKey:(int)k mode:(int)m { return &_mu; }
- (void)testMsgTranslation {
  mtx_unlock([self plainLock]);
  mtx_lock([self plainLock]);

  mtx_lock([self lockForKey:1 mode:2]);
  mtx_unlock([self lockForKey:1 mode:2]);

  mtx_lock(self.m1 ?: self.m2);
  mtx_unlock(self.m1 ?: self.m2);
}
@end

@interface SubMsgTranslationTest : MsgTranslationTest
- (struct Mutex *)plainLock;
- (void)testOverriddenPlainLock REQUIRES([super plainLock]);
@end

@implementation SubMsgTranslationTest
- (struct Mutex *)plainLock { return &_mu; }
- (void)testOverriddenPlainLock {
  // Overridden method canonicalizes to base method for matching.
  mtx_unlock([self plainLock]);
  mtx_lock([super plainLock]);
}
@end
