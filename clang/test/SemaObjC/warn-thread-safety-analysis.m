// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -Wthread-safety-beta -Wthread-safety-pointer -Wthread-safety-negative -Wno-objc-root-class -Wno-objc-method-access %s
// RUN: %clang_cc1 -fsyntax-only -fobjc-arc -fobjc-runtime-has-weak -verify -Wthread-safety -Wthread-safety-beta -Wthread-safety-pointer -Wthread-safety-negative -Wno-objc-root-class -Wno-objc-method-access %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define SHARED_CAPABILITY(x) __attribute__((shared_capability(x)))
#define LOCKABLE __attribute__((lockable))
#define REENTRANT_CAPABILITY __attribute__((reentrant_capability))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define REQUIRES_SHARED(...) __attribute__((requires_shared_capability(__VA_ARGS__)))
#define ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define ACQUIRE_SHARED(...) __attribute__((acquire_shared_capability(__VA_ARGS__)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define RELEASE_SHARED(...) __attribute__((release_shared_capability(__VA_ARGS__)))
#define RELEASE_GENERIC(...) __attribute__((release_generic_capability(__VA_ARGS__)))
#define TRY_ACQUIRE(...) __attribute__((try_acquire_capability(__VA_ARGS__)))
#define TRY_ACQUIRE_SHARED(...) __attribute__((try_acquire_shared_capability(__VA_ARGS__)))
#define ASSERT_CAP(...) __attribute__((assert_capability(__VA_ARGS__)))
#define ASSERT_SHARED_CAP(...) __attribute__((assert_shared_capability(__VA_ARGS__)))
#define EXCLUDES(...) __attribute__((locks_excluded(__VA_ARGS__)))
#define RETURN_CAP(x) __attribute__((lock_returned(x)))
#define NO_THREAD_SAFETY_ANALYSIS __attribute__((no_thread_safety_analysis))
#define GUARDED_BY(...) __attribute__((guarded_by(__VA_ARGS__)))
#define GUARDED_VAR __attribute__((guarded_var))
#define PT_GUARDED_BY(...) __attribute__((pt_guarded_by(__VA_ARGS__)))
#define PT_GUARDED_VAR __attribute__((pt_guarded_var))

typedef signed char BOOL;
#define YES ((BOOL)1)
#define NO ((BOOL)0)

struct CAPABILITY("mutex") Mutex {
  int dummy;
};

void mtx_lock(struct Mutex *m) ACQUIRE(m);
void mtx_lock_shared(struct Mutex *m) ACQUIRE_SHARED(m);
void mtx_unlock(struct Mutex *m) RELEASE(m);
void mtx_unlock_shared(struct Mutex *m) RELEASE_SHARED(m);
void mtx_unlock_generic(struct Mutex *m) RELEASE_GENERIC(m);
BOOL mtx_trylock(struct Mutex *m) TRY_ACQUIRE(YES, m);
BOOL mtx_trylock_shared(struct Mutex *m) TRY_ACQUIRE_SHARED(1, m);
void mtx_assert(struct Mutex *m) ASSERT_CAP(m);
void mtx_assert_shared(struct Mutex *m) ASSERT_SHARED_CAP(m);

struct Mutex gMu1;
struct Mutex gMu2;
int gVal GUARDED_BY(gMu1);

int Foo_fun1(int i) REQUIRES(gMu1) {
  return i;
}

@protocol LockableProtocol
- (void)protoRequire:(struct Mutex *)m REQUIRES(m);
@end

@interface ForwardDeclared
@end

@interface Widget <LockableProtocol> {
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
@property (nonatomic, readonly) struct Mutex *rawLockProp;

// Both pre-selector and post-selector attributes, plus forward property/method refs.
- (void) REQUIRES(_mu) preAttr;
- (void)increment REQUIRES(_mu);
- (int)readShared REQUIRES_SHARED(self->_mu);
- (void)acquireSelf ACQUIRE(self.lockProp);
- (void)releaseSelf RELEASE(self.lockProp);
- (void)acquireRawProp ACQUIRE(self.rawLockProp);
- (void)needsRawProp REQUIRES(self.rawLockProp);
- (void)releaseRawProp RELEASE(self.rawLockProp);
- (BOOL)tryAcquireSelf TRY_ACQUIRE(YES, self->_mu);
- (BOOL)tryAcquireSharedSelf TRY_ACQUIRE_SHARED(1, _mu);
- (void)assertSelf ASSERT_CAP(_mu);
- (void)assertSharedSelf ASSERT_SHARED_CAP(_mu);
- (void)excludedGlobal EXCLUDES(gMu1);
- (void)excludedSelf EXCLUDES(_mu);
- (void)negRequired REQUIRES(!&_mu);
- (struct Mutex *)lockMethod RETURN_CAP(&_mu);
- (struct Mutex *)lockForWidget:(Widget *)other RETURN_CAP(&other->_mu);
- (void)useReturnedLock REQUIRES([self lockMethod]);
- (void)lockParam:(struct Mutex *)m ACQUIRE(m);
- (void)unlockParam:(struct Mutex *)m RELEASE(m);
- (void)unlockGenericParam:(struct Mutex *)m RELEASE_GENERIC(m);
- (void)takePtr:(int *)p;
- (void)takePtrNoAnalysis:(int *)p NO_THREAD_SAFETY_ANALYSIS;
- (int *)returnGuardedPtr;
- (void)noAnalysis NO_THREAD_SAFETY_ANALYSIS;

// Attribute declared on @interface and repeated on @implementation.
- (void)repeatedRequires REQUIRES(_mu);

+ (void)classNeedsGlobal REQUIRES(gMu2);
+ (void)classAcquiresGlobal ACQUIRE(gMu2);
+ (void)classReleasesGlobal RELEASE(gMu2);

- (instancetype)initWithLock;
- (void)dealloc;

@end

@interface Widget () {
  struct Mutex _extMu;
  int _extVal GUARDED_BY(_extMu);
}
- (void)extNeedsLock REQUIRES(_extMu);
- (void)extNegRequired REQUIRES(!&_extMu);
@end

@implementation Widget {
  struct Mutex _implMu;
  int _implOnlyVal GUARDED_BY(_implMu);
}

- (struct Mutex *)lockProp RETURN_CAP(&_mu) {
  return &_mu;
}

- (struct Mutex *)rawLockProp {
  return &_mu2;
}

- (void)preAttr {
  self->_count += 1;
}

- (void)increment {
  _count += 1;
}

- (int)readShared {
  return _count;
}

- (void)acquireSelf NO_THREAD_SAFETY_ANALYSIS {
  mtx_lock(&_mu);
}

- (void)releaseSelf NO_THREAD_SAFETY_ANALYSIS {
  mtx_unlock(&_mu);
}

- (void)acquireRawProp NO_THREAD_SAFETY_ANALYSIS {
  mtx_lock(&_mu2);
}

- (void)needsRawProp {
}

- (void)releaseRawProp NO_THREAD_SAFETY_ANALYSIS {
  mtx_unlock(&_mu2);
}

- (BOOL)tryAcquireSelf NO_THREAD_SAFETY_ANALYSIS {
  return YES;
}

- (BOOL)tryAcquireSharedSelf NO_THREAD_SAFETY_ANALYSIS {
  return YES;
}

- (void)assertSelf NO_THREAD_SAFETY_ANALYSIS {
}

- (void)assertSharedSelf NO_THREAD_SAFETY_ANALYSIS {
}

- (void)excludedGlobal {
  mtx_lock(&gMu1); // expected-warning{{acquiring mutex 'gMu1' requires negative capability '!gMu1'}}
  gVal = 1;
  mtx_unlock(&gMu1);
}

- (void)excludedSelf {
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  _count = 1;
  mtx_unlock(&_mu);
}

- (void)negRequired {
  mtx_lock(&_mu);
  _count = 1;
  mtx_unlock(&_mu);
}

- (struct Mutex *)lockMethod {
  return &_mu;
}

- (struct Mutex *)lockForWidget:(Widget *)other {
  return &other->_mu;
}

- (void)useReturnedLock {
  _count += 1;
}

- (void)lockParam:(struct Mutex *)m NO_THREAD_SAFETY_ANALYSIS {
  mtx_lock(m);
}

- (void)unlockParam:(struct Mutex *)m NO_THREAD_SAFETY_ANALYSIS {
  mtx_unlock(m);
}

- (void)unlockGenericParam:(struct Mutex *)m NO_THREAD_SAFETY_ANALYSIS {
  mtx_unlock_generic(m);
}

- (void)takePtr:(int *)p {
  (void)*p;
}

- (void)takePtrNoAnalysis:(int *)p {
  (void)*p;
}

- (int *)returnGuardedPtr {
  return &_count; // expected-warning{{returning pointer to variable '_count' requires holding mutex 'self->_mu'}}
}

- (void)noAnalysis {
  _count = 42;
}

- (void)repeatedRequires REQUIRES(_mu) {
  _count += 1;
}

- (void)implOnlyMethod REQUIRES(_implMu) {
  _implOnlyVal = 1;
}

- (void)extNeedsLock {
  _extVal = 1;
}

- (void)extNegRequired {
  mtx_lock(&_extMu);
  _extVal = 1;
  mtx_unlock(&_extMu);
}

- (void)protoRequire:(struct Mutex *)m {
  (void)m;
}

+ (void)classNeedsGlobal {
  mtx_lock(&gMu1); // expected-warning{{acquiring mutex 'gMu1' requires negative capability '!gMu1'}}
  gVal = 2;
  mtx_unlock(&gMu1);
}

+ (void)classAcquiresGlobal NO_THREAD_SAFETY_ANALYSIS {
  mtx_lock(&gMu2);
}

+ (void)classReleasesGlobal NO_THREAD_SAFETY_ANALYSIS {
  mtx_unlock(&gMu2);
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
  Foo_fun1(1); // expected-warning{{calling function 'Foo_fun1' requires holding mutex 'gMu1' exclusively}}
}

- (void)testSelfAndIvars:(Widget *)other {
  // Missing self->_mu
  [self increment]; // expected-warning{{calling function 'increment' requires holding mutex 'self->_mu' exclusively}}
  [self preAttr]; // expected-warning{{calling function 'preAttr' requires holding mutex 'self->_mu' exclusively}}
  (void)[self readShared]; // expected-warning{{calling function 'readShared' requires holding mutex 'self->_mu'}}
  [self repeatedRequires]; // expected-warning{{calling function 'repeatedRequires' requires holding mutex 'self->_mu' exclusively}}
  [self implOnlyMethod]; // expected-warning{{calling function 'implOnlyMethod' requires holding mutex 'self->_implMu' exclusively}}
  [self extNeedsLock]; // expected-warning{{calling function 'extNeedsLock' requires holding mutex 'self->_extMu' exclusively}}
  _count = 1; // expected-warning{{writing variable '_count' requires holding mutex 'self->_mu' exclusively}}

  // Acquire via property dot syntax in attribute and release via lock method
  [self acquireSelf]; // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  [self increment];
  [self preAttr];
  (void)[self readShared];
  [self useReturnedLock];
  [self repeatedRequires];
  _count = 2;
  [self excludedSelf]; // expected-warning{{cannot call function 'excludedSelf' while mutex 'self->_mu' is held}}
  [self releaseSelf];

  // Property dot syntax without lock_returned (via til::Call)
  [self needsRawProp]; // expected-warning{{calling function 'needsRawProp' requires holding mutex 'self->rawLockProp()' exclusively}}
  [self acquireRawProp];
  [self needsRawProp];
  [self releaseRawProp];

  // Shared locking & multi-arg guarded_by
  mtx_lock_shared(&_mu);
  (void)_count;
  (void)_multi;
  _count = 3; // expected-warning{{writing variable '_count' requires holding mutex 'self->_mu' exclusively}}
  [self increment]; // expected-warning{{calling function 'increment' requires holding mutex 'self->_mu' exclusively}}
  (void)[self readShared];
  mtx_unlock_shared(&_mu);

  // Try-acquire with YES / 1
  if ([self tryAcquireSelf]) {
    [self increment];
    mtx_unlock(&_mu);
  }
  if (![self tryAcquireSharedSelf]) {
  } else {
    (void)[self readShared];
    mtx_unlock_shared(&_mu);
  }

  // Assert capability (and release afterward so !_mu negative checks apply below)
  [self assertSelf];
  [self increment];
  mtx_unlock(&_mu);

  // Other object's receiver substitution & lock_returned
  [other increment]; // expected-warning{{calling function 'increment' requires holding mutex 'other->_mu' exclusively}}
  mtx_lock([self lockForWidget:other]); // expected-warning{{acquiring mutex 'other->_mu' requires negative capability '!other->_mu'}}
  [other increment];
  other->_count = 5;
  mtx_unlock([self lockForWidget:other]);

  // Passing pointers & no_thread_safety_analysis
  mtx_lock(&_mu);
  [self takePtr:_ptr];
  mtx_unlock(&_mu);
  [self takePtr:_ptr]; // expected-warning{{passing pointer '_ptr' requires holding mutex 'self->_mu'}}
  [self takePtrNoAnalysis:_ptr];
  [self noAnalysis];

  // guarded_var and pt_guarded_var
  _anyVar = 1; // expected-warning{{writing variable '_anyVar' requires holding any mutex exclusively}}
  *_anyPtr = 1; // expected-warning{{writing the value pointed to by '_anyPtr' requires holding any mutex exclusively}}

  // Parameter name
  [self lockParam:&gMu2]; // expected-warning{{acquiring mutex 'gMu2' requires negative capability '!gMu2'}}
  [Widget classNeedsGlobal];
  [self unlockParam:&gMu2];

  // Protocol & class methods
  [self protoRequire:&gMu1]; // expected-warning{{calling function 'protoRequire:' requires holding mutex 'gMu1' exclusively}}
  [Widget classNeedsGlobal]; // expected-warning{{calling function 'classNeedsGlobal' requires holding mutex 'gMu2' exclusively}}
  [Widget classAcquiresGlobal];
  [Widget classNeedsGlobal];
  [Widget classReleasesGlobal];

  // Negative requirement on method (!self->_extMu is not held; !self->_mu was already established above)
  [self negRequired];
  [self extNegRequired]; // expected-warning{{calling function 'extNegRequired' requires negative capability '!self->_extMu'}}
}

- (void)testNegativeSelfRequires {
  [self negRequired]; // expected-warning{{calling function 'negRequired' requires negative capability '!self->_mu'}}
}

- (void)testUnmatchedUnlockOnExit {
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}} \
                  // expected-note{{mutex acquired here}}
} // expected-warning{{mutex 'self->_mu' is still held at the end of function}}

- (void)testUnmatchedUnlockOnParam:(struct Mutex *)m {
  [self lockParam:m]; // expected-note{{mutex acquired here}}
} // expected-warning{{mutex 'm' is still held at the end of function}}

- (void)testGenericUnlock {
  mtx_lock_shared(&gMu1); // expected-warning{{acquiring mutex 'gMu1' requires negative capability '!gMu1'}}
  [self unlockGenericParam:&gMu1];
}

- (void)testExcludedGlobal {
  mtx_lock(&gMu1); // expected-warning{{acquiring mutex 'gMu1' requires negative capability '!gMu1'}}
  [self excludedGlobal]; // expected-warning{{cannot call function 'excludedGlobal' while mutex 'gMu1' is held}}
  mtx_unlock(&gMu1);
}

#if !__has_feature(objc_arc)
- (void)testDynamicReceiver:(id)dynObj {
  // Dynamic receiver with unknown selector has no ObjCMethodDecl; must not crash.
  [dynObj unknownDynamicSelector];
}
#endif

@end

@interface SubWidget : Widget
- (void)callSuper;
- (struct Mutex *)lockMethod RETURN_CAP(&_mu);
@end

@implementation SubWidget
- (void)callSuper {
  [super increment]; // expected-warning{{calling function 'increment' requires holding mutex 'self->_mu' exclusively}}
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  [super increment];
  [super protoRequire:&gMu1]; // expected-warning{{calling function 'protoRequire:' requires holding mutex 'gMu1' exclusively}}
  [super useReturnedLock];
  mtx_unlock(&_mu);
}
- (struct Mutex *)lockMethod {
  return &_mu;
}
@end

@interface Widget (MyCategory)
- (void)catNeedsGlobal REQUIRES(gMu1);
@end

@implementation Widget (MyCategory)
- (void)catNeedsGlobal {
  gVal = 10;
}
- (void)catCaller:(Widget *)w {
  [w catNeedsGlobal]; // expected-warning{{calling function 'catNeedsGlobal' requires holding mutex 'gMu1' exclusively}}
  mtx_lock(&gMu1); // expected-warning{{acquiring mutex 'gMu1' requires negative capability '!gMu1'}}
  [w catNeedsGlobal];
  mtx_unlock(&gMu1);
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
- (void)takeBoxMethod:(Box *)b;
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

- (void)takeBoxMethod:(Box *)b {
  (void)b;
}

- (void)testEdgeCases {
  // ObjC object pointer GUARDED_BY and PT_GUARDED_BY
  _ptBox->_v = 1; // expected-warning{{writing the value pointed to by '_ptBox' requires holding mutex 'self->_mu' exclusively}}
  _gBox->_v = 1; // expected-warning{{reading variable '_gBox' requires holding mutex 'self->_mu'}}
  takeBox(_ptBox); // expected-warning{{passing pointer '_ptBox' requires holding mutex 'self->_mu'}}
  [self takeBoxMethod:_ptBox]; // expected-warning{{passing pointer '_ptBox' requires holding mutex 'self->_mu'}}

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
  [self takeBoxMethod:_ptBox];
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

// VarMapBuilder::VisitObjCMessageExpr invalidates local aliases passed via
// non-const pointer (both struct Mutex ** and ObjC object pointer Holder **,
// in both non-ARC and ARC / ObjCIndirectCopyRestoreExpr modes).
@interface AliasHolder {
@public
  struct Mutex _mu;
  int _v GUARDED_BY(_mu);
}
+ (instancetype)alloc;
- (instancetype)init;
+ (instancetype)new;
- (void)doLocked REQUIRES(_mu);
@end

@interface AliasMutator
- (void)resetMutexPtr:(struct Mutex **)pp;
- (void)resetHolderPtr:(AliasHolder **)pp;
@end

void testAliasInvalidationInObjC(AliasMutator *mut, AliasHolder *h1) {
  struct Mutex *muAlias = &h1->_mu;
  mtx_lock(muAlias);
  [mut resetMutexPtr:&muAlias];
  mtx_unlock(muAlias); // expected-warning{{releasing mutex 'muAlias' that was not held}}
  mtx_unlock(&h1->_mu);

  // ObjC object pointer alias works in both non-ARC and ARC modes, and is
  // invalidated when passed as &alias (including through ARC
  // ObjCIndirectCopyRestoreExpr).
  AliasHolder *objAlias = h1;
  mtx_lock(&h1->_mu);
  objAlias->_v = 1;
  [mut resetHolderPtr:&objAlias];
  objAlias->_v = 2; // expected-warning{{writing variable '_v' requires holding mutex 'objAlias->_mu' exclusively}} \
                    // expected-note{{found near match 'h1->_mu'}}
  mtx_unlock(&h1->_mu);

  // Allocating message sends (alloc/init, new) must remain distinct variables
  // rather than collapsing to the same call expression.
  AliasHolder *fresh1 = [[AliasHolder alloc] init];
  AliasHolder *fresh2 = [[AliasHolder alloc] init];
  mtx_lock(&fresh1->_mu);
  fresh1->_v = 1;
  fresh2->_v = 2; // expected-warning{{writing variable '_v' requires holding mutex 'fresh2->_mu' exclusively}} \
                  // expected-note{{found near match 'fresh1->_mu'}}
  mtx_unlock(&fresh1->_mu);

#if __has_feature(objc_arc)
  // __weak pointers can become nil asynchronously and must not be aliased.
  __weak AliasHolder *weakAlias = h1;
  mtx_lock(&h1->_mu);
  [weakAlias doLocked]; // expected-warning{{calling function 'doLocked' requires holding mutex 'weakAlias->_mu' exclusively}} \
                        // expected-note{{found near match 'h1->_mu'}}
  mtx_unlock(&h1->_mu);
#endif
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

void testEmptyLockReturnedCall(EmptyLockReturned *e) {
  [e useChainedEmpty];
  [e useEmptyIvar];
}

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
// must take effect in both @implementation and callers (including lock_returned,
// try_acquire_capability, and no_thread_safety_analysis).
@interface PrivateExtService
- (void)updateState;
- (void)updateWithParam:(struct Mutex *)m;
- (void)skipAnalysis;
- (void)skipArgCheck:(int *)p;
- (BOOL)tryLockPrivate;
- (struct Mutex *)serviceLock;
- (void)useServiceLock REQUIRES([self serviceLock]);
@end

@interface PrivateExtService () {
  struct Mutex _privateMu;
  int _state GUARDED_BY(_privateMu);
  int *_statePtr PT_GUARDED_BY(_privateMu);
}
- (void)updateState REQUIRES(_privateMu);
- (void)updateWithParam:(struct Mutex *)m REQUIRES(m);
- (void)skipAnalysis NO_THREAD_SAFETY_ANALYSIS;
- (void)skipArgCheck:(int *)p NO_THREAD_SAFETY_ANALYSIS;
- (BOOL)tryLockPrivate TRY_ACQUIRE(YES, _privateMu);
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
- (void)skipArgCheck:(int *)p {
  (void)p;
}
- (BOOL)tryLockPrivate {
  return YES;
}
- (struct Mutex *)serviceLock {
  return &_privateMu;
}
- (void)useServiceLock {
  _state = 3;
}
- (void)callPrivateExtMethods {
  [self updateState]; // expected-warning{{calling function 'updateState' requires holding mutex 'self->_privateMu' exclusively}}
  [self skipArgCheck:_statePtr];
  if ([self tryLockPrivate]) { // expected-warning{{acquiring mutex 'self->_privateMu' requires negative capability '!self->_privateMu'}}
    [self updateState];
    [self useServiceLock];
    mtx_unlock(&_privateMu);
  }
}
@end

// Attributes across @interface and class extension without an @implementation
// in the TU must both be preserved (not dropped by class extension redecl).
@interface ExtNoImpl {
@public
  struct Mutex _mu1;
  struct Mutex _mu2;
}
- (struct Mutex *)getLock RETURN_CAP(&_mu1);
- (void)needsLock REQUIRES([self getLock]);
- (void)needsBoth REQUIRES(_mu1);
@end

@interface ExtNoImpl ()
- (struct Mutex *)getLock;
- (void)needsBoth REQUIRES(_mu2);
@end

void testExtNoImpl(ExtNoImpl *e) {
  mtx_lock(&e->_mu1);
  [e needsLock];
  [e needsBoth]; // expected-warning{{calling function 'needsBoth' requires holding mutex 'e->_mu2' exclusively}}
  mtx_unlock(&e->_mu1);

  mtx_lock(&e->_mu2);
  [e needsBoth]; // expected-warning{{calling function 'needsBoth' requires holding mutex 'e->_mu1' exclusively}}
  mtx_unlock(&e->_mu2);
}

// SuperInstance receiver substitution in REQUIRES([super ...]) / super.prop
// must substitute the caller's receiver (not CurrentSelfDecl).
@interface SuperSubBase {
@public
  struct Mutex _mu;
}
@property (nonatomic, readonly) struct Mutex *lockProp;
- (struct Mutex *)lockMethod RETURN_CAP(&_mu);
- (struct Mutex *)plainLock;
@end

@interface SuperSub : SuperSubBase
- (struct Mutex *)lockMethod;
- (void)useSuperReturned REQUIRES([super lockMethod]);
- (void)useSuperProp REQUIRES(super.lockProp);
- (void)useSuperPlain REQUIRES([super plainLock]);
@end

@implementation SuperSubBase
- (struct Mutex *)lockProp RETURN_CAP(&_mu) { return &_mu; }
- (struct Mutex *)lockMethod { return &_mu; }
- (struct Mutex *)plainLock { return &_mu; }
@end

@implementation SuperSub
- (struct Mutex *)lockMethod { return &_mu; }
- (void)useSuperReturned {}
- (void)useSuperProp {}
- (void)useSuperPlain {}
- (void)callOther:(SuperSub *)other {
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  [other useSuperReturned]; // expected-warning{{calling function 'useSuperReturned' requires holding mutex 'other->_mu' exclusively}} \
                            // expected-note{{found near match 'self->_mu'}}
  mtx_unlock(&_mu);

  mtx_lock(&other->_mu); // expected-warning{{acquiring mutex 'other->_mu' requires negative capability '!other->_mu'}}
  [other useSuperReturned];
  [other useSuperProp];
  mtx_unlock(&other->_mu);
}
@end

@interface UnrelatedCaller {
  struct Mutex _mu;
}
- (void)callSuperSub:(SuperSub *)s;
@end

@implementation UnrelatedCaller
- (void)callSuperSub:(SuperSub *)s {
  mtx_lock(&s->_mu);
  [s useSuperReturned];
  [s useSuperProp];
  mtx_unlock(&s->_mu);
}
@end

void callSuperSubFromC(SuperSub *s) {
  [s useSuperReturned]; // expected-warning{{calling function 'useSuperReturned' requires holding mutex 's->_mu' exclusively}}
  mtx_lock(&s->_mu);
  [s useSuperReturned];
  [s useSuperProp];
  mtx_unlock(&s->_mu);

  mtx_lock([s plainLock]);
  [s useSuperPlain];
  mtx_unlock([s plainLock]);
}

// Class and SuperClass message translation keeps distinct subclasses separate,
// resolves [super ...] to the superclass method, and substitutes 'self' in +methods.
@interface ClsLockBase
+ (struct Mutex *)sharedLock;
+ (void)needsSelfShared REQUIRES([self sharedLock]);
@end

@interface ClsLockSubA : ClsLockBase
+ (struct Mutex *)sharedLock;
+ (void)needsSuperShared REQUIRES([super sharedLock]);
+ (void)testSuperClassLock;
@end

@interface ClsLockSubB : ClsLockBase
+ (struct Mutex *)sharedLock;
+ (void)needsSubB REQUIRES([ClsLockSubB sharedLock]);
@end

@implementation ClsLockSubA
+ (struct Mutex *)sharedLock { return &gMu1; }
+ (void)needsSuperShared {}
+ (void)testSuperClassLock {
  mtx_lock([super sharedLock]);
  mtx_unlock([ClsLockBase sharedLock]); // expected-note{{mutex released here}}

  mtx_lock([ClsLockSubA sharedLock]);
  mtx_unlock([super sharedLock]); // expected-warning{{releasing mutex 'ClsLockBase.sharedLock()' that was not held}}
  [ClsLockSubA needsSuperShared]; // expected-warning{{calling function 'needsSuperShared' requires holding mutex 'ClsLockBase.sharedLock()' exclusively}}
  mtx_unlock([ClsLockSubA sharedLock]);
}
@end

void testDistinctClassLocks(void) {
  mtx_lock([ClsLockSubA sharedLock]);
  mtx_unlock([ClsLockSubB sharedLock]); // expected-warning{{releasing mutex 'ClsLockSubB.sharedLock()' that was not held}}
  [ClsLockSubB needsSubB]; // expected-warning{{calling function 'needsSubB' requires holding mutex 'ClsLockSubB.sharedLock()' exclusively}}
  mtx_unlock([ClsLockSubA sharedLock]);

  [ClsLockBase needsSelfShared]; // expected-warning{{calling function 'needsSelfShared' requires holding mutex 'ClsLockBase.sharedLock()' exclusively}}
  mtx_lock([ClsLockBase sharedLock]);
  [ClsLockBase needsSelfShared];
  mtx_unlock([ClsLockBase sharedLock]);
}

// Unannotated message sends, multi-part selectors, overridden methods,
// property setters / compound assignments, and OpaqueValueExpr (?:).
@interface MsgTranslationTest {
@public
  struct Mutex _mu;
  int _val GUARDED_BY(_mu);
}
@property (nonatomic, assign) int guardedProp;
@property (nonatomic, readonly) struct Mutex *m1;
@property (nonatomic, readonly) struct Mutex *m2;
- (int)guardedProp REQUIRES(_mu);
- (void)setGuardedProp:(int)v REQUIRES(_mu);
- (struct Mutex *)plainLock;
- (struct Mutex *)lockForKey:(int)k mode:(int)m;
- (void)testMsgTranslation REQUIRES([self plainLock]);
- (void)testPropertySetters;
@end

@implementation MsgTranslationTest
- (int)guardedProp { return _val; }
- (void)setGuardedProp:(int)v { _val = v; }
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
- (void)testPropertySetters {
  self.guardedProp = 1; // expected-warning{{calling function 'setGuardedProp:' requires holding mutex 'self->_mu' exclusively}}
  self.guardedProp += 1; // expected-warning{{calling function 'guardedProp' requires holding mutex 'self->_mu' exclusively}} \
                         // expected-warning{{calling function 'setGuardedProp:' requires holding mutex 'self->_mu' exclusively}}
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  self.guardedProp = 2;
  self.guardedProp += 2;
  mtx_unlock(&_mu);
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

// Callback parameter attributes declared only on @interface or @interface ()
// must still be enforced when invoked in @implementation.
@interface CallbackParamTest {
  struct Mutex _mu;
  int _val GUARDED_BY(_mu);
}
- (void)runCb:(void (*)(void)) REQUIRES(_mu) cb;
- (void)runExtCb:(void (*)(void)) cb;
- (void)runSiblingCb:(void (*)(void)) REQUIRES(m) cb lock:(struct Mutex *)m;
- (void)runPointeeCb:(void (*)(struct Mutex *p)) REQUIRES(p) cb lock:(struct Mutex *)m;
- (void)runTryCb:(BOOL (*)(void)) TRY_ACQUIRE(YES, _mu) tryCb;
@end

@interface CallbackParamTest ()
- (void)runExtCb:(void (*)(void)) REQUIRES(_mu) cb;
@end

@implementation CallbackParamTest
- (void)runCb:(void (*)(void))cb {
  cb(); // expected-warning{{calling function 'cb' requires holding mutex 'self->_mu' exclusively}}
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  cb();
  mtx_unlock(&_mu);
}
- (void)runExtCb:(void (*)(void))cb {
  cb(); // expected-warning{{calling function 'cb' requires holding mutex 'self->_mu' exclusively}}
}
- (void)runSiblingCb:(void (*)(void))cb lock:(struct Mutex *)m {
  cb(); // expected-warning{{calling function 'cb' requires holding mutex 'm' exclusively}}
  mtx_lock(m);
  cb();
  mtx_unlock(m);
}
- (void)runPointeeCb:(void (*)(struct Mutex *p))cb lock:(struct Mutex *)m {
  cb(m); // expected-warning{{calling function 'cb' requires holding mutex 'm' exclusively}}
  mtx_lock(m);
  cb(m);
  mtx_unlock(m);
}
- (void)runTryCb:(BOOL (*)(void))tryCb {
  if (tryCb()) { // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
    _val = 1;
    mtx_unlock(&_mu);
  }
  if (!tryCb()) // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
    return;
  _val = 2;
  mtx_unlock(&_mu);
}
@end

// TRY_ACQUIRE control-flow coverage: __objc_yes/__objc_no, == / !=, NO-on-success,
// property getter, local BOOL variable, ?:, &&, and statement expression.
@interface TryAcquireControlFlow {
@public
  struct Mutex _mu;
  int _x GUARDED_BY(_mu);
}
@property (nonatomic, readonly) BOOL tryLockProp;
- (BOOL)tryLockProp TRY_ACQUIRE(__objc_yes, _mu);
- (BOOL)tryLockZeroOk TRY_ACQUIRE(__objc_no, _mu);
- (void)testTryControlFlow:(int)cond REQUIRES(!&_mu);
@end

@implementation TryAcquireControlFlow
- (BOOL)tryLockProp { return __objc_yes; }
- (BOOL)tryLockZeroOk { return __objc_no; }
- (void)testTryControlFlow:(int)cond {
  if (self.tryLockProp) {
    _x = 1;
    mtx_unlock(&_mu);
  }
  if ([self tryLockProp] == __objc_yes) {
    _x = 2;
    mtx_unlock(&_mu);
  }
  if ([self tryLockProp] != __objc_yes) {
    _x = 3; // expected-warning{{writing variable '_x' requires holding mutex 'self->_mu' exclusively}}
  } else {
    _x = 4;
    mtx_unlock(&_mu);
  }
  if (__objc_no != [self tryLockProp]) {
    _x = 5;
    mtx_unlock(&_mu);
  }
  if ([self tryLockZeroOk] == __objc_no) {
    _x = 6;
    mtx_unlock(&_mu);
  }
  if (![self tryLockZeroOk]) {
    _x = 7;
    mtx_unlock(&_mu);
  }
  if ([self tryLockZeroOk] != __objc_no) {
    _x = 8; // expected-warning{{writing variable '_x' requires holding mutex 'self->_mu' exclusively}}
  } else {
    _x = 9;
    mtx_unlock(&_mu);
  }
  BOOL ok = [self tryLockProp];
  if (ok) {
    _x = 10;
    mtx_unlock(&_mu);
  }
  BOOL okProp = self.tryLockProp;
  if (okProp) {
    _x = 11;
    mtx_unlock(&_mu);
  }
  if ([self tryLockProp] ? __objc_yes : __objc_no) {
    _x = 12;
    mtx_unlock(&_mu);
  }
  if ([self tryLockProp] ? __objc_no : __objc_yes) {
    _x = 13; // expected-warning{{writing variable '_x' requires holding mutex 'self->_mu' exclusively}}
  } else {
    _x = 14;
    mtx_unlock(&_mu);
  }
  if (({ BOOL r = [self tryLockProp]; r; })) {
    _x = 15;
    mtx_unlock(&_mu);
  }
  if (cond && [self tryLockProp]) {
    _x = 16;
    mtx_unlock(&_mu);
  }
}
@end

// Objective-C subscripting with REQUIRES and guarded/pt_guarded message receivers.
@interface SubscriptAndReceiverTest {
  struct Mutex _mu;
  AliasHolder *_ptHolder PT_GUARDED_BY(_mu);
  AliasHolder *_gHolder GUARDED_BY(_mu);
}
- (id)objectAtIndexedSubscript:(unsigned)idx REQUIRES(_mu);
- (void)setObject:(id)obj atIndexedSubscript:(unsigned)idx REQUIRES(_mu);
- (void)testSubscriptAndReceiver;
@end

@implementation SubscriptAndReceiverTest
- (id)objectAtIndexedSubscript:(unsigned)idx { return (id)0; }
- (void)setObject:(id)obj atIndexedSubscript:(unsigned)idx { (void)obj; }
- (void)testSubscriptAndReceiver {
  id x = self[0]; // expected-warning{{calling function 'objectAtIndexedSubscript:' requires holding mutex 'self->_mu' exclusively}}
  self[0] = x; // expected-warning{{calling function 'setObject:atIndexedSubscript:' requires holding mutex 'self->_mu' exclusively}}
  (void)[_ptHolder init]; // expected-warning{{reading the value pointed to by '_ptHolder' requires holding mutex 'self->_mu'}}
  (void)[_gHolder init]; // expected-warning{{reading variable '_gHolder' requires holding mutex 'self->_mu'}}
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  x = self[0];
  self[0] = x;
  (void)[_ptHolder init];
  (void)[_gHolder init];
  mtx_unlock(&_mu);
}
@end

#if !__has_feature(objc_arc)
// Invalid lock expressions on methods with both @interface and @implementation
// must emit only a single "cannot resolve lock expression" diagnostic per call.
@interface InvalidLockDedup
- (void)badReq:(id)x REQUIRES([x nonexistentLock]); // expected-warning{{'requires_capability' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'id'}}
- (BOOL)badTry:(id)x TRY_ACQUIRE(YES, [x nonexistentLock]); // expected-warning{{'try_acquire_capability' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'id'}}
@end

@implementation InvalidLockDedup
- (void)badReq:(id)x {}
- (BOOL)badTry:(id)x { return YES; }
- (void)caller:(id)x {
  [self badReq:x]; // expected-warning{{cannot resolve lock expression}}
  if ([self badTry:x]) {} // expected-warning{{cannot resolve lock expression}}
}
@end
#endif

//----------------------------------------------------------------------------//
// Objective-C @interface capability classes and argumentless methods
//----------------------------------------------------------------------------//

CAPABILITY("mutex")
@interface ObjCLock
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
- (BOOL)tryLock TRY_ACQUIRE(YES);
- (void)assertHeld ASSERT_CAP();
@end

@implementation ObjCLock
- (void)lock {}
- (void)unlock {}
- (BOOL)tryLock { return YES; }
- (void)assertHeld {}
@end

SHARED_CAPABILITY("mutex")
@interface ObjCRWLock
- (void)lock ACQUIRE();
- (void)lockShared ACQUIRE_SHARED();
- (void)unlock RELEASE();
- (void)unlockShared RELEASE_SHARED();
- (void)unlockGeneric RELEASE_GENERIC();
@end

@implementation ObjCRWLock
- (void)lock {}
- (void)lockShared {}
- (void)unlock {}
- (void)unlockShared {}
- (void)unlockGeneric {}
@end

LOCKABLE
@interface ObjCLockable
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
@end

@implementation ObjCLockable
- (void)lock {}
- (void)unlock {}
@end

CAPABILITY("mutex") REENTRANT_CAPABILITY
@interface ReentrantObjCLock
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
@end

@implementation ReentrantObjCLock
- (void)lock {}
- (void)unlock {}
@end

CAPABILITY("role")
@interface ObjCRole
- (void)enter ACQUIRE();
- (void)leave RELEASE();
@end

@implementation ObjCRole
- (void)enter {}
- (void)leave {}
@end

typedef ObjCRole *ObjCRoleRef;

@interface SubObjCLock : ObjCLock
- (void)lock ACQUIRE();
- (void)relockFromSuper;
- (void)unlockViaSuper;
@end

@implementation SubObjCLock
- (void)lock {
  [super lock];
}
- (void)relockFromSuper {
  [super lock];
  [self unlock];
}
- (void)unlockViaSuper {
  [self lock];
  [super unlock];
}
@end

@interface ObjCLock (Extra)
- (void)extraLock ACQUIRE();
- (void)extraUnlock RELEASE();
@end

@implementation ObjCLock (Extra)
- (void)extraLock {}
- (void)extraUnlock {}
@end

@class FwdObjCLock;

@interface ObjCCapabilityOwner {
  ObjCLock *_objLock;
  ObjCRWLock *_rwLock;
  ObjCLockable *_lockable;
  ReentrantObjCLock *_reentrantLock;
  ObjCRole *_role;
  ObjCRoleRef _roleRef;
  SubObjCLock *_subLock;
  FwdObjCLock *_fwdLock;

  int _val GUARDED_BY(_objLock);
  int _rwVal GUARDED_BY(_rwLock);
  int _lockableVal GUARDED_BY(_lockable);
  int _reentrantVal GUARDED_BY(_reentrantLock);
  int _roleVal GUARDED_BY(_role);
  int _roleRefVal GUARDED_BY(_roleRef);
  int _subVal GUARDED_BY(_subLock);
  int _fwdVal GUARDED_BY(_fwdLock);
}
- (void)requiresNegativeObjLock REQUIRES(!_objLock);
@end

CAPABILITY("mutex")
@interface FwdObjCLock
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
@end

@implementation FwdObjCLock
- (void)lock {}
- (void)unlock {}
@end

@implementation ObjCCapabilityOwner

- (void)testBasicObjCLock {
  _val = 1; // expected-warning{{writing variable '_val' requires holding mutex 'self->_objLock' exclusively}}

  [_objLock lock]; // expected-warning{{acquiring mutex 'self->_objLock' requires negative capability '!self->_objLock'}}
  _val = 2;
  [_objLock unlock];

  if ([_objLock tryLock]) {
    _val = 3;
    [_objLock unlock];
  }

  [_objLock assertHeld];
  _val = 4;
  [_objLock unlock];

  [_objLock extraLock];
  _val = 5;
  [_objLock extraUnlock];
}

- (void)testDoubleLockAndUnmatchedUnlock {
  [_objLock lock]; // expected-warning{{acquiring mutex 'self->_objLock' requires negative capability '!self->_objLock'}} \
                   // expected-note{{mutex acquired here}}
  [_objLock lock]; // expected-warning{{acquiring mutex 'self->_objLock' that is already held}} \
                   // expected-warning{{acquiring mutex 'self->_objLock' requires negative capability '!self->_objLock'}}
  [_objLock unlock]; // expected-note{{mutex released here}}
  [_objLock unlock]; // expected-warning{{releasing mutex 'self->_objLock' that was not held}}
}

- (void)testLeakObjCLock {
  [_objLock lock]; // expected-warning{{acquiring mutex 'self->_objLock' requires negative capability '!self->_objLock'}} \
                   // expected-note{{mutex acquired here}}
} // expected-warning{{mutex 'self->_objLock' is still held at the end of function}}

- (void)testSharedObjCRWLock {
  [_rwLock lockShared]; // expected-warning{{acquiring mutex 'self->_rwLock' requires negative capability '!self->_rwLock'}}
  (void)_rwVal;
  _rwVal = 1; // expected-warning{{writing variable '_rwVal' requires holding mutex 'self->_rwLock' exclusively}}
  [_rwLock unlockShared];

  [_rwLock lock];
  _rwVal = 2;
  [_rwLock unlockGeneric];
}

- (void)testLockableAndSubclass {
  [_lockable lock]; // expected-warning{{acquiring mutex 'self->_lockable' requires negative capability '!self->_lockable'}}
  _lockableVal = 1;
  [_lockable unlock];

  [_subLock lock]; // expected-warning{{acquiring mutex 'self->_subLock' requires negative capability '!self->_subLock'}}
  _subVal = 1;
  [_subLock unlock];

  [_fwdLock lock]; // expected-warning{{acquiring mutex 'self->_fwdLock' requires negative capability '!self->_fwdLock'}}
  _fwdVal = 1;
  [_fwdLock unlock];
}

- (void)testReentrantObjCLock {
  [_reentrantLock lock];
  _reentrantVal = 1;
  [_reentrantLock lock];
  _reentrantVal = 2;
  [_reentrantLock unlock];
  _reentrantVal = 3;
  [_reentrantLock unlock];
  _reentrantVal = 4; // expected-warning{{writing variable '_reentrantVal' requires holding mutex 'self->_reentrantLock' exclusively}}
}

- (void)testCustomCapabilityRoleAndTypedef {
  _roleVal = 1; // expected-warning{{writing variable '_roleVal' requires holding role 'self->_role' exclusively}}
  [_role enter]; // expected-warning{{acquiring role 'self->_role' requires negative capability '!self->_role'}}
  _roleVal = 2;
  [_role leave];

  _roleRefVal = 1; // expected-warning{{writing variable '_roleRefVal' requires holding role 'self->_roleRef' exclusively}}
  [_roleRef enter]; // expected-warning{{acquiring role 'self->_roleRef' requires negative capability '!self->_roleRef'}}
  _roleRefVal = 2;
  [_roleRef leave];
}

- (void)requiresNegativeObjLock {
  [_objLock lock];
  _val = 1;
  [_objLock unlock];
}

- (void)testNegativeObjLock {
  [self requiresNegativeObjLock]; // expected-warning{{calling function 'requiresNegativeObjLock' requires negative capability '!self->_objLock'}}
  [_objLock lock]; // expected-warning{{acquiring mutex 'self->_objLock' requires negative capability '!self->_objLock'}}
  [_objLock unlock];
  [self requiresNegativeObjLock];
}

@end

// Reentrant subclass of a non-reentrant lock calling [super lock] / [super tryLock],
// and capability-name-overriding subclass calling [super lock] must classify using
// the subclass's 'self' type rather than the superclass type.
CAPABILITY("mutex") REENTRANT_CAPABILITY
@interface ReentrantSubObjCLock : ObjCLock
- (void)testSuperThenSelf;
- (void)testSuperTryThenSelf;
@end

@implementation ReentrantSubObjCLock
- (void)testSuperThenSelf {
  [super lock];
  [self lock];
  [self unlock];
  [self unlock];
}
- (void)testSuperTryThenSelf {
  if ([super tryLock]) {
    [self lock];
    [self unlock];
    [self unlock];
  }
}
@end

CAPABILITY("role")
@interface RoleSubObjCLock : ObjCLock
- (void)testRoleSuper;
@end

@implementation RoleSubObjCLock
- (void)testRoleSuper {
  [super lock]; // expected-note{{role acquired here}}
} // expected-warning{{role 'self' is still held at the end of function}}
@end

// [super tryLock] and [super assertHeld] on a capability subclass.
@interface SubObjCLockSuperOps : ObjCLock
- (void)testSuperTryAndAssert;
@end

@implementation SubObjCLockSuperOps
- (void)testSuperTryAndAssert {
  if ([super tryLock]) {
    [self unlock];
  }
  [super assertHeld];
}
@end

// REQUIRES(self), REQUIRES(!self), RETURN_CAP(self), and &objLock.
CAPABILITY("mutex")
@interface SelfCapLock
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
- (void)internalOp REQUIRES(self);
- (void)lockWhenFree REQUIRES(!self);
- (SelfCapLock *)selfLock RETURN_CAP(self);
- (void)testInternal;
@end

@implementation SelfCapLock
- (void)lock {}
- (void)unlock {}
- (void)internalOp {}
- (void)lockWhenFree {
  [self lock];
  [self unlock];
}
- (SelfCapLock *)selfLock { return self; }
- (void)testInternal {
  [self internalOp]; // expected-warning{{calling function 'internalOp' requires holding mutex 'self' exclusively}}
  [self lock];
  [self internalOp];
  [self unlock];
}
@end

@interface SelfCapOwner {
  SelfCapLock *_lock;
  int _v GUARDED_BY(_lock);
}
- (void)reqAddr REQUIRES(&_lock);
- (void)reqNegAddr REQUIRES(!&_lock);
- (void)testSelfCap;
@end

@implementation SelfCapOwner
- (void)reqAddr {
  _v = 1;
}
- (void)reqNegAddr {
  [_lock lock];
  _v = 2;
  [_lock unlock];
}
- (void)testSelfCap {
  [_lock lockWhenFree]; // expected-warning{{calling function 'lockWhenFree' requires negative capability '!self->_lock'}}
  [[_lock selfLock] lock]; // expected-warning{{acquiring mutex 'self->_lock' requires negative capability '!self->_lock'}}
  [_lock internalOp];
  [_lock lockWhenFree]; // expected-warning{{cannot call function 'lockWhenFree' while mutex 'self->_lock' is held}}
  _v = 3;
  [_lock unlock];
  [_lock lockWhenFree];
}
@end

// ACQUIRED_AFTER lock-order checking on Objective-C capability ivars.
@interface OrderedObjCLocks {
  ObjCLock *_lock1;
  ObjCLock *_lock2 __attribute__((acquired_after(_lock1)));
}
- (void)wrongOrder;
@end

@implementation OrderedObjCLocks
- (void)wrongOrder {
  [_lock2 lock]; // expected-warning{{acquiring mutex 'self->_lock2' requires negative capability '!self->_lock2'}}
  [_lock1 lock]; // expected-warning{{acquiring mutex 'self->_lock1' requires negative capability '!self->_lock1'}} \
                 // expected-warning{{mutex '_lock1' must be acquired before '_lock2'}}
  [_lock1 unlock];
  [_lock2 unlock];
}
@end

// Lightweight generic capability class, protocol-qualified pointer, chained
// typedef, multi-level inheritance, forward-declared subclass, and @class
// redeclaration after @interface definition.
@protocol CapAuxProto
@end

CAPABILITY("custom")
@interface GenericObjCLock<__covariant T>
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
@end

@implementation GenericObjCLock
- (void)lock {}
- (void)unlock {}
@end

typedef GenericObjCLock<id> *GenericObjCLockAlias;
typedef GenericObjCLockAlias GenericObjCLockAlias2;

@class FwdSubCustomLock;

@interface MultiInheritBase : GenericObjCLock<id>
@end

@interface MultiInheritGrandChild : MultiInheritBase
- (void)gcLock ACQUIRE();
- (void)gcUnlock RELEASE();
@end

@implementation MultiInheritGrandChild
- (void)gcLock {}
- (void)gcUnlock {}
@end

@class GenericObjCLock; // redeclared after @interface definition

@interface ComplexObjCCapOwner {
  GenericObjCLock<id> *_gen;
  GenericObjCLock<id><CapAuxProto> *_protoGen;
  GenericObjCLockAlias2 _chainedAlias;
  MultiInheritGrandChild *_grandChild;
  FwdSubCustomLock *_fwdSub;

  int _v1 GUARDED_BY(_gen);
  int _v2 GUARDED_BY(_protoGen);
  int _v3 GUARDED_BY(_chainedAlias);
  int _v4 GUARDED_BY(_grandChild);
  int _v5 GUARDED_BY(_fwdSub);
}
- (void)testComplex;
@end

@interface FwdSubCustomLock : GenericObjCLock<id>
@end

@implementation ComplexObjCCapOwner
- (void)testComplex {
  _v1 = 1; // expected-warning{{writing variable '_v1' requires holding custom 'self->_gen' exclusively}}
  _v2 = 1; // expected-warning{{writing variable '_v2' requires holding custom 'self->_protoGen' exclusively}}
  _v3 = 1; // expected-warning{{writing variable '_v3' requires holding custom 'self->_chainedAlias' exclusively}}
  _v4 = 1; // expected-warning{{writing variable '_v4' requires holding custom 'self->_grandChild' exclusively}}
  _v5 = 1; // expected-warning{{writing variable '_v5' requires holding custom 'self->_fwdSub' exclusively}}
  [_grandChild gcLock]; // expected-warning{{acquiring custom 'self->_grandChild' requires negative capability '!self->_grandChild'}}
  _v4 = 2;
  [_grandChild gcUnlock];
}
@end

// Function-pointer ivars with argumentless capability attributes on a
// CAPABILITY Objective-C interface.
CAPABILITY("mutex")
@interface ObjCFnPtrLock {
@public
  void (*_lock)(void) ACQUIRE();
  void (*_unlock)(void) RELEASE();
}
@end

@interface ObjCFnPtrLockUser {
  ObjCFnPtrLock *_lock;
  int _data GUARDED_BY(_lock);
}
- (void)good;
- (void)bad;
@end

@implementation ObjCFnPtrLockUser
- (void)good {
  _lock->_lock(); // expected-warning{{acquiring mutex 'self->_lock' requires negative capability '!self->_lock'}}
  _data = 1;
  _lock->_unlock();
}
- (void)bad {
  _data = 1; // expected-warning{{writing variable '_data' requires holding mutex 'self->_lock' exclusively}}
  _lock->_lock(); // expected-warning{{acquiring mutex 'self->_lock' requires negative capability '!self->_lock'}} expected-note{{mutex acquired here}}
  _lock->_lock(); // expected-warning{{acquiring mutex 'self->_lock' that is already held}} expected-warning{{acquiring mutex 'self->_lock' requires negative capability '!self->_lock'}}
  _lock->_unlock();
}
@end
