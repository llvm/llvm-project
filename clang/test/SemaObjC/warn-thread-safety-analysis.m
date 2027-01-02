// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -Wthread-safety-beta -Wthread-safety-pointer -Wthread-safety-negative -Wno-objc-root-class %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define ACQUIRE_SHARED(...) __attribute__((acquire_shared_capability(__VA_ARGS__)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define RELEASE_SHARED(...) __attribute__((release_shared_capability(__VA_ARGS__)))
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
- (instancetype)initWithLock;
- (void)dealloc;
- (int *)returnGuardedPtr;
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
@end

@implementation SubWidget
- (void)accessSuperIvar {
  _count = 1; // expected-warning{{writing variable '_count' requires holding mutex 'self->_mu' exclusively}}
  mtx_lock(&_mu); // expected-warning{{acquiring mutex 'self->_mu' requires negative capability '!self->_mu'}}
  _count = 2;
  mtx_unlock(&_mu);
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
