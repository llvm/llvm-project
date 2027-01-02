// RUN: %clang_cc1 -fsyntax-only -verify=expected -Wthread-safety -Wthread-safety-beta -Wno-objc-root-class %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected,neg -Wthread-safety -Wthread-safety-beta -Wthread-safety-negative -DNEGATIVE_TEST -Wno-objc-root-class %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected -fexperimental-late-parse-attributes -DLATE_PARSING -Wthread-safety -Wthread-safety-beta -Wno-objc-root-class %s

#include "thread-safety-analysis.h"

class __attribute__((capability("mutex"))) NegLock {
public:
  void Acquire() __attribute__((acquire_capability())) {}
  void Release() __attribute__((release_capability())) {}
  const NegLock &operator!() const { return *this; }
};

@interface MyInterface {
@private
  Lock lock_;
  int value_;
}

- (void)incrementValue;
- (void)decrementValue;

@end

@implementation MyInterface

- (void)incrementValue {
  AutoLock lock(lock_); // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
  value_ += 1;
}

- (void)decrementValue {
  lock_.Acquire(); // expected-note{{mutex acquired here}} \
                   // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
  value_ -= 1;
} // expected-warning{{mutex 'self->lock_' is still held at the end of function}}

@end

@interface GuardedObject {
@private
#ifdef LATE_PARSING
  int forwardGuarded_ __attribute__((guarded_by(lock_)));
#endif
  Lock lock_;
  int guarded_ __attribute__((guarded_by(lock_)));
  struct Inner {
    int x __attribute__((guarded_by(lock_)));
  } inner_;
}
- (void)accessGuarded;
- (int &)getGuardedRef;
- (const int &)getGuardedConstRef;
@end

@implementation GuardedObject
- (void)accessGuarded {
  guarded_ = 1; // expected-warning{{writing variable 'guarded_' requires holding mutex 'self->lock_' exclusively}}
  inner_.x = 1; // expected-warning{{writing variable 'x' requires holding mutex 'self->lock_' exclusively}}
#ifdef LATE_PARSING
  forwardGuarded_ = 1; // expected-warning{{writing variable 'forwardGuarded_' requires holding mutex 'self->lock_' exclusively}}
#endif
  AutoLock lock(lock_); // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
  guarded_ = 2;
  inner_.x = 2;
#ifdef LATE_PARSING
  forwardGuarded_ = 2;
#endif
}

- (int &)getGuardedRef {
  return guarded_; // expected-warning{{returning variable 'guarded_' by reference requires holding mutex 'self->lock_' exclusively}}
}

- (const int &)getGuardedConstRef {
  return guarded_; // expected-warning{{returning variable 'guarded_' by reference requires holding mutex 'self->lock_'}}
}
@end

@interface ProtectedObject {
@private
  Lock lock_;
  int value_ __attribute__((guarded_by(lock_)));
}
- (void)lockedIncrement __attribute__((requires_capability(lock_)));
- (void)acquireLock __attribute__((acquire_capability(lock_)));
- (void)releaseLock __attribute__((release_capability(lock_)));
- (int)readByRef:(const int &)val;
- (void)mutateInt:(int &)x;
- (void)callLocked;
@end

@implementation ProtectedObject

- (void)lockedIncrement {
  value_ += 1;
}

- (void)acquireLock __attribute__((no_thread_safety_analysis)) {
  lock_.Acquire();
}

- (void)releaseLock __attribute__((no_thread_safety_analysis)) {
  lock_.Release();
}

- (int)readByRef:(const int &)val {
  return val;
}

- (void)mutateInt:(int &)x {
  x = 1;
}

- (void)callLocked {
  [self lockedIncrement]; // expected-warning{{calling function 'lockedIncrement' requires holding mutex 'self->lock_' exclusively}}
  AutoLock lock(lock_); // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
  [self lockedIncrement];
  (void)[self readByRef:value_];
}

@end

void testProtectedObject(ProtectedObject *obj) {
  [obj lockedIncrement]; // expected-warning{{calling function 'lockedIncrement' requires holding mutex 'obj->lock_' exclusively}}
  [obj acquireLock];
  [obj lockedIncrement];
  [obj releaseLock];
}

void testVarMapInvalidationWithObjC(ProtectedObject *obj) {
  int local = 0;
  [obj mutateInt:local];
}

// Objective-C++ ScopedLockable return values (method & @property), ScopedLockable
// reference parameters, callback parameters, and reference alias invalidation.
@interface ObjCXXScopedTest {
@public
  Lock lock_;
  int value_ __attribute__((guarded_by(lock_)));
}
@property (nonatomic, readonly) AutoLock lockProp;
- (AutoLock)lockProp __attribute__((acquire_capability(lock_)));
- (AutoLock)makeLock __attribute__((acquire_capability(lock_)));
- (void)unlockScoped:(AutoLock &) __attribute__((release_capability(lock_))) lock;
- (void)relockScoped:(AutoLock &) __attribute__((acquire_capability(lock_))) lock;
- (void)runCb:(void (*)(void)) __attribute__((requires_capability(lock_))) cb;
- (void)resetLockRef:(Lock *&)ref;
- (void)testScoped;
@end

@implementation ObjCXXScopedTest
- (AutoLock)lockProp { return AutoLock(lock_); } // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
- (AutoLock)makeLock { return AutoLock(lock_); } // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
- (void)unlockScoped:(AutoLock &)lock {
  value_ = 1;
  lock_.Release();
}
- (void)relockScoped:(AutoLock &)lock {
  lock_.Acquire(); // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
  value_ = 2;
}
- (void)runCb:(void (*)(void))cb {
  cb(); // expected-warning{{calling function 'cb' requires holding mutex 'self->lock_' exclusively}}
  AutoLock l(lock_); // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
  cb();
}
- (void)resetLockRef:(Lock *&)ref {
  ref = nullptr;
}
- (void)testScoped {
  {
    AutoLock l = [self makeLock]; // neg-warning{{acquiring mutex 'self->lock_' requires negative capability '!self->lock_'}}
    value_ = 1;
  }
  value_ = 2; // expected-warning{{writing variable 'value_' requires holding mutex 'self->lock_' exclusively}}

  {
    AutoLock l = self.lockProp;
    value_ = 3;
  }
  value_ = 4; // expected-warning{{writing variable 'value_' requires holding mutex 'self->lock_' exclusively}}

  {
    AutoLock l(lock_);
    [self unlockScoped:l];
    value_ = 5; // expected-warning{{writing variable 'value_' requires holding mutex 'self->lock_' exclusively}}
    [self relockScoped:l];
    value_ = 6;
  }
}
@end

void testObjCXXRefAliasInvalidation(ObjCXXScopedTest *obj) {
  Lock *alias = &obj->lock_;
  alias->Acquire(); // expected-note{{mutex acquired here}}
  [obj resetLockRef:alias];
  alias->Release(); // expected-warning{{releasing mutex 'alias' that was not held}}
} // expected-warning{{mutex 'obj->lock_' is still held at the end of function}}

#ifdef NEGATIVE_TEST
@interface NegObject {
@private
  NegLock lock_;
  int value_ __attribute__((guarded_by(lock_)));
}
- (void)acquireNeg __attribute__((acquire_capability(lock_)));
- (void)releaseNeg __attribute__((release_capability(lock_)));
- (void)requiresNotHeld __attribute__((requires_capability(!lock_)));
- (void)runNeg;
@end

@implementation NegObject

- (void)acquireNeg __attribute__((no_thread_safety_analysis)) {
  lock_.Acquire();
}

- (void)releaseNeg __attribute__((no_thread_safety_analysis)) {
  lock_.Release();
}

- (void)requiresNotHeld {
  lock_.Acquire();
  value_ += 1;
  lock_.Release();
}

- (void)runNeg {
  [self requiresNotHeld]; // neg-warning{{calling function 'requiresNotHeld' requires negative capability '!self->lock_'}}
}

@end

void testNegObject(NegObject *obj) {
  [obj acquireNeg];
  [obj releaseNeg];
  [obj requiresNotHeld];
}
#endif

__attribute__((capability("mutex")))
@interface ObjCMutex
- (void)lock __attribute__((acquire_capability()));
- (void)unlock __attribute__((release_capability()));
@end

@implementation ObjCMutex
- (void)lock {}
- (void)unlock {}
@end

__attribute__((capability("role")))
@interface ObjCRole
- (void)enter __attribute__((acquire_capability()));
- (void)leave __attribute__((release_capability()));
@end

@implementation ObjCRole
- (void)enter {}
- (void)leave {}
@end

using ObjCRoleUsing = ObjCRole *;

@interface ObjCMutexOwner {
@private
  ObjCMutex *mutex_;
  ObjCRoleUsing role_;
  int guardedValue_ __attribute__((guarded_by(mutex_)));
  int roleValue_ __attribute__((guarded_by(role_)));
}
- (void)updateGuarded;
@end

@implementation ObjCMutexOwner
- (void)updateGuarded {
  guardedValue_ = 1; // expected-warning{{writing variable 'guardedValue_' requires holding mutex 'self->mutex_' exclusively}}
  [mutex_ lock]; // neg-warning{{acquiring mutex 'self->mutex_' requires negative capability '!self->mutex_'}}
  guardedValue_ = 2;
  [mutex_ unlock];

  roleValue_ = 1; // expected-warning{{writing variable 'roleValue_' requires holding role 'self->role_' exclusively}}
  [role_ enter]; // neg-warning{{acquiring role 'self->role_' requires negative capability '!self->role_'}}
  roleValue_ = 2;
  [role_ leave];
}
@end
