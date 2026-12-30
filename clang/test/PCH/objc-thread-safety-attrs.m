// Test without PCH.
// RUN: %clang_cc1 -include %s -fsyntax-only -verify -Wthread-safety -Wno-objc-root-class %s
// RUN: %clang_cc1 -include %s -fsyntax-only -verify -Wthread-safety -Wno-objc-root-class -fobjc-arc %s

// Test with PCH.
// RUN: %clang_cc1 -emit-pch -o %t %s -Wno-objc-root-class
// RUN: %clang_cc1 -include-pch %t -fsyntax-only -verify -Wthread-safety -Wno-objc-root-class %s
// RUN: %clang_cc1 -emit-pch -o %t.arc %s -Wno-objc-root-class -fobjc-arc
// RUN: %clang_cc1 -include-pch %t.arc -fsyntax-only -verify -Wthread-safety -Wno-objc-root-class -fobjc-arc %s

#ifndef HEADER
#define HEADER

typedef signed char BOOL;
#define YES ((BOOL)1)

#define CAPABILITY(x) __attribute__((capability(x)))
#define REENTRANT_CAPABILITY __attribute__((reentrant_capability))
#define GUARDED_BY(x) __attribute__((guarded_by(x)))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define TRY_ACQUIRE(...) __attribute__((try_acquire_capability(__VA_ARGS__)))
#define EXCLUDES(...) __attribute__((locks_excluded(__VA_ARGS__)))
#define RETURN_CAPABILITY(x) __attribute__((lock_returned(x)))

CAPABILITY("mutex")
@interface PCHLock
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
- (BOOL)tryLock TRY_ACQUIRE(YES);
@end

CAPABILITY("mutex") REENTRANT_CAPABILITY
@interface PCHReentrantLock : PCHLock
@end

@interface PCHAccount {
@public
  PCHLock *_lock;
  PCHReentrantLock *_rlock;
  int _balance GUARDED_BY(_lock);
}
- (void)depositImpl:(int)x REQUIRES(_lock);
- (void)withdrawImpl:(int)x REQUIRES(self.lockProp);
- (void)runWithCallback:(void (*)(void))REQUIRES(_lock) cb;
- (void)excludedMethod EXCLUDES(_lock);
- (PCHLock *)getLock RETURN_CAPABILITY(_lock);
@property(readonly) PCHLock *lockProp;
@end

#else

@implementation PCHAccount
- (void)depositImpl:(int)x {
  _balance += x;
}
- (void)withdrawImpl:(int)x {
  [self.lockProp unlock];
  [self.lockProp lock];
}
- (void)runWithCallback:(void (*)(void))cb {
  cb(); // expected-warning{{calling function 'cb' requires holding mutex 'self->_lock' exclusively}}
  [_lock lock];
  cb();
  [_lock unlock];
}
- (void)excludedMethod {
  [_lock lock];
  _balance = 0;
  [_lock unlock];
}
- (PCHLock *)getLock {
  return _lock;
}
- (PCHLock *)lockProp {
  return _lock;
}
@end

void testPCH(PCHAccount *a) {
  a->_balance = 1; // expected-warning{{writing variable '_balance' requires holding mutex 'a->_lock' exclusively}}
  [a depositImpl:1]; // expected-warning{{calling function 'depositImpl:' requires holding mutex 'a->_lock' exclusively}}
  [a withdrawImpl:1]; // expected-warning{{calling function 'withdrawImpl:' requires holding mutex 'a->lockProp()' exclusively}}

  [[a getLock] lock];
  a->_balance = 2;
  [a depositImpl:2];
  [a excludedMethod]; // expected-warning{{cannot call function 'excludedMethod' while mutex 'a->_lock' is held}}
  [[a getLock] unlock];

  if ([a->_lock tryLock]) {
    a->_balance = 3;
    [a->_lock unlock];
  }

  [a->_rlock lock];
  [a->_rlock lock];
  [a->_rlock unlock];
  [a->_rlock unlock];
}

#endif
