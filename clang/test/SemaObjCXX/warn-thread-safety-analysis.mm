// RUN: %clang_cc1 -fsyntax-only -verify=expected -Wthread-safety -Wthread-safety-beta -Wno-objc-root-class %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected,neg -Wthread-safety -Wthread-safety-beta -Wthread-safety-negative -Wno-objc-root-class %s
// RUN: %clang_cc1 -fsyntax-only -verify=expected -fexperimental-late-parse-attributes -DLATE_PARSING -Wthread-safety -Wthread-safety-beta -Wno-objc-root-class %s

#include "thread-safety-analysis.h"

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
