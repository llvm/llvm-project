//===-- include/flang-rt/runtime/lock.h -------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Wraps a mutex

#ifndef FLANG_RT_RUNTIME_LOCK_H_
#define FLANG_RT_RUNTIME_LOCK_H_

#include "terminator.h"
#include "tools.h"

// Avoid <mutex> if possible to avoid introduction of C++ runtime
// library dependence.
#if !defined(_WIN32) && !RT_GPU_TARGET
#define USE_PTHREADS 1
#else
#undef USE_PTHREADS
#endif

#if USE_PTHREADS
#include <pthread.h>
#elif defined(_WIN32)
#include "flang/Common/windows-include.h"
#else
#include <mutex>
#endif

namespace Fortran::runtime {

class Lock {
public:
  // Lock::LifeTime
  // for "Lock"s that are declared with the "static" attribute,
  // define their type to be of Lock::LifeTime::Permanent, where ~Lock() will
  // act as a noop, thus not changing the state of the Lock.
  enum LifeTime { Temporary, Permanent };

#if RT_USE_PSEUDO_LOCK
  // No lock implementation, e.g. for using together
  // with RT_USE_PSEUDO_FILE_UNIT.
  // The users of Lock class may use it under
  // USE_PTHREADS and otherwise, so it has to provide
  // all the interfaces.
  RT_API_ATTRS void Lock(LifeTime) {}
  RT_API_ATTRS void Take() {}
  RT_API_ATTRS bool Try() { return true; }
  RT_API_ATTRS void Drop() {}
  RT_API_ATTRS bool TakeIfNoDeadlock() { return true; }
#elif USE_PTHREADS

  // "Lock"s defined with the "static" attribute should initialize the
  // variables with LifeTime::Permanent.
  Lock(LifeTime lifeTime = Temporary) {
    lifeTime_ = lifeTime;
    pthread_mutex_init(&mutex_, nullptr);
  }
  ~Lock() {
    if (lifeTime_ == Temporary) {
      // Only destroy "Lock"s that are not declared with the "static" attribute.
      pthread_mutex_destroy(&mutex_);
    }
  }
  void Take() {
    auto status{pthread_mutex_lock(&mutex_)};
    if (status) {
      // Lock is in a bad state.
      std::perror("Take() - pthread_mutex_lock() failed");
      std::abort();
    }
    holder_ = pthread_self();
    isBusy_ = true;
  }
  bool TakeIfNoDeadlock() {
    if (isBusy_) {
      auto thisThread{pthread_self()};
      if (pthread_equal(thisThread, holder_)) {
        return false;
      }
    }
    Take();
    return true;
  }
  bool Try() { return pthread_mutex_trylock(&mutex_) == 0; }
  void Drop() {
    isBusy_ = false;
    pthread_mutex_unlock(&mutex_);
  }
#elif defined(_WIN32)
  Lock(LifeTime lifeTime = Temporary) {
    lockTime_ = lifeTime;
    InitializeCriticalSection(&cs_);
  }
  ~Lock() {
    if (lifeTime_ == Temporary) {
      DeleteCriticalSection(&cs_);
    }
  }
  void Take() { EnterCriticalSection(&cs_); }
  bool Try() { return TryEnterCriticalSection(&cs_); }
  void Drop() { LeaveCriticalSection(&cs_); }
#else
  void Lock(LifeTime) {}
  void Take() { mutex_.lock(); }
  bool Try() { return mutex_.try_lock(); }
  void Drop() { mutex_.unlock(); }
#endif

  void CheckLocked(const Terminator &terminator) {
    if (Try()) {
      Drop();
      terminator.Crash("Lock::CheckLocked() failed");
    }
  }

private:
#if RT_USE_PSEUDO_FILE_UNIT
  // No state.
#elif USE_PTHREADS
  LifeTime lifeTime_{Temporary};
  pthread_mutex_t mutex_{};
  volatile bool isBusy_{false};
  volatile pthread_t holder_;
#elif defined(_WIN32)
  CRITICAL_SECTION cs_;
#else
  std::mutex mutex_;
#endif
};

class CriticalSection {
public:
  explicit RT_API_ATTRS CriticalSection(Lock &lock) : lock_{lock} {
    lock_.Take();
  }
  RT_API_ATTRS ~CriticalSection() { lock_.Drop(); }

private:
  Lock &lock_;
};
} // namespace Fortran::runtime

#endif // FLANG_RT_RUNTIME_LOCK_H_
