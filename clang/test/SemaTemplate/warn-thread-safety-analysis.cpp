// RUN: %clang_cc1 -std=c++11 %s -verify -Wthread-safety-analysis
// RUN: %clang_cc1 -std=c++20 %s -verify -Wthread-safety-analysis

class Mutex {
public:
  void Lock() __attribute__((exclusive_lock_function()));
  void Unlock() __attribute__((unlock_function()));
};

class A {
public:
  Mutex mu1, mu2;

  void foo() __attribute__((exclusive_locks_required(mu1))) __attribute__((exclusive_locks_required(mu2))) {}

  template <class T> void bar() __attribute__((exclusive_locks_required(mu1))) __attribute__((exclusive_locks_required(mu2))) {
    foo();
  }
};

void f() {
  A a;
  a.mu1.Lock();
  a.mu2.Lock();
  a.bar<int>();
  a.mu2.Unlock();
  a.bar<int>(); // expected-warning {{calling function 'bar<int>' requires holding mutex 'a.mu2' exclusively}}
  a.mu1.Unlock();
  a.bar<int>(); // expected-warning {{calling function 'bar<int>' requires holding mutex 'a.mu1' exclusively}} \
                   expected-warning {{calling function 'bar<int>' requires holding mutex 'a.mu2' exclusively}}
}

namespace TryAcquireTemplateTests {

class __attribute__((capability("mutex"))) CapMutex {
public:
  void Lock() __attribute__((acquire_capability()));
  void ReaderLock() __attribute__((acquire_shared_capability()));
  void Unlock() __attribute__((release_capability()));
  void ReaderUnlock() __attribute__((release_shared_capability()));
  bool TryLock() __attribute__((try_acquire_capability(true)));
  bool ReaderTryLock() __attribute__((try_acquire_shared_capability(true)));
};

CapMutex globalMu;

#if __cplusplus >= 202002L
template <typename T>
constexpr T kZeroVarTmpl = 0;

template <typename T>
struct ConstexprDtorBox {
  T v;
  constexpr ~ConstexprDtorBox() {}
};

template <typename T>
int tryConstexprDtorRange(bool ok)
    __attribute__((try_acquire_capability_range(kZeroVarTmpl<T>,
                                                ConstexprDtorBox<T>{1}.v,
                                                globalMu))) {
  if (ok) {
    globalMu.Lock();
    return 1;
  }
  return -1;
}

void callConstexprDtorRange() {
  int r = tryConstexprDtorRange<int>(true);
  if (r >= 0 && r <= 1) {
    globalMu.Unlock(); // expected-warning {{releasing mutex 'globalMu' that was not held}}
  }
}
#endif

} // namespace TryAcquireTemplateTests
