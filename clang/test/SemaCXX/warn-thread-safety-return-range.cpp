// RUN: %clang_cc1 -fsyntax-only -std=c++17 -Wthread-safety -Wthread-safety-beta -verify %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define GUARDED_BY(x) __attribute__((guarded_by(x)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define TRY_ACQUIRE(...) __attribute__((try_acquire_capability(__VA_ARGS__)))
#define TRY_ACQUIRE_RANGE(lo, hi, ...) __attribute__((try_acquire_capability_range(lo, hi, __VA_ARGS__)))
#define RETURN_RANGE(lo, hi) __attribute__((return_range(lo, hi)))

class CAPABILITY("mutex") Mutex {
public:
  void unlock() RELEASE();
  int raw_try() TRY_ACQUIRE(1);
  [[clang::return_range(-4095, 0), clang::try_acquire_capability_range(0, 0)]]
  int try_lock_errno();
};

Mutex global_mu;
int global_x GUARDED_BY(global_mu);

void call_member() {
  if (global_mu.try_lock_errno() >= 0) {
    global_x = 1;
    global_mu.unlock();
  }
}

// Template disjointness check between return_range and try_acquire_capability_range.
template <int RLo, int RHi, int SLo, int SHi>
int tmpl_trylock()
    RETURN_RANGE(RLo, RHi) TRY_ACQUIRE_RANGE(SLo, SHi, global_mu); // expected-warning {{'try_acquire_capability_range' attribute range [1, 5] does not overlap with 'return_range' [-10, 0]}}

void use_tmpl_trylock() {
  if (tmpl_trylock<-10, 0, 0, 0>() >= 0) {
    global_x = 1;
    global_mu.unlock();
  }
  (void)tmpl_trylock<-10, 0, 1, 5>(); // expected-note {{in instantiation of function template specialization 'tmpl_trylock<-10, 0, 1, 5>' requested here}}
}

// Late-parsed class member with both return_range and try_acquire_capability_range.
struct Holder {
  Mutex mu;
  int x GUARDED_BY(mu);

  int trylock_ok() RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, mu);
  int trylock_disjoint() RETURN_RANGE(-4095, -1) TRY_ACQUIRE_RANGE(0, 0, mu); // expected-warning {{'try_acquire_capability_range' attribute range [0, 0] does not overlap with 'return_range' [-4095, -1]}}

  void use() {
    if (trylock_ok() >= 0) {
      x = 1;
      mu.unlock();
    }
  }
};
