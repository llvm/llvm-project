// RUN: %clang_cc1 -fsyntax-only -Wthread-safety -Wthread-safety-beta -verify %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define GUARDED_BY(x) __attribute__((guarded_by(x)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define RELEASE_SHARED(...) __attribute__((release_shared_capability(__VA_ARGS__)))
#define TRY_ACQUIRE(v, ...) __attribute__((try_acquire_capability(v, __VA_ARGS__)))
#define TRY_ACQUIRE_RANGE(lo, hi, ...) __attribute__((try_acquire_capability_range(lo, hi, __VA_ARGS__)))
#define TRY_ACQUIRE_SHARED_RANGE(lo, hi, ...) __attribute__((try_acquire_shared_capability_range(lo, hi, __VA_ARGS__)))
#define RETURN_RANGE(lo, hi) __attribute__((return_range(lo, hi)))

struct CAPABILITY("mutex") Mutex {};
struct Mutex mu;
int guarded GUARDED_BY(mu);

void unlock(struct Mutex *m) RELEASE(m);
void unlock_shared(struct Mutex *m) RELEASE_SHARED(m);
int raw_trylock(struct Mutex *m) TRY_ACQUIRE(1, m);

//-----------------------------------------//
//  Sema overlap checks between return_range and try_acquire_capability_range
//-----------------------------------------//

int overlap_ok_1(void) RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, mu);
int overlap_ok_2(void) TRY_ACQUIRE_RANGE(0, 100, mu) RETURN_RANGE(-4095, 0);

int disjoint_1(void) RETURN_RANGE(-4095, -1) TRY_ACQUIRE_RANGE(0, 10, mu); // expected-warning {{'try_acquire_capability_range' attribute range [0, 10] does not overlap with 'return_range' [-4095, -1]}}
int disjoint_2(void) TRY_ACQUIRE_RANGE(0, 10, mu) RETURN_RANGE(-4095, -1); // expected-warning {{'try_acquire_capability_range' attribute range [0, 10] does not overlap with 'return_range' [-4095, -1]}}
int disjoint_shared(void) RETURN_RANGE(0, 5) TRY_ACQUIRE_SHARED_RANGE(6, 10, mu); // expected-warning {{'try_acquire_shared_capability_range' attribute range [6, 10] does not overlap with 'return_range' [0, 5]}}

// Redeclarations adding one attribute after the other.
int disjoint_redecl_1(void) RETURN_RANGE(-10, -1);
int disjoint_redecl_1(void) TRY_ACQUIRE_RANGE(0, 0, mu); // expected-warning {{'try_acquire_capability_range' attribute range [0, 0] does not overlap with 'return_range' [-10, -1]}}

int disjoint_redecl_2(void) TRY_ACQUIRE_RANGE(0, 0, mu); // expected-warning {{'try_acquire_capability_range' attribute range [0, 0] does not overlap with 'return_range' [-10, -1]}}
int disjoint_redecl_2(void) RETURN_RANGE(-10, -1);

// Redeclaring with identical return_range must not duplicate the disjointness warning.
int disjoint_no_dup(void) RETURN_RANGE(-10, -1) TRY_ACQUIRE_RANGE(0, 0, mu); // expected-warning {{'try_acquire_capability_range' attribute range [0, 0] does not overlap with 'return_range' [-10, -1]}}
int disjoint_no_dup(void) RETURN_RANGE(-10, -1);

// Calling a function whose try_acquire_capability_range is disjoint from
// return_range never acquires the capability.
void caller_disjoint(void) {
  if (disjoint_1() == 5) {
    guarded = 1; // expected-warning {{writing variable 'guarded' requires holding mutex 'mu' exclusively}}
  }
}

// 64-bit unsigned and enum return types with both attributes.
unsigned long long trylock_u64(struct Mutex *m)
    RETURN_RANGE(18446744073709551610ULL, 18446744073709551615ULL)
    TRY_ACQUIRE_RANGE(18446744073709551615ULL, 18446744073709551615ULL, m);

void caller_u64(void) {
  unsigned long long r = trylock_u64(&mu);
  if (r <= 18446744073709551614ULL)
    return;
  guarded = 1;
  unlock(&mu);
}

enum Status { S_Err = -1, S_Ok = 0, S_Busy = 1 };
enum Status trylock_enum(struct Mutex *m)
    RETURN_RANGE(S_Err, S_Ok) TRY_ACQUIRE_RANGE(S_Ok, S_Busy, m);

void caller_enum(void) {
  if (trylock_enum(&mu) >= S_Ok) {
    guarded = 1;
    unlock(&mu);
  }
}

//-----------------------------------------//
//  Call-site narrowing using return_range
//-----------------------------------------//

int trylock_neg_zero(struct Mutex *m)
    RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, m);

int trylock_shared_neg_zero(struct Mutex *m)
    RETURN_RANGE(-4095, 0) TRY_ACQUIRE_SHARED_RANGE(0, 0, m);

// Success range [0, 100] intersected with return_range [-4095, 0] is [0, 0].
int trylock_partial_overlap(struct Mutex *m)
    RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 100, m);

// Non-zero means [1, 10] when return_range is [0, 10].
int trylock_zero_to_ten(struct Mutex *m)
    RETURN_RANGE(0, 10) TRY_ACQUIRE_RANGE(1, 10, m);

int trylock_switch_fn(struct Mutex *m)
    RETURN_RANGE(-1, 1) TRY_ACQUIRE_RANGE(0, 0, m);

struct Ops {
  int (*trylock)(struct Mutex *m)
      RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, m);
};

void caller_ge_zero(void) {
  // Without return_range, >= 0 would allow positive values outside [0, 0].
  if (trylock_neg_zero(&mu) >= 0) {
    guarded = 1;
    unlock(&mu);
  }
}

void caller_lt_zero_early_return(void) {
  int r = trylock_neg_zero(&mu);
  if (r < 0)
    return;
  guarded = 1;
  unlock(&mu);
}

void caller_shared_ge_zero(void) {
  if (trylock_shared_neg_zero(&mu) >= 0) {
    int v = guarded;
    (void)v;
    unlock_shared(&mu);
  }
}

void caller_partial_overlap(void) {
  if (trylock_partial_overlap(&mu) >= 0) {
    guarded = 1;
    unlock(&mu);
  }
  // 5 is outside return_range [-4095, 0], so this branch is impossible and
  // does not acquire mu.
  if (trylock_partial_overlap(&mu) == 5) {
    guarded = 1; // expected-warning {{writing variable 'guarded' requires holding mutex 'mu' exclusively}}
  }
}

void caller_truth_narrowing(void) {
  // return_range(0, 10) + non-zero => [1, 10] <= [1, 10] => acquires mu.
  if (trylock_zero_to_ten(&mu)) {
    guarded = 1;
    unlock(&mu);
  }
}

void caller_switch_default(void) {
  switch (trylock_switch_fn(&mu)) {
  case -1:
  case 1:
    return;
  default:
    // Only 0 remains in [-1, 1] \ {-1, 1}, so mu is held.
    guarded = 1;
    unlock(&mu);
    break;
  }
}

static inline int is_success(int r) { return r >= 0; }

void caller_inline_helper(void) {
  if (is_success(trylock_neg_zero(&mu))) {
    guarded = 1;
    unlock(&mu);
  }
}

void caller_fp_field(struct Ops *ops) {
  if (ops->trylock(&mu) >= 0) {
    guarded = 1;
    unlock(&mu);
  }
}

//-----------------------------------------//
//  Body verification taking return_range into account
//-----------------------------------------//

int get_err(void) RETURN_RANGE(-4095, -1);

// Helper with return_range(-4095, -1) on failure path of try_acquire_capability_range.
int impl_uses_err_helper(struct Mutex *m) TRY_ACQUIRE_RANGE(0, 0, m) {
  if (!raw_trylock(m))
    return get_err();
  return 0;
}

// Helper whose return_range overlaps the success range must still warn.
int get_maybe_zero(void) RETURN_RANGE(-4095, 0);
int impl_uses_overlapping_helper(struct Mutex *m) TRY_ACQUIRE_RANGE(0, 0, m) { // expected-note {{mutex acquired here}}
  if (!raw_trylock(m))
    return get_maybe_zero(); // expected-warning {{expecting mutex 'm' to be held at the end of function}}
  return 0;
}

// Forwarding an inner trylock with return_range(-4095, 0) into an outer
// trylock with success range [0, 100]: inner failure is in [-4095, -1],
// which cannot fall into [0, 100].
int impl_forwards_inner(struct Mutex *m) TRY_ACQUIRE_RANGE(0, 100, m) {
  return trylock_neg_zero(m);
}

// Function with both return_range and try_acquire_capability_range.
int impl_both_ok(struct Mutex *m)
    RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, m) {
  if (!raw_trylock(m))
    return get_err();
  return 0;
}

int impl_both_bad_ret(struct Mutex *m)
    RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, m) {
  if (!raw_trylock(m))
    return 1; // expected-warning {{returning value 1 outside declared 'return_range' [-4095, 0]}}
  return 0;
}

int impl_both_leak(struct Mutex *m)
    RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, m) {
  if (raw_trylock(m)) // expected-note {{mutex acquired here}}
    return -1; // expected-warning {{mutex 'm' is still held at the end of function}}
  return -1;
}

// Using a narrowed local variable inside a trylock body.
int impl_narrowed_local(struct Mutex *m)
    RETURN_RANGE(-4095, 0) TRY_ACQUIRE_RANGE(0, 0, m) {
  int r = trylock_neg_zero(m);
  if (r < 0)
    return r;
  // r must be 0 here, so m is held.
  return 0;
}
