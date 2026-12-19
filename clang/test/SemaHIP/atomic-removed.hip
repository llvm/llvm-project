// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x hip -fno-spell-checking -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -fno-spell-checking -w -Wno-error -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple spirv64-amd-amdhsa -x hip -fcuda-is-device -fno-spell-checking -fsyntax-only -verify %s

#if __has_builtin(__hip_atomic_load) || \
    __has_builtin(__hip_atomic_store) || \
    __has_builtin(__hip_atomic_exchange) || \
    __has_builtin(__hip_atomic_compare_exchange_strong) || \
    __has_builtin(__hip_atomic_compare_exchange_weak) || \
    __has_builtin(__hip_atomic_fetch_add) || \
    __has_builtin(__hip_atomic_fetch_sub) || \
    __has_builtin(__hip_atomic_fetch_and) || \
    __has_builtin(__hip_atomic_fetch_or) || \
    __has_builtin(__hip_atomic_fetch_xor) || \
    __has_builtin(__hip_atomic_fetch_min) || \
    __has_builtin(__hip_atomic_fetch_max)
#error Removed HIP atomics must not be advertised as builtins.
#endif

#if !__has_builtin(__scoped_atomic_load_n) || \
    !__has_builtin(__scoped_atomic_store_n) || \
    !__has_builtin(__scoped_atomic_exchange_n) || \
    !__has_builtin(__scoped_atomic_compare_exchange_n) || \
    !__has_builtin(__scoped_atomic_fetch_add) || \
    !__has_builtin(__scoped_atomic_fetch_sub) || \
    !__has_builtin(__scoped_atomic_fetch_and) || \
    !__has_builtin(__scoped_atomic_fetch_or) || \
    !__has_builtin(__scoped_atomic_fetch_xor) || \
    !__has_builtin(__scoped_atomic_fetch_min) || \
    !__has_builtin(__scoped_atomic_fetch_max)
#error Scoped atomic replacements must still be available.
#endif

// The old constants stay defined so argument lookup does not mask the
// migration diagnostics. They retain their original numerical values.
static_assert(__HIP_MEMORY_SCOPE_SINGLETHREAD == 1, "");
static_assert(__HIP_MEMORY_SCOPE_WAVEFRONT == 2, "");
static_assert(__HIP_MEMORY_SCOPE_WORKGROUP == 3, "");
static_assert(__HIP_MEMORY_SCOPE_AGENT == 4, "");
static_assert(__HIP_MEMORY_SCOPE_SYSTEM == 5, "");
static_assert(__HIP_MEMORY_SCOPE_CLUSTER == 6, "");

#define HOST_DEVICE __attribute__((host, device))

HOST_DEVICE void test(int *p, int *expected, int v, int scope) {
  __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); // expected-error {{builtin '__hip_atomic_load' is unsupported; use '__scoped_atomic_load_n' instead}}
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, scope); // expected-error {{builtin '__hip_atomic_store' is unsupported; use '__scoped_atomic_store_n' instead}}
  ::__hip_atomic_exchange(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WAVEFRONT); // expected-error {{builtin '__hip_atomic_exchange' is unsupported; use '__scoped_atomic_exchange_n' instead}}
  __hip_atomic_compare_exchange_strong(p, expected, v, __ATOMIC_RELAXED,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); // expected-error@-1 {{builtin '__hip_atomic_compare_exchange_strong' is unsupported; use '__scoped_atomic_compare_exchange' instead}}
  __hip_atomic_compare_exchange_weak(p, expected, v, __ATOMIC_RELAXED,
                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); // expected-error@-1 {{builtin '__hip_atomic_compare_exchange_weak' is unsupported; use '__scoped_atomic_compare_exchange' instead}}
  __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SINGLETHREAD); // expected-error {{builtin '__hip_atomic_fetch_add' is unsupported; use '__scoped_atomic_fetch_add' instead}}
  __hip_atomic_fetch_sub(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WAVEFRONT); // expected-error {{builtin '__hip_atomic_fetch_sub' is unsupported; use '__scoped_atomic_fetch_sub' instead}}
  __hip_atomic_fetch_and(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); // expected-error {{builtin '__hip_atomic_fetch_and' is unsupported; use '__scoped_atomic_fetch_and' instead}}
  __hip_atomic_fetch_or(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); // expected-error {{builtin '__hip_atomic_fetch_or' is unsupported; use '__scoped_atomic_fetch_or' instead}}
  __hip_atomic_fetch_xor(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); // expected-error {{builtin '__hip_atomic_fetch_xor' is unsupported; use '__scoped_atomic_fetch_xor' instead}}
  __hip_atomic_fetch_min(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_CLUSTER); // expected-error {{builtin '__hip_atomic_fetch_min' is unsupported; use '__scoped_atomic_fetch_min' instead}}
  __hip_atomic_fetch_max(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SINGLETHREAD); // expected-error {{builtin '__hip_atomic_fetch_max' is unsupported; use '__scoped_atomic_fetch_max' instead}}
}

// These errors are for unresolved builtin names, not declared functions.
HOST_DEVICE void __hip_atomic_store(float *, float, int, int);
namespace fallback {
struct Value {};
HOST_DEVICE void __hip_atomic_load(Value *, int, int);
}

HOST_DEVICE void test_fallback(float *p, fallback::Value *q) {
  __hip_atomic_store(p, 0.0f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); // Found by ADL.
  fallback::__hip_atomic_fetch_add(p, 1, __ATOMIC_RELAXED, 1); // expected-error {{no member named '__hip_atomic_fetch_add' in namespace 'fallback'}}
}
