// RUN: %clang_cc1 -triple loongarch64 -target-feature +lsx -target-feature +scq \
// RUN:   -emit-llvm -o - -verify=lockfree %s | FileCheck %s
// RUN: %clang_cc1 -triple loongarch64 -target-feature +lsx \
// RUN:   -emit-llvm -o - -verify=nolockfree -DNO_LOCK_FREE %s | FileCheck %s
// RUN: %clang_cc1 -triple loongarch64 -target-feature +scq \
// RUN:   -emit-llvm -o - -verify=nolockfree -DNO_LOCK_FREE %s | FileCheck %s

// lockfree-no-diagnostics

typedef unsigned __int128 u128;

#ifdef NO_LOCK_FREE
_Static_assert(!__atomic_always_lock_free(16, 0), "");
#else
_Static_assert(__atomic_always_lock_free(16, 0), "");
#endif

// CHECK-LABEL: @load(
// CHECK: load atomic i128, ptr %{{.*}} seq_cst, align 16
u128 load(u128 *p) {
  return __atomic_load_n(p, __ATOMIC_SEQ_CST); // nolockfree-warning {{large atomic operation may incur significant performance penalty}}
}

// CHECK-LABEL: @store(
// CHECK: store atomic i128 %{{.*}}, ptr %{{.*}} release, align 16
void store(u128 *p, u128 v) {
  __atomic_store_n(p, v, __ATOMIC_RELEASE); // nolockfree-warning {{large atomic operation may incur significant performance penalty}}
}

// CHECK-LABEL: @cas(
// CHECK: cmpxchg ptr %{{.*}}, i128 %{{.*}}, i128 %{{.*}} acquire acquire, align 16
_Bool cas(u128 *p, u128 *e, u128 d) {
  return __atomic_compare_exchange_n(p, e, d, 0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE); // nolockfree-warning {{large atomic operation may incur significant performance penalty}}
}
