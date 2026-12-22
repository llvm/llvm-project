// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu12.50-amd-amdhsa -cl-std=CL2.0 -fsyntax-only -Wunused-value -Wassume -verify %s

typedef int int2_t __attribute__((ext_vector_type(2)));
typedef int int4_t __attribute__((ext_vector_type(4)));

void cooperative_atomic_loads(global int *p32, global int2_t *p64,
                              global int4_t *p128) {
  // expected-warning@+1 {{ignoring return value of function declared with const attribute}}
  __builtin_amdgcn_cooperative_atomic_load_32x4B(p32, __ATOMIC_ACQUIRE, "");
  // expected-warning@+1 {{ignoring return value of function declared with const attribute}}
  __builtin_amdgcn_cooperative_atomic_load_16x8B(p64, __ATOMIC_ACQUIRE, "");
  // expected-warning@+1 {{ignoring return value of function declared with const attribute}}
  __builtin_amdgcn_cooperative_atomic_load_8x16B(p128, __ATOMIC_ACQUIRE, "");
}

void assume_load(global int *p) {
  __builtin_assume(
      __builtin_amdgcn_cooperative_atomic_load_32x4B(p, __ATOMIC_ACQUIRE, ""));
}
