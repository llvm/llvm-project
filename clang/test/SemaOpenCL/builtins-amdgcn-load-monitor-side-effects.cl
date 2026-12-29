// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu12.50-amd-amdhsa -cl-std=CL2.0 -fsyntax-only -Wunused-value -Wassume -verify %s

typedef int int2_t __attribute__((ext_vector_type(2)));
typedef int int4_t __attribute__((ext_vector_type(4)));

void monitor_loads(global int *p32, global int2_t *p64, global int4_t *p128) {
  __builtin_amdgcn_global_load_monitor_b32(p32, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  __builtin_amdgcn_global_load_monitor_b64(p64, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  __builtin_amdgcn_global_load_monitor_b128(p128, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  __builtin_amdgcn_flat_load_monitor_b32(p32, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  __builtin_amdgcn_flat_load_monitor_b64(p64, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  __builtin_amdgcn_flat_load_monitor_b128(p128, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  __builtin_amdgcn_s_monitor_sleep(10);
}

void assume_load(global int *p) {
  // expected-warning@+2 {{assumption is ignored because it contains (potential) side-effects}}
  __builtin_assume(
      __builtin_amdgcn_global_load_monitor_b32(p, __ATOMIC_RELAXED,
                                               __MEMORY_SCOPE_DEVICE));
}
