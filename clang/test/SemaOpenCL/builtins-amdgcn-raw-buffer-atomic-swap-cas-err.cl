// RUN: %clang_cc1 -triple amdgcn-unknown-unknown -target-cpu gfx900 -fsyntax-only -verify %s
// REQUIRES: amdgpu-registered-target

void test_policy(__amdgpu_buffer_rsrc_t rsrc, int policy) {
  __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(17, rsrc, 4, 8, policy); // expected-error{{must be a constant integer}}
  __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(17, 29, rsrc, 4, 8, policy); // expected-error{{must be a constant integer}}
}

void test_arg_count(__amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(17, rsrc, 4, 8); // expected-error{{too few arguments}}
  __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(17, rsrc, 4, 8, 0, 0); // expected-error{{too many arguments}}
  __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(17, 29, rsrc, 4, 8); // expected-error{{too few arguments}}
  __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(17, 29, rsrc, 4, 8, 0, 0); // expected-error{{too many arguments}}
}

void test_resource(__global int *ptr) {
  __builtin_amdgcn_raw_ptr_buffer_atomic_swap_i32(17, ptr, 4, 8, 0); // expected-error{{incompatible type '__amdgpu_buffer_rsrc_t'}}
  __builtin_amdgcn_raw_ptr_buffer_atomic_cmpswap_i32(17, 29, ptr, 4, 8, 0); // expected-error{{incompatible type '__amdgpu_buffer_rsrc_t'}}
}
