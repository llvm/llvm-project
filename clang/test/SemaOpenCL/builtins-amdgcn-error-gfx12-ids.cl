// RUN: %clang_cc1 -triple amdgpu9.50-- -S -verify -o - %s
// REQUIRES: amdgpu-registered-target

typedef unsigned int uint;

void idtest(global uint* out1, global uint* out2) {
  *out1 = __builtin_amdgcn_wave_id(); //expected-error{{'__builtin_amdgcn_wave_id' needs target feature architected-sgprs}}
  *out2 = __builtin_amdgcn_dispatch_index(); //expected-error{{'__builtin_amdgcn_dispatch_index' needs target feature architected-sgprs}}
}
