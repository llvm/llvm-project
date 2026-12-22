// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu9.42-- -verify -S -o - %s
// RUN: %clang_cc1 -triple amdgpu9.50-- -verify -S -o - %s
// RUN: %clang_cc1 -triple amdgpu10.10-- -verify -S -o - %s
// RUN: %clang_cc1 -triple amdgpu11.00-- -verify -S -o - %s
// RUN: %clang_cc1 -triple amdgpu12.00-- -verify -S -o - %s

void test_buffer_wbinvl1_builtins() {
  __builtin_amdgcn_buffer_wbinvl1(); // expected-error {{'__builtin_amdgcn_buffer_wbinvl1' needs target feature buffer-wbinvl1-insts}}
  __builtin_amdgcn_buffer_wbinvl1_vol(); // expected-error {{'__builtin_amdgcn_buffer_wbinvl1_vol' needs target feature buffer-wbinvl1-insts,ci-insts}}
}
