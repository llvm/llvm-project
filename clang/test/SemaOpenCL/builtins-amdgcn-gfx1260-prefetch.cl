// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.60 -verify=gfx1260 -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.5 -verify=generic -emit-llvm -o - %s

// gfx1260-no-diagnostics

// th=7 selects the 512B non-speculative HT prefetch hint on gfx1260 and is
// reserved elsewhere.
void test_prefetch_th7(generic void *fptr, global void *gptr) {
  __builtin_amdgcn_flat_prefetch(fptr, 7); // generic-warning {{cache policy uses the reserved th value 7}}
  __builtin_amdgcn_global_prefetch(gptr, 31); // generic-warning {{cache policy uses the reserved th value 7}}
}

void test_prefetch_not_th7(generic void *fptr, global void *gptr) {
  __builtin_amdgcn_flat_prefetch(fptr, 6);
  __builtin_amdgcn_global_prefetch(gptr, 59);
}
