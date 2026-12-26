// RUN: not llvm-mc -triple=amdgpu12.60-amd-amdhsa -filetype=null %s 2>&1 | FileCheck -implicit-check-not=error %s

// FIXME: Parser should not quit parsing directives after first error
.amdhsa_kernel test_kernel_0
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4
  // CHECK: [[@LINE+1]]:35: error: value out of range
  .amdhsa_early_exit_hint_disable 2

  // FIXME: Spurious error
  // CHECK: [[@LINE+1]]:1: error: unknown directive
.end_amdhsa_kernel

.amdhsa_kernel test_kernel_1
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

  // CHECK: [[@LINE+1]]:26: error: value out of range
  .amdhsa_dispatch_ahead 2

// CHECK: [[@LINE+1]]:1: error: unknown directive
.end_amdhsa_kernel

