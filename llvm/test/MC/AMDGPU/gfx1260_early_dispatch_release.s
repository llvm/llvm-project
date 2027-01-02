// RUN: llvm-mc -triple=amdgpu12.60-amd-amdhsa %s | FileCheck -check-prefixes=CHECK,ASM %s
// RUN: llvm-mc -triple=amdgpu12.60-amd-amdhsa -filetype=obj < %s | llvm-objdump -s -j .rodata --disassemble - | FileCheck -check-prefixes=CHECK,OBJDUMP %s

// RUN: not llvm-mc -triple=amdgpu13.10-amd-amdhsa -filetype=null %s 2>&1 | FileCheck -check-prefix=ERR %s
// RUN: not llvm-mc -triple=amdgpu12.50-amd-amdhsa -filetype=null %s 2>&1 | FileCheck -check-prefix=ERR %s

.amdgcn_target "amdgpu12.60-amd-amdhsa--gfx1260"
.amdhsa_code_object_version 5

.rodata
.amdhsa_kernel test_kernel_enable_both
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

  // CHECK: .amdhsa_early_exit_hint_disable 1
  // CHECK-NEXT: .amdhsa_dispatch_ahead 1
  // ERR: [[@LINE+1]]:3: error: directive requires early-dispatch-release
  .amdhsa_early_exit_hint_disable 1
  .amdhsa_dispatch_ahead 1
.end_amdhsa_kernel

.amdhsa_kernel test_kernel_enable_both_order
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

   // CHECK: .amdhsa_early_exit_hint_disable 1
   // CHECK-NEXT: .amdhsa_dispatch_ahead 1
   // ERR: [[@LINE+1]]:3: error: directive requires early-dispatch-release
  .amdhsa_dispatch_ahead 1
  .amdhsa_early_exit_hint_disable 1
.end_amdhsa_kernel


.amdhsa_kernel test_kernel_disable_both
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

  // CHECK: .amdhsa_early_exit_hint_disable 0
  // CHECK-NEXT: .amdhsa_dispatch_ahead 0
  // ERR: [[@LINE+1]]:3: error: directive requires early-dispatch-release
  .amdhsa_dispatch_ahead 0
  .amdhsa_early_exit_hint_disable 0
.end_amdhsa_kernel

.amdhsa_kernel test_kernel_enable_early_exit_hint_disable
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

  // CHECK: .amdhsa_early_exit_hint_disable 1
  // CHECK-NEXT: .amdhsa_dispatch_ahead 0
  // ERR: [[@LINE+1]]:3: error: directive requires early-dispatch-release
  .amdhsa_early_exit_hint_disable 1
  .amdhsa_dispatch_ahead 0
.end_amdhsa_kernel

.amdhsa_kernel test_kernel_enable_dispatch_ahead
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

  // CHECK: .amdhsa_early_exit_hint_disable 0
  // CHECK-NEXT: .amdhsa_dispatch_ahead 1
  // ERR: [[@LINE+1]]:3: error: directive requires early-dispatch-release
  .amdhsa_early_exit_hint_disable 0
  .amdhsa_dispatch_ahead 1
.end_amdhsa_kernel

.set known, 1

.amdhsa_kernel test_expression
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

  // CHECK: .amdhsa_early_exit_hint_disable 1
  // CHECK-NEXT: .amdhsa_dispatch_ahead 1
  // ERR: [[@LINE+1]]:3: error: directive requires early-dispatch-release
  .amdhsa_early_exit_hint_disable known
  .amdhsa_dispatch_ahead known
.end_amdhsa_kernel


.amdhsa_kernel unresolved
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 4

  // ASM: .amdhsa_early_exit_hint_disable (((((((((8388608|(defined_boolean<<22))&~8388608)|(defined_boolean<<23))&~114688)&~4194304)|(defined_boolean<<22))&~8388608)|(defined_boolean<<23))&4194304)>>22
  // ASM-NEXT: .amdhsa_dispatch_ahead (((((((((8388608|(defined_boolean<<22))&~8388608)|(defined_boolean<<23))&~114688)&~4194304)|(defined_boolean<<22))&~8388608)|(defined_boolean<<23))&8388608)>>23

  // OBJDUMP: .amdhsa_early_exit_hint_disable 1
  // OBJDUMP-NEXT: .amdhsa_dispatch_ahead 1
  // ERR: [[@LINE+1]]:3: error: directive requires early-dispatch-release
  .amdhsa_early_exit_hint_disable defined_boolean
  .amdhsa_dispatch_ahead defined_boolean
.end_amdhsa_kernel

.set defined_boolean, 1
