// RUN: llvm-mc -triple=amdgpu11.00-amd-amdhsa --show-inst < %s | FileCheck %s

// CHECK: .amdgcn_target "amdgpu11.00-amd-amdhsa-unknown-gfx1100"
buffer_load_dwordx4 v[0:3], v0, s[0:3], 0, offen offset:4092 slc
// CHECK: buffer_load_b128 v[0:3], v0, s[0:3], 0 offen offset:4092 slc ; <MCInst #{{[0-9]+}} BUFFER_LOAD_DWORDX4_OFFEN_gfx11
// CHECK-NEXT: ;  <MCOperand Reg:VGPR0_VGPR1_VGPR2_VGPR3>
// CHECK-NEXT: ;  <MCOperand Reg:VGPR0>
// CHECK-NEXT: ;  <MCOperand Reg:SGPR0_SGPR1_SGPR2_SGPR3>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:4092>
// CHECK-NEXT: ;  <MCOperand Imm:2>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:1>
// CHECK-NEXT: ;  <MCOperand Imm:0>>
buffer_store_dword v0, v1, s[0:3], 0 offen slc
// CHECK: buffer_store_b32 v0, v1, s[0:3], 0 offen slc ; <MCInst #{{[0-9]+}} BUFFER_STORE_DWORD_OFFEN_gfx11
// CHECK-NEXT: ;  <MCOperand Reg:VGPR0>
// CHECK-NEXT: ;  <MCOperand Reg:VGPR1>
// CHECK-NEXT: ;  <MCOperand Reg:SGPR0_SGPR1_SGPR2_SGPR3>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:2>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:1>
// CHECK-NEXT: ;  <MCOperand Imm:0>>

; Atomics have no swz operand.
buffer_atomic_add v5, v0, s[8:11], s3 idxen offset:4095
// CHECK: buffer_atomic_add_u32 v5, v0, s[8:11], s3 idxen offset:4095 ; <MCInst #{{[0-9]+}} BUFFER_ATOMIC_ADD_IDXEN_gfx11
// CHECK-NEXT: ;  <MCOperand Reg:VGPR5>
// CHECK-NEXT: ;  <MCOperand Reg:VGPR0>
// CHECK-NEXT: ;  <MCOperand Reg:SGPR8_SGPR9_SGPR10_SGPR11>
// CHECK-NEXT: ;  <MCOperand Reg:SGPR3>
// CHECK-NEXT: ;  <MCOperand Imm:4095>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:1>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>>

; tbuffer ops use autogenerate asm parsers
tbuffer_load_format_xyzw v[0:3], v0, s[0:3], 0 format:[BUF_FMT_32_32_SINT] offen offset:4092 slc
// CHECK: tbuffer_load_format_xyzw v[0:3], v0, s[0:3], 0 format:[BUF_FMT_32_32_SINT] offen offset:4092 slc ; <MCInst #{{[0-9]+}} TBUFFER_LOAD_FORMAT_XYZW_OFFEN_gfx11
// CHECK-NEXT: ;  <MCOperand Reg:VGPR0_VGPR1_VGPR2_VGPR3>
// CHECK-NEXT: ;  <MCOperand Reg:VGPR0>
// CHECK-NEXT: ;  <MCOperand Reg:SGPR0_SGPR1_SGPR2_SGPR3>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:4092>
// CHECK-NEXT: ;  <MCOperand Imm:49>
// CHECK-NEXT: ;  <MCOperand Imm:2>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:1>
// CHECK-NEXT: ;  <MCOperand Imm:0>>
tbuffer_store_d16_format_x v0, v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SNORM] offen slc
// CHECK: tbuffer_store_d16_format_x v0, v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SNORM] offen slc ; <MCInst #{{[0-9]+}} TBUFFER_STORE_FORMAT_D16_X_OFFEN_gfx11
// CHECK-NEXT: ;  <MCOperand Reg:VGPR0>
// CHECK-NEXT: ;  <MCOperand Reg:VGPR1>
// CHECK-NEXT: ;  <MCOperand Reg:SGPR0_SGPR1_SGPR2_SGPR3>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:33>
// CHECK-NEXT: ;  <MCOperand Imm:2>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:0>
// CHECK-NEXT: ;  <MCOperand Imm:1>
// CHECK-NEXT: ;  <MCOperand Imm:0>>
