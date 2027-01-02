// RUN: llvm-mc -triple=amdgpu11.00-amd-amdhsa --show-inst=compact < %s | FileCheck %s

// CHECK: .amdgcn_target "amdgpu11.00-amd-amdhsa-unknown-gfx1100"
buffer_load_dwordx4 v[0:3], v0, s[0:3], 0, offen offset:4092 slc
// CHECK: buffer_load_b128 v[0:3], v0, s[0:3], 0 offen offset:4092 slc ; inst: BUFFER_LOAD_DWORDX4_OFFEN_gfx11(reg:VGPR0_VGPR1_VGPR2_VGPR3, reg:VGPR0, reg:SGPR0_SGPR1_SGPR2_SGPR3, imm:0, imm:4092, imm:2, imm:0, imm:0, imm:0, imm:1, imm:0)
buffer_store_dword v0, v1, s[0:3], 0 offen slc
// CHECK: buffer_store_b32 v0, v1, s[0:3], 0 offen slc ; inst: BUFFER_STORE_DWORD_OFFEN_gfx11(reg:VGPR0, reg:VGPR1, reg:SGPR0_SGPR1_SGPR2_SGPR3, imm:0, imm:0, imm:2, imm:0, imm:0, imm:0, imm:1, imm:0)

; Atomics have no swz operand.
buffer_atomic_add v5, v0, s[8:11], s3 idxen offset:4095
// CHECK: buffer_atomic_add_u32 v5, v0, s[8:11], s3 idxen offset:4095 ; inst: BUFFER_ATOMIC_ADD_IDXEN_gfx11(reg:VGPR5, reg:VGPR0, reg:SGPR8_SGPR9_SGPR10_SGPR11, reg:SGPR3, imm:4095, imm:0, imm:1, imm:0, imm:0)

; tbuffer ops use autogenerate asm parsers
tbuffer_load_format_xyzw v[0:3], v0, s[0:3], 0 format:[BUF_FMT_32_32_SINT] offen offset:4092 slc
// CHECK: tbuffer_load_format_xyzw v[0:3], v0, s[0:3], 0 format:[BUF_FMT_32_32_SINT] offen offset:4092 slc ; inst: TBUFFER_LOAD_FORMAT_XYZW_OFFEN_gfx11(reg:VGPR0_VGPR1_VGPR2_VGPR3, reg:VGPR0, reg:SGPR0_SGPR1_SGPR2_SGPR3, imm:0, imm:4092, imm:49, imm:2, imm:0, imm:0, imm:1, imm:0)
tbuffer_store_d16_format_x v0, v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SNORM] offen slc
// CHECK: tbuffer_store_d16_format_x v0, v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SNORM] offen slc ; inst: TBUFFER_STORE_FORMAT_D16_X_OFFEN_gfx11(reg:VGPR0, reg:VGPR1, reg:SGPR0_SGPR1_SGPR2_SGPR3, imm:0, imm:0, imm:33, imm:2, imm:0, imm:0, imm:1, imm:0)
