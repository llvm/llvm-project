// RUN: llvm-mc -triple=amdgpu9.50-amd-amdhsa --show-inst=compact < %s | FileCheck %s

// CHECK: .amdgcn_target "amdgpu9.50-amd-amdhsa-unknown-gfx950"
buffer_load_dword off, s[8:11], 0 lds
// CHECK: buffer_load_dword off, s[8:11], 0 lds ; inst: BUFFER_LOAD_DWORD_LDS_OFFSET_gfx90a(reg:SGPR8_SGPR9_SGPR10_SGPR11, imm:0, imm:0, imm:0, imm:0, imm:0, imm:1, imm:0, imm:0, imm:0)
buffer_load_dword v18, s[8:11], 0 offen lds
// CHECK: buffer_load_dword v18, s[8:11], 0 offen lds ; inst: BUFFER_LOAD_DWORD_LDS_OFFEN_gfx90a(reg:VGPR18, reg:SGPR8_SGPR9_SGPR10_SGPR11, imm:0, imm:0, imm:0, imm:0, imm:0, imm:1, imm:0, imm:1, imm:0)
buffer_load_dword v18, s[8:11], 0 idxen lds
// CHECK: buffer_load_dword v18, s[8:11], 0 idxen lds ; inst: BUFFER_LOAD_DWORD_LDS_IDXEN_gfx90a(reg:VGPR18, reg:SGPR8_SGPR9_SGPR10_SGPR11, imm:0, imm:0, imm:0, imm:0, imm:0, imm:1, imm:1, imm:0, imm:0)
