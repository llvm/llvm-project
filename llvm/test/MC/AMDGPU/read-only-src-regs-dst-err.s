// RUN: not llvm-mc -triple=amdgpu9.00 -filetype=null %s 2>&1 | FileCheck --check-prefixes=CHECK,GFX9 --implicit-check-not=error: %s
// RUN: not llvm-mc -triple=amdgpu12.50 -filetype=null %s 2>&1 | FileCheck --check-prefixes=CHECK,GFX1250 --implicit-check-not=error: %s

// Read-only source registers cannot be encoded as a destination, or in the
// 7-bit SGPR fields of SOPK and SMEM instructions. They used to be accepted
// and truncated, e.g. s_mov_b32 src_flat_scratch_base_lo, s0 was encoded as
// s_mov_b32 s102, s0.

s_mov_b32 src_scc, s0
// CHECK: :[[@LINE-1]]:11: error: invalid operand for instruction

s_mov_b32 src_flat_scratch_base_lo, s0
// GFX9: :[[@LINE-1]]:11: error: src_flat_scratch_base_lo register not available on this GPU
// GFX1250: :[[@LINE-2]]:11: error: invalid operand for instruction

s_add_u32 src_scc, s0, s1
// CHECK: :[[@LINE-1]]:11: error: invalid operand for instruction

v_readfirstlane_b32 src_scc, v0
// CHECK: :[[@LINE-1]]:21: error: invalid operand for instruction

s_movk_i32 src_scc, 5
// CHECK: :[[@LINE-1]]:12: error: invalid operand for instruction

s_getreg_b32 src_scc, hwreg(HW_REG_MODE)
// CHECK: :[[@LINE-1]]:14: error: invalid operand for instruction

s_setreg_b32 hwreg(HW_REG_MODE, 0, 1), src_scc
// CHECK: :[[@LINE-1]]:40: error: invalid operand for instruction

s_fmac_f32 src_scc, s1, s2
// GFX9: :[[@LINE-1]]:1: error: instruction not supported on this GPU (gfx900): s_fmac_f32
// GFX1250: :[[@LINE-2]]:12: error: invalid operand for instruction

s_addk_co_i32 src_scc, 5
// GFX9: :[[@LINE-1]]:1: error: instruction not supported on this GPU (gfx900): s_addk_co_i32
// GFX1250: :[[@LINE-2]]:15: error: invalid operand for instruction

s_load_b32 s0, s[2:3], src_scc
// GFX9: :[[@LINE-1]]:1: error: instruction not supported on this GPU (gfx900): s_load_b32
// GFX1250: :[[@LINE-2]]:24: error: invalid operand for instruction
