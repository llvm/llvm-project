	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_i8                     ; -- Begin function abs_sgpr_i8
	.p2align	8
	.type	abs_sgpr_i8,@function
abs_sgpr_i8:                            ; @abs_sgpr_i8
; %bb.0:
	s_sext_i32_i8 s0, s0
	s_abs_i32 s0, s0
	; return to shader part epilog
.Lfunc_end0:
	.size	abs_sgpr_i8, .Lfunc_end0-abs_sgpr_i8
                                        ; -- End function
	.set .Labs_sgpr_i8.num_vgpr, 0
	.set .Labs_sgpr_i8.num_agpr, 0
	.set .Labs_sgpr_i8.numbered_sgpr, 1
	.set .Labs_sgpr_i8.num_named_barrier, 0
	.set .Labs_sgpr_i8.private_seg_size, 0
	.set .Labs_sgpr_i8.uses_vcc, 0
	.set .Labs_sgpr_i8.uses_flat_scratch, 0
	.set .Labs_sgpr_i8.has_dyn_sized_stack, 0
	.set .Labs_sgpr_i8.has_recursion, 0
	.set .Labs_sgpr_i8.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 8
; TotalNumSgprs: 1
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 1
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_i8_neg                 ; -- Begin function abs_sgpr_i8_neg
	.p2align	8
	.type	abs_sgpr_i8_neg,@function
abs_sgpr_i8_neg:                        ; @abs_sgpr_i8_neg
; %bb.0:
	s_sext_i32_i8 s1, s0
	s_ashr_i32 s1, s1, 7
	s_xor_b32 s0, s0, s1
	s_sub_i32 s0, s1, s0
	; return to shader part epilog
.Lfunc_end1:
	.size	abs_sgpr_i8_neg, .Lfunc_end1-abs_sgpr_i8_neg
                                        ; -- End function
	.set .Labs_sgpr_i8_neg.num_vgpr, 0
	.set .Labs_sgpr_i8_neg.num_agpr, 0
	.set .Labs_sgpr_i8_neg.numbered_sgpr, 2
	.set .Labs_sgpr_i8_neg.num_named_barrier, 0
	.set .Labs_sgpr_i8_neg.private_seg_size, 0
	.set .Labs_sgpr_i8_neg.uses_vcc, 0
	.set .Labs_sgpr_i8_neg.uses_flat_scratch, 0
	.set .Labs_sgpr_i8_neg.has_dyn_sized_stack, 0
	.set .Labs_sgpr_i8_neg.has_recursion, 0
	.set .Labs_sgpr_i8_neg.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 16
; TotalNumSgprs: 2
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 2
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_i16                    ; -- Begin function abs_sgpr_i16
	.p2align	8
	.type	abs_sgpr_i16,@function
abs_sgpr_i16:                           ; @abs_sgpr_i16
; %bb.0:
	s_sext_i32_i16 s0, s0
	s_abs_i32 s0, s0
	; return to shader part epilog
.Lfunc_end2:
	.size	abs_sgpr_i16, .Lfunc_end2-abs_sgpr_i16
                                        ; -- End function
	.set .Labs_sgpr_i16.num_vgpr, 0
	.set .Labs_sgpr_i16.num_agpr, 0
	.set .Labs_sgpr_i16.numbered_sgpr, 1
	.set .Labs_sgpr_i16.num_named_barrier, 0
	.set .Labs_sgpr_i16.private_seg_size, 0
	.set .Labs_sgpr_i16.uses_vcc, 0
	.set .Labs_sgpr_i16.uses_flat_scratch, 0
	.set .Labs_sgpr_i16.has_dyn_sized_stack, 0
	.set .Labs_sgpr_i16.has_recursion, 0
	.set .Labs_sgpr_i16.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 8
; TotalNumSgprs: 1
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 1
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	45096
	.long	0
	.long	165608
	.long	0
	.long	45100
	.long	0
	.long	165580
	.long	1
	.long	165584
	.long	1
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_i16_neg                ; -- Begin function abs_sgpr_i16_neg
	.p2align	8
	.type	abs_sgpr_i16_neg,@function
abs_sgpr_i16_neg:                       ; @abs_sgpr_i16_neg
; %bb.0:
	s_sext_i32_i16 s1, s0
	s_ashr_i32 s1, s1, 15
	s_xor_b32 s0, s0, s1
	s_sub_i32 s0, s1, s0
	; return to shader part epilog
.Lfunc_end3:
	.size	abs_sgpr_i16_neg, .Lfunc_end3-abs_sgpr_i16_neg
                                        ; -- End function
	.set .Labs_sgpr_i16_neg.num_vgpr, 0
	.set .Labs_sgpr_i16_neg.num_agpr, 0
	.set .Labs_sgpr_i16_neg.numbered_sgpr, 2
	.set .Labs_sgpr_i16_neg.num_named_barrier, 0
	.set .Labs_sgpr_i16_neg.private_seg_size, 0
	.set .Labs_sgpr_i16_neg.uses_vcc, 0
	.set .Labs_sgpr_i16_neg.uses_flat_scratch, 0
	.set .Labs_sgpr_i16_neg.has_dyn_sized_stack, 0
	.set .Labs_sgpr_i16_neg.has_recursion, 0
	.set .Labs_sgpr_i16_neg.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 16
; TotalNumSgprs: 2
; NumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 2
; NumVGPRsForWavesPerEU: 2
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_i32                    ; -- Begin function abs_sgpr_i32
	.p2align	8
	.type	abs_sgpr_i32,@function
abs_sgpr_i32:                           ; @abs_sgpr_i32
; %bb.0:
	s_abs_i32 s0, s0
	; return to shader part epilog
.Lfunc_end4:
	.size	abs_sgpr_i32, .Lfunc_end4-abs_sgpr_i32
                                        ; -- End function
	.set .Labs_sgpr_i32.num_vgpr, 0
	.set .Labs_sgpr_i32.num_agpr, 0
	.set .Labs_sgpr_i32.numbered_sgpr, 1
	.set .Labs_sgpr_i32.num_named_barrier, 0
	.set .Labs_sgpr_i32.private_seg_size, 0
	.set .Labs_sgpr_i32.uses_vcc, 0
	.set .Labs_sgpr_i32.uses_flat_scratch, 0
	.set .Labs_sgpr_i32.has_dyn_sized_stack, 0
	.set .Labs_sgpr_i32.has_recursion, 0
	.set .Labs_sgpr_i32.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 4
; TotalNumSgprs: 1
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 1
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_i64                    ; -- Begin function abs_sgpr_i64
	.p2align	8
	.type	abs_sgpr_i64,@function
abs_sgpr_i64:                           ; @abs_sgpr_i64
; %bb.0:
	s_ashr_i32 s2, s1, 31
	s_mov_b32 s3, s2
	s_xor_b64 s[0:1], s[0:1], s[2:3]
	s_sub_u32 s0, s0, s2
	s_subb_u32 s1, s1, s2
	; return to shader part epilog
.Lfunc_end5:
	.size	abs_sgpr_i64, .Lfunc_end5-abs_sgpr_i64
                                        ; -- End function
	.set .Labs_sgpr_i64.num_vgpr, 0
	.set .Labs_sgpr_i64.num_agpr, 0
	.set .Labs_sgpr_i64.numbered_sgpr, 4
	.set .Labs_sgpr_i64.num_named_barrier, 0
	.set .Labs_sgpr_i64.private_seg_size, 0
	.set .Labs_sgpr_i64.uses_vcc, 0
	.set .Labs_sgpr_i64.uses_flat_scratch, 0
	.set .Labs_sgpr_i64.has_dyn_sized_stack, 0
	.set .Labs_sgpr_i64.has_recursion, 0
	.set .Labs_sgpr_i64.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 20
; TotalNumSgprs: 4
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 4
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_v4i32                  ; -- Begin function abs_sgpr_v4i32
	.p2align	8
	.type	abs_sgpr_v4i32,@function
abs_sgpr_v4i32:                         ; @abs_sgpr_v4i32
; %bb.0:
	s_abs_i32 s3, s3
	s_abs_i32 s2, s2
	s_abs_i32 s1, s1
	s_abs_i32 s0, s0
	; return to shader part epilog
.Lfunc_end6:
	.size	abs_sgpr_v4i32, .Lfunc_end6-abs_sgpr_v4i32
                                        ; -- End function
	.set .Labs_sgpr_v4i32.num_vgpr, 0
	.set .Labs_sgpr_v4i32.num_agpr, 0
	.set .Labs_sgpr_v4i32.numbered_sgpr, 4
	.set .Labs_sgpr_v4i32.num_named_barrier, 0
	.set .Labs_sgpr_v4i32.private_seg_size, 0
	.set .Labs_sgpr_v4i32.uses_vcc, 0
	.set .Labs_sgpr_v4i32.uses_flat_scratch, 0
	.set .Labs_sgpr_v4i32.has_dyn_sized_stack, 0
	.set .Labs_sgpr_v4i32.has_recursion, 0
	.set .Labs_sgpr_v4i32.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 16
; TotalNumSgprs: 4
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 4
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_i16                    ; -- Begin function abs_vgpr_i16
	.p2align	6
	.type	abs_vgpr_i16,@function
abs_vgpr_i16:                           ; @abs_vgpr_i16
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_bfe_i32 v0, v0, 0, 16
	v_sub_i32_e32 v1, vcc, 0, v0
	v_max_i32_e32 v0, v1, v0
	s_setpc_b64 s[30:31]
.Lfunc_end7:
	.size	abs_vgpr_i16, .Lfunc_end7-abs_vgpr_i16
                                        ; -- End function
	.set .Labs_vgpr_i16.num_vgpr, 2
	.set .Labs_vgpr_i16.num_agpr, 0
	.set .Labs_vgpr_i16.numbered_sgpr, 32
	.set .Labs_vgpr_i16.num_named_barrier, 0
	.set .Labs_vgpr_i16.private_seg_size, 0
	.set .Labs_vgpr_i16.uses_vcc, 1
	.set .Labs_vgpr_i16.uses_flat_scratch, 0
	.set .Labs_vgpr_i16.has_dyn_sized_stack, 0
	.set .Labs_vgpr_i16.has_recursion, 0
	.set .Labs_vgpr_i16.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 24
; TotalNumSgprs: 34
; NumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_i32                    ; -- Begin function abs_vgpr_i32
	.p2align	6
	.type	abs_vgpr_i32,@function
abs_vgpr_i32:                           ; @abs_vgpr_i32
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_sub_i32_e32 v1, vcc, 0, v0
	v_max_i32_e32 v0, v1, v0
	s_setpc_b64 s[30:31]
.Lfunc_end8:
	.size	abs_vgpr_i32, .Lfunc_end8-abs_vgpr_i32
                                        ; -- End function
	.set .Labs_vgpr_i32.num_vgpr, 2
	.set .Labs_vgpr_i32.num_agpr, 0
	.set .Labs_vgpr_i32.numbered_sgpr, 32
	.set .Labs_vgpr_i32.num_named_barrier, 0
	.set .Labs_vgpr_i32.private_seg_size, 0
	.set .Labs_vgpr_i32.uses_vcc, 1
	.set .Labs_vgpr_i32.uses_flat_scratch, 0
	.set .Labs_vgpr_i32.has_dyn_sized_stack, 0
	.set .Labs_vgpr_i32.has_recursion, 0
	.set .Labs_vgpr_i32.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 16
; TotalNumSgprs: 34
; NumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_i64                    ; -- Begin function abs_vgpr_i64
	.p2align	6
	.type	abs_vgpr_i64,@function
abs_vgpr_i64:                           ; @abs_vgpr_i64
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_ashrrev_i32_e32 v2, 31, v1
	v_xor_b32_e32 v0, v0, v2
	v_xor_b32_e32 v1, v1, v2
	v_sub_i32_e32 v0, vcc, v0, v2
	v_subb_u32_e32 v1, vcc, v1, v2, vcc
	s_setpc_b64 s[30:31]
.Lfunc_end9:
	.size	abs_vgpr_i64, .Lfunc_end9-abs_vgpr_i64
                                        ; -- End function
	.set .Labs_vgpr_i64.num_vgpr, 3
	.set .Labs_vgpr_i64.num_agpr, 0
	.set .Labs_vgpr_i64.numbered_sgpr, 32
	.set .Labs_vgpr_i64.num_named_barrier, 0
	.set .Labs_vgpr_i64.private_seg_size, 0
	.set .Labs_vgpr_i64.uses_vcc, 1
	.set .Labs_vgpr_i64.uses_flat_scratch, 0
	.set .Labs_vgpr_i64.has_dyn_sized_stack, 0
	.set .Labs_vgpr_i64.has_recursion, 0
	.set .Labs_vgpr_i64.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 28
; TotalNumSgprs: 34
; NumVgprs: 3
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_v4i32                  ; -- Begin function abs_vgpr_v4i32
	.p2align	6
	.type	abs_vgpr_v4i32,@function
abs_vgpr_v4i32:                         ; @abs_vgpr_v4i32
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_sub_i32_e32 v4, vcc, 0, v0
	v_max_i32_e32 v0, v4, v0
	v_sub_i32_e32 v4, vcc, 0, v1
	v_max_i32_e32 v1, v4, v1
	v_sub_i32_e32 v4, vcc, 0, v2
	v_max_i32_e32 v2, v4, v2
	v_sub_i32_e32 v4, vcc, 0, v3
	v_max_i32_e32 v3, v4, v3
	s_setpc_b64 s[30:31]
.Lfunc_end10:
	.size	abs_vgpr_v4i32, .Lfunc_end10-abs_vgpr_v4i32
                                        ; -- End function
	.set .Labs_vgpr_v4i32.num_vgpr, 5
	.set .Labs_vgpr_v4i32.num_agpr, 0
	.set .Labs_vgpr_v4i32.numbered_sgpr, 32
	.set .Labs_vgpr_v4i32.num_named_barrier, 0
	.set .Labs_vgpr_v4i32.private_seg_size, 0
	.set .Labs_vgpr_v4i32.uses_vcc, 1
	.set .Labs_vgpr_v4i32.uses_flat_scratch, 0
	.set .Labs_vgpr_v4i32.has_dyn_sized_stack, 0
	.set .Labs_vgpr_v4i32.has_recursion, 0
	.set .Labs_vgpr_v4i32.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 40
; TotalNumSgprs: 34
; NumVgprs: 5
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_v2i8                   ; -- Begin function abs_sgpr_v2i8
	.p2align	8
	.type	abs_sgpr_v2i8,@function
abs_sgpr_v2i8:                          ; @abs_sgpr_v2i8
; %bb.0:
	s_sext_i32_i8 s1, s1
	s_sext_i32_i8 s0, s0
	s_abs_i32 s1, s1
	s_lshl_b32 s2, s1, 8
	s_abs_i32 s0, s0
	s_or_b32 s0, s0, s2
	; return to shader part epilog
.Lfunc_end11:
	.size	abs_sgpr_v2i8, .Lfunc_end11-abs_sgpr_v2i8
                                        ; -- End function
	.set .Labs_sgpr_v2i8.num_vgpr, 0
	.set .Labs_sgpr_v2i8.num_agpr, 0
	.set .Labs_sgpr_v2i8.numbered_sgpr, 3
	.set .Labs_sgpr_v2i8.num_named_barrier, 0
	.set .Labs_sgpr_v2i8.private_seg_size, 0
	.set .Labs_sgpr_v2i8.uses_vcc, 0
	.set .Labs_sgpr_v2i8.uses_flat_scratch, 0
	.set .Labs_sgpr_v2i8.has_dyn_sized_stack, 0
	.set .Labs_sgpr_v2i8.has_recursion, 0
	.set .Labs_sgpr_v2i8.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 24
; TotalNumSgprs: 3
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 3
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_v2i8                   ; -- Begin function abs_vgpr_v2i8
	.p2align	6
	.type	abs_vgpr_v2i8,@function
abs_vgpr_v2i8:                          ; @abs_vgpr_v2i8
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_bfe_i32 v0, v0, 0, 8
	v_bfe_i32 v1, v1, 0, 8
	v_sub_i32_e32 v2, vcc, 0, v0
	v_max_i32_e32 v0, v2, v0
	v_sub_i32_e32 v2, vcc, 0, v1
	v_max_i32_e32 v1, v2, v1
	v_lshlrev_b32_e32 v2, 8, v1
	v_or_b32_e32 v0, v0, v2
	s_setpc_b64 s[30:31]
.Lfunc_end12:
	.size	abs_vgpr_v2i8, .Lfunc_end12-abs_vgpr_v2i8
                                        ; -- End function
	.set .Labs_vgpr_v2i8.num_vgpr, 3
	.set .Labs_vgpr_v2i8.num_agpr, 0
	.set .Labs_vgpr_v2i8.numbered_sgpr, 32
	.set .Labs_vgpr_v2i8.num_named_barrier, 0
	.set .Labs_vgpr_v2i8.private_seg_size, 0
	.set .Labs_vgpr_v2i8.uses_vcc, 1
	.set .Labs_vgpr_v2i8.uses_flat_scratch, 0
	.set .Labs_vgpr_v2i8.has_dyn_sized_stack, 0
	.set .Labs_vgpr_v2i8.has_recursion, 0
	.set .Labs_vgpr_v2i8.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 48
; TotalNumSgprs: 34
; NumVgprs: 3
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_v3i8                   ; -- Begin function abs_sgpr_v3i8
	.p2align	8
	.type	abs_sgpr_v3i8,@function
abs_sgpr_v3i8:                          ; @abs_sgpr_v3i8
; %bb.0:
	s_sext_i32_i8 s1, s1
	s_sext_i32_i8 s0, s0
	s_sext_i32_i8 s2, s2
	s_abs_i32 s1, s1
	s_abs_i32 s2, s2
	s_lshl_b32 s1, s1, 8
	s_abs_i32 s0, s0
	s_lshl_b32 s3, s2, 16
	s_or_b32 s0, s0, s1
	s_or_b32 s0, s0, s3
	s_lshr_b32 s1, s0, 8
	; return to shader part epilog
.Lfunc_end13:
	.size	abs_sgpr_v3i8, .Lfunc_end13-abs_sgpr_v3i8
                                        ; -- End function
	.set .Labs_sgpr_v3i8.num_vgpr, 0
	.set .Labs_sgpr_v3i8.num_agpr, 0
	.set .Labs_sgpr_v3i8.numbered_sgpr, 4
	.set .Labs_sgpr_v3i8.num_named_barrier, 0
	.set .Labs_sgpr_v3i8.private_seg_size, 0
	.set .Labs_sgpr_v3i8.uses_vcc, 0
	.set .Labs_sgpr_v3i8.uses_flat_scratch, 0
	.set .Labs_sgpr_v3i8.has_dyn_sized_stack, 0
	.set .Labs_sgpr_v3i8.has_recursion, 0
	.set .Labs_sgpr_v3i8.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 44
; TotalNumSgprs: 4
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 4
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_v3i8                   ; -- Begin function abs_vgpr_v3i8
	.p2align	6
	.type	abs_vgpr_v3i8,@function
abs_vgpr_v3i8:                          ; @abs_vgpr_v3i8
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_bfe_i32 v0, v0, 0, 8
	v_bfe_i32 v1, v1, 0, 8
	v_sub_i32_e32 v3, vcc, 0, v0
	v_max_i32_e32 v0, v3, v0
	v_sub_i32_e32 v3, vcc, 0, v1
	v_max_i32_e32 v1, v3, v1
	v_bfe_i32 v2, v2, 0, 8
	v_lshlrev_b32_e32 v1, 8, v1
	v_or_b32_e32 v0, v0, v1
	v_sub_i32_e32 v1, vcc, 0, v2
	v_max_i32_e32 v2, v1, v2
	v_lshlrev_b32_e32 v1, 16, v2
	v_or_b32_e32 v0, v0, v1
	v_lshrrev_b32_e32 v1, 8, v0
	s_setpc_b64 s[30:31]
.Lfunc_end14:
	.size	abs_vgpr_v3i8, .Lfunc_end14-abs_vgpr_v3i8
                                        ; -- End function
	.set .Labs_vgpr_v3i8.num_vgpr, 4
	.set .Labs_vgpr_v3i8.num_agpr, 0
	.set .Labs_vgpr_v3i8.numbered_sgpr, 32
	.set .Labs_vgpr_v3i8.num_named_barrier, 0
	.set .Labs_vgpr_v3i8.private_seg_size, 0
	.set .Labs_vgpr_v3i8.uses_vcc, 1
	.set .Labs_vgpr_v3i8.uses_flat_scratch, 0
	.set .Labs_vgpr_v3i8.has_dyn_sized_stack, 0
	.set .Labs_vgpr_v3i8.has_recursion, 0
	.set .Labs_vgpr_v3i8.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 76
; TotalNumSgprs: 34
; NumVgprs: 4
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_v2i16                  ; -- Begin function abs_sgpr_v2i16
	.p2align	8
	.type	abs_sgpr_v2i16,@function
abs_sgpr_v2i16:                         ; @abs_sgpr_v2i16
; %bb.0:
	s_ashr_i32 s1, s0, 16
	s_sext_i32_i16 s0, s0
	s_abs_i32 s1, s1
	s_lshl_b32 s1, s1, 16
	s_abs_i32 s0, s0
	s_or_b32 s0, s0, s1
	; return to shader part epilog
.Lfunc_end15:
	.size	abs_sgpr_v2i16, .Lfunc_end15-abs_sgpr_v2i16
                                        ; -- End function
	.set .Labs_sgpr_v2i16.num_vgpr, 0
	.set .Labs_sgpr_v2i16.num_agpr, 0
	.set .Labs_sgpr_v2i16.numbered_sgpr, 2
	.set .Labs_sgpr_v2i16.num_named_barrier, 0
	.set .Labs_sgpr_v2i16.private_seg_size, 0
	.set .Labs_sgpr_v2i16.uses_vcc, 0
	.set .Labs_sgpr_v2i16.uses_flat_scratch, 0
	.set .Labs_sgpr_v2i16.has_dyn_sized_stack, 0
	.set .Labs_sgpr_v2i16.has_recursion, 0
	.set .Labs_sgpr_v2i16.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 24
; TotalNumSgprs: 2
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 2
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_v2i16                  ; -- Begin function abs_vgpr_v2i16
	.p2align	6
	.type	abs_vgpr_v2i16,@function
abs_vgpr_v2i16:                         ; @abs_vgpr_v2i16
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_ashrrev_i32_e32 v1, 16, v0
	v_bfe_i32 v0, v0, 0, 16
	v_sub_i32_e32 v2, vcc, 0, v1
	v_max_i32_e32 v1, v2, v1
	v_sub_i32_e32 v2, vcc, 0, v0
	v_lshlrev_b32_e32 v1, 16, v1
	v_max_i32_e32 v0, v2, v0
	v_or_b32_e32 v0, v0, v1
	s_setpc_b64 s[30:31]
.Lfunc_end16:
	.size	abs_vgpr_v2i16, .Lfunc_end16-abs_vgpr_v2i16
                                        ; -- End function
	.set .Labs_vgpr_v2i16.num_vgpr, 3
	.set .Labs_vgpr_v2i16.num_agpr, 0
	.set .Labs_vgpr_v2i16.numbered_sgpr, 32
	.set .Labs_vgpr_v2i16.num_named_barrier, 0
	.set .Labs_vgpr_v2i16.private_seg_size, 0
	.set .Labs_vgpr_v2i16.uses_vcc, 1
	.set .Labs_vgpr_v2i16.uses_flat_scratch, 0
	.set .Labs_vgpr_v2i16.has_dyn_sized_stack, 0
	.set .Labs_vgpr_v2i16.has_recursion, 0
	.set .Labs_vgpr_v2i16.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 44
; TotalNumSgprs: 34
; NumVgprs: 3
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	3080192
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_sgpr_v3i16                  ; -- Begin function abs_sgpr_v3i16
	.p2align	8
	.type	abs_sgpr_v3i16,@function
abs_sgpr_v3i16:                         ; @abs_sgpr_v3i16
; %bb.0:
	s_ashr_i32 s2, s0, 16
	s_sext_i32_i16 s0, s0
	s_abs_i32 s2, s2
	s_sext_i32_i16 s1, s1
	s_lshl_b32 s2, s2, 16
	s_abs_i32 s0, s0
	s_abs_i32 s1, s1
	s_or_b32 s0, s0, s2
	; return to shader part epilog
.Lfunc_end17:
	.size	abs_sgpr_v3i16, .Lfunc_end17-abs_sgpr_v3i16
                                        ; -- End function
	.set .Labs_sgpr_v3i16.num_vgpr, 0
	.set .Labs_sgpr_v3i16.num_agpr, 0
	.set .Labs_sgpr_v3i16.numbered_sgpr, 3
	.set .Labs_sgpr_v3i16.num_named_barrier, 0
	.set .Labs_sgpr_v3i16.private_seg_size, 0
	.set .Labs_sgpr_v3i16.uses_vcc, 0
	.set .Labs_sgpr_v3i16.uses_flat_scratch, 0
	.set .Labs_sgpr_v3i16.has_dyn_sized_stack, 0
	.set .Labs_sgpr_v3i16.has_recursion, 0
	.set .Labs_sgpr_v3i16.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 32
; TotalNumSgprs: 3
; NumVgprs: 0
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 0
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 3
; NumVGPRsForWavesPerEU: 1
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 0
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.config,"",@progbits
	.long	47176
	.long	0
	.long	47180
	.long	0
	.long	47200
	.long	0
	.long	4
	.long	0
	.long	8
	.long	0
	.text
	.globl	abs_vgpr_v3i16                  ; -- Begin function abs_vgpr_v3i16
	.p2align	6
	.type	abs_vgpr_v3i16,@function
abs_vgpr_v3i16:                         ; @abs_vgpr_v3i16
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_ashrrev_i32_e32 v2, 16, v0
	v_bfe_i32 v1, v1, 0, 16
	v_sub_i32_e32 v3, vcc, 0, v2
	v_bfe_i32 v0, v0, 0, 16
	v_max_i32_e32 v2, v3, v2
	v_sub_i32_e32 v3, vcc, 0, v1
	v_max_i32_e32 v1, v3, v1
	v_sub_i32_e32 v3, vcc, 0, v0
	v_lshlrev_b32_e32 v2, 16, v2
	v_max_i32_e32 v0, v3, v0
	v_or_b32_e32 v0, v0, v2
	s_setpc_b64 s[30:31]
.Lfunc_end18:
	.size	abs_vgpr_v3i16, .Lfunc_end18-abs_vgpr_v3i16
                                        ; -- End function
	.set .Labs_vgpr_v3i16.num_vgpr, 4
	.set .Labs_vgpr_v3i16.num_agpr, 0
	.set .Labs_vgpr_v3i16.numbered_sgpr, 32
	.set .Labs_vgpr_v3i16.num_named_barrier, 0
	.set .Labs_vgpr_v3i16.private_seg_size, 0
	.set .Labs_vgpr_v3i16.uses_vcc, 1
	.set .Labs_vgpr_v3i16.uses_flat_scratch, 0
	.set .Labs_vgpr_v3i16.has_dyn_sized_stack, 0
	.set .Labs_vgpr_v3i16.has_recursion, 0
	.set .Labs_vgpr_v3i16.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 60
; TotalNumSgprs: 34
; NumVgprs: 4
; ScratchSize: 0
; MemoryBound: 0
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 5
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 32
	.set amdgpu.max_num_named_barrier, 0
	.section	.AMDGPU.csdata,"",@progbits
	.section	".note.GNU-stack","",@progbits
	.amd_amdgpu_isa "amdgcn-unknown-unknown-unknown-gfx600"
