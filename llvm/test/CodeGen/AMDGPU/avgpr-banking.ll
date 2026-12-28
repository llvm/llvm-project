; REQUIRES: asserts

; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-avgpr-banking=1 \
; RUN:     -debug-only=machine-scheduler %s -o - 2>&1 \
; RUN:     | FileCheck %s -check-prefixes=BANK,NOSPILL \
; RUN:     -implicit-check-not="Region is known to spill" \
; RUN:     -implicit-check-not="Reverting scheduling"
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-avgpr-banking=0 \
; RUN:     -debug-only=machine-scheduler %s -o - 2>&1 \
; RUN:     | FileCheck %s -check-prefixes=NOBANK,NOSPILL
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-use-amdgpu-trackers=1 \
; RUN:     -amdgpu-avgpr-banking=1 -debug-only=machine-scheduler %s -o - 2>&1 \
; RUN:     | FileCheck %s -check-prefixes=BANK,NOSPILL \
; RUN:     -implicit-check-not="Region is known to spill" \
; RUN:     -implicit-check-not="Reverting scheduling"
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-use-amdgpu-trackers=1 \
; RUN:     -amdgpu-avgpr-banking=0 -debug-only=machine-scheduler %s -o - 2>&1 \
; RUN:     | FileCheck %s -check-prefixes=NOBANK,NOSPILL

; Nearly all of this kernel's vector pressure sits in av_* values, which the
; register allocator may place in either the ArchVGPR or the AGPR bank.
;
; The IR is shared with coexec-rewrite-mfma.ll, reduced there from a
; Triton-generated GEMM with 30 MFMAs in a phi-carried loop.

; BANK: Region register pressure: VGPRs: {{[0-9]+}} (AV: {{[0-9]+}}) AGPRs: {{[0-9]+}}
; NOBANK: Region register pressure: VGPRs: {{[0-9]+}} (AV: {{[0-9]+}}) AGPRs: {{[0-9]+}}

; The two stages report these in either order depending on the tracker in use.
; NOBANK-DAG: Region is known to spill
; NOBANK-DAG: Reverting scheduling for region

; The checks above are what the scheduler predicts. Neither configuration
; spills in the end.
; NOSPILL: ScratchSize: 0

@lds = internal addrspace(3) global <8 x half> poison, align 16

define amdgpu_kernel void @mfma_loop_high_av_pressure(ptr addrspace(4) %inputs) #0 {
entry:
  %i = load <8 x half>, ptr addrspace(3) @lds, align 16
  %i1 = shufflevector <8 x half> %i, <8 x half> zeroinitializer, <2 x i32> <i32 0, i32 1>
  %i2 = shufflevector <8 x half> %i, <8 x half> zeroinitializer, <2 x i32> <i32 2, i32 3>
  br label %loop

loop:                                                ; preds = %loop, %entry
  %i3 = phi float [ 0.000000e+00, %entry ], [ %i52, %loop ]
  %i4 = phi float [ 0.000000e+00, %entry ], [ %i53, %loop ]
  %i5 = phi float [ 0.000000e+00, %entry ], [ %i60, %loop ]
  %i6 = phi float [ 0.000000e+00, %entry ], [ %i61, %loop ]
  %i7 = phi float [ 0.000000e+00, %entry ], [ %i62, %loop ]
  %i8 = phi float [ 0.000000e+00, %entry ], [ %i63, %loop ]
  %i9 = phi float [ 0.000000e+00, %entry ], [ %i70, %loop ]
  %i10 = phi float [ 0.000000e+00, %entry ], [ %i71, %loop ]
  %i11 = phi float [ 0.000000e+00, %entry ], [ %i72, %loop ]
  %i12 = phi float [ 0.000000e+00, %entry ], [ %i73, %loop ]
  %i13 = phi float [ 0.000000e+00, %entry ], [ %i79, %loop ]
  %i14 = phi float [ 0.000000e+00, %entry ], [ %i80, %loop ]
  %i15 = phi float [ 0.000000e+00, %entry ], [ %i81, %loop ]
  %i16 = phi float [ 0.000000e+00, %entry ], [ %i86, %loop ]
  %i17 = phi float [ 0.000000e+00, %entry ], [ %i87, %loop ]
  %i18 = phi float [ 0.000000e+00, %entry ], [ %i92, %loop ]
  %i19 = phi float [ 0.000000e+00, %entry ], [ %i93, %loop ]
  %i20 = phi float [ 0.000000e+00, %entry ], [ %i99, %loop ]
  %i21 = phi float [ 0.000000e+00, %entry ], [ %i100, %loop ]
  %i22 = phi float [ 0.000000e+00, %entry ], [ %i23, %loop ]
  %i23 = phi float [ 0.000000e+00, %entry ], [ %i105, %loop ]
  %i24 = phi float [ 0.000000e+00, %entry ], [ %i112, %loop ]
  %i25 = phi float [ 0.000000e+00, %entry ], [ %i113, %loop ]
  %i26 = phi float [ 0.000000e+00, %entry ], [ %i114, %loop ]
  %i27 = phi float [ 0.000000e+00, %entry ], [ %i115, %loop ]
  %i28 = phi float [ 0.000000e+00, %entry ], [ %i122, %loop ]
  %i29 = phi float [ 0.000000e+00, %entry ], [ %i123, %loop ]
  %i30 = phi float [ 0.000000e+00, %entry ], [ %i124, %loop ]
  %i31 = phi float [ 0.000000e+00, %entry ], [ %i125, %loop ]
  %i32 = phi float [ 0.000000e+00, %entry ], [ %i132, %loop ]
  %i33 = phi float [ 0.000000e+00, %entry ], [ %i133, %loop ]
  %i34 = phi float [ 0.000000e+00, %entry ], [ %i134, %loop ]
  %i35 = phi float [ 0.000000e+00, %entry ], [ %i135, %loop ]
  %i36 = phi float [ 0.000000e+00, %entry ], [ %i140, %loop ]
  %i37 = phi float [ 0.000000e+00, %entry ], [ %i141, %loop ]
  %i38 = phi float [ 0.000000e+00, %entry ], [ %i146, %loop ]
  %i39 = phi float [ 0.000000e+00, %entry ], [ %i147, %loop ]
  %i40 = phi float [ 0.000000e+00, %entry ], [ %i152, %loop ]
  %i41 = phi float [ 0.000000e+00, %entry ], [ %i40, %loop ]
  %p0 = phi float [ 0.000000e+00, %entry ], [ %e0, %loop ]
  %p1 = phi float [ 0.000000e+00, %entry ], [ %e1, %loop ]
  %i42 = phi <2 x half> [ %i1, %entry ], [ zeroinitializer, %loop ]
  %i43 = phi <2 x half> [ %i2, %entry ], [ zeroinitializer, %loop ]
  %i44 = phi <8 x half> [ zeroinitializer, %entry ], [ <half 0.000000e+00, half 0.000000e+00, half poison, half poison, half poison, half poison, half poison, half poison>, %loop ]
  %z1.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 1
  %z1 = load <8 x half>, ptr addrspace(4) %z1.ptr, align 16
  %z2.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 2
  %z2 = load <8 x half>, ptr addrspace(4) %z2.ptr, align 16
  %z3.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 3
  %z3 = load <8 x half>, ptr addrspace(4) %z3.ptr, align 16
  %z4.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 4
  %z4 = load <8 x half>, ptr addrspace(4) %z4.ptr, align 16
  %z5.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 5
  %z5 = load <8 x half>, ptr addrspace(4) %z5.ptr, align 16
  %z6.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 6
  %z6 = load <8 x half>, ptr addrspace(4) %z6.ptr, align 16
  %z7.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 7
  %z7 = load <8 x half>, ptr addrspace(4) %z7.ptr, align 16
  %z8.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 8
  %z8 = load <8 x half>, ptr addrspace(4) %z8.ptr, align 16
  %z9.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 9
  %z9 = load <8 x half>, ptr addrspace(4) %z9.ptr, align 16
  %z10.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 10
  %z10 = load <8 x half>, ptr addrspace(4) %z10.ptr, align 16
  %z11.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 11
  %z11 = load <8 x half>, ptr addrspace(4) %z11.ptr, align 16
  %z12.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 12
  %z12 = load <8 x half>, ptr addrspace(4) %z12.ptr, align 16
  %z13.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 13
  %z13 = load <8 x half>, ptr addrspace(4) %z13.ptr, align 16
  %z14.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 14
  %z14 = load <8 x half>, ptr addrspace(4) %z14.ptr, align 16
  %z15.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 15
  %z15 = load <8 x half>, ptr addrspace(4) %z15.ptr, align 16
  %z16.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 16
  %z16 = load <8 x half>, ptr addrspace(4) %z16.ptr, align 16
  %z17.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 17
  %z17 = load <8 x half>, ptr addrspace(4) %z17.ptr, align 16
  %z18.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 18
  %z18 = load <8 x half>, ptr addrspace(4) %z18.ptr, align 16
  %z19.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 19
  %z19 = load <8 x half>, ptr addrspace(4) %z19.ptr, align 16
  %z20.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 20
  %z20 = load <8 x half>, ptr addrspace(4) %z20.ptr, align 16
  %z21.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 21
  %z21 = load <8 x half>, ptr addrspace(4) %z21.ptr, align 16
  %z22.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 22
  %z22 = load <8 x half>, ptr addrspace(4) %z22.ptr, align 16
  %z23.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 23
  %z23 = load <8 x half>, ptr addrspace(4) %z23.ptr, align 16
  %z24.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 24
  %z24 = load <8 x half>, ptr addrspace(4) %z24.ptr, align 16
  %z25.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 25
  %z25 = load <8 x half>, ptr addrspace(4) %z25.ptr, align 16
  %z26.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 26
  %z26 = load <8 x half>, ptr addrspace(4) %z26.ptr, align 16
  %z27.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 27
  %z27 = load <8 x half>, ptr addrspace(4) %z27.ptr, align 16
  %z28.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 28
  %z28 = load <8 x half>, ptr addrspace(4) %z28.ptr, align 16
  %z29.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 29
  %z29 = load <8 x half>, ptr addrspace(4) %z29.ptr, align 16
  %z30.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 30
  %z30 = load <8 x half>, ptr addrspace(4) %z30.ptr, align 16
  %z31.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 31
  %z31 = load <8 x half>, ptr addrspace(4) %z31.ptr, align 16
  %z32.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 32
  %z32 = load <8 x half>, ptr addrspace(4) %z32.ptr, align 16
  %z33.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 33
  %z33 = load <8 x half>, ptr addrspace(4) %z33.ptr, align 16
  %z34.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 34
  %z34 = load <8 x half>, ptr addrspace(4) %z34.ptr, align 16
  %z35.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 35
  %z35 = load <8 x half>, ptr addrspace(4) %z35.ptr, align 16
  %z36.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 36
  %z36 = load <8 x half>, ptr addrspace(4) %z36.ptr, align 16
  %z37.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 37
  %z37 = load <8 x half>, ptr addrspace(4) %z37.ptr, align 16
  %z38.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 38
  %z38 = load <8 x half>, ptr addrspace(4) %z38.ptr, align 16
  %z39.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 39
  %z39 = load <8 x half>, ptr addrspace(4) %z39.ptr, align 16
  %z40.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 40
  %z40 = load <8 x half>, ptr addrspace(4) %z40.ptr, align 16
  %z41.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 41
  %z41 = load <8 x half>, ptr addrspace(4) %z41.ptr, align 16
  %z42.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 42
  %z42 = load <8 x half>, ptr addrspace(4) %z42.ptr, align 16
  %z43.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 43
  %z43 = load <8 x half>, ptr addrspace(4) %z43.ptr, align 16
  %z44.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 44
  %z44 = load <8 x half>, ptr addrspace(4) %z44.ptr, align 16
  %z45.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 45
  %z45 = load <8 x half>, ptr addrspace(4) %z45.ptr, align 16
  %z46.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 46
  %z46 = load <8 x half>, ptr addrspace(4) %z46.ptr, align 16
  %z47.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 47
  %z47 = load <8 x half>, ptr addrspace(4) %z47.ptr, align 16
  %z48.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 48
  %z48 = load <8 x half>, ptr addrspace(4) %z48.ptr, align 16
  %z49.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 49
  %z49 = load <8 x half>, ptr addrspace(4) %z49.ptr, align 16
  %z50.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 50
  %z50 = load <8 x half>, ptr addrspace(4) %z50.ptr, align 16
  %z51.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 51
  %z51 = load <8 x half>, ptr addrspace(4) %z51.ptr, align 16
  %z52.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 52
  %z52 = load <8 x half>, ptr addrspace(4) %z52.ptr, align 16
  %z53.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 53
  %z53 = load <8 x half>, ptr addrspace(4) %z53.ptr, align 16
  %z54.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 54
  %z54 = load <8 x half>, ptr addrspace(4) %z54.ptr, align 16
  %z55.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 55
  %z55 = load <8 x half>, ptr addrspace(4) %z55.ptr, align 16
  %z56.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 56
  %z56 = load <8 x half>, ptr addrspace(4) %z56.ptr, align 16
  %z57.ptr = getelementptr <8 x half>, ptr addrspace(4) %inputs, i32 57
  %z57 = load <8 x half>, ptr addrspace(4) %z57.ptr, align 16
  %i45 = shufflevector <2 x half> %i42, <2 x half> %i43, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %i46 = shufflevector <8 x half> %i45, <8 x half> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 poison, i32 poison>
  %i47 = shufflevector <8 x half> %i45, <8 x half> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 8, i32 9>
  %i48 = insertelement <4 x float> zeroinitializer, float %i3, i64 2
  %i49 = insertelement <4 x float> %i48, float %i4, i64 3
  %i50 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %i46, <8 x half> %z1, <4 x float> %i49, i32 0, i32 0, i32 0)
  %i51 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z2, <8 x half> %z3, <4 x float> %i50, i32 0, i32 0, i32 0)
  %i52 = extractelement <4 x float> %i51, i64 2
  %i53 = extractelement <4 x float> %i51, i64 3
  %i54 = insertelement <4 x float> zeroinitializer, float %i5, i64 0
  %i55 = insertelement <4 x float> %i54, float %i6, i64 1
  %i56 = insertelement <4 x float> %i55, float %i7, i64 2
  %i57 = insertelement <4 x float> %i56, float %i8, i64 3
  %i58 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z4, <8 x half> %z5, <4 x float> %i57, i32 0, i32 0, i32 0)
  %i59 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z6, <8 x half> %z7, <4 x float> %i58, i32 0, i32 0, i32 0)
  %i60 = extractelement <4 x float> %i59, i64 0
  %i61 = extractelement <4 x float> %i59, i64 1
  %i62 = extractelement <4 x float> %i59, i64 2
  %i63 = extractelement <4 x float> %i59, i64 3
  %i64 = insertelement <4 x float> zeroinitializer, float %i9, i64 0
  %i65 = insertelement <4 x float> %i64, float %i10, i64 1
  %i66 = insertelement <4 x float> %i65, float %i11, i64 2
  %i67 = insertelement <4 x float> %i66, float %i12, i64 3
  %i68 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z8, <8 x half> %z9, <4 x float> %i67, i32 0, i32 0, i32 0)
  %i69 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z10, <8 x half> %z11, <4 x float> %i68, i32 0, i32 0, i32 0)
  %i70 = extractelement <4 x float> %i69, i64 0
  %i71 = extractelement <4 x float> %i69, i64 1
  %i72 = extractelement <4 x float> %i69, i64 2
  %i73 = extractelement <4 x float> %i69, i64 3
  %i74 = insertelement <4 x float> zeroinitializer, float %i13, i64 0
  %i75 = insertelement <4 x float> %i74, float %i14, i64 1
  %i76 = insertelement <4 x float> %i75, float %i15, i64 2
  %i77 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z12, <8 x half> %z13, <4 x float> %i76, i32 0, i32 0, i32 0)
  %i78 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z14, <8 x half> %z15, <4 x float> %i77, i32 0, i32 0, i32 0)
  %i79 = extractelement <4 x float> %i78, i64 0
  %i80 = extractelement <4 x float> %i78, i64 1
  %i81 = extractelement <4 x float> %i78, i64 2
  %i82 = insertelement <4 x float> zeroinitializer, float %i16, i64 2
  %i83 = insertelement <4 x float> %i82, float %i17, i64 3
  %i84 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z16, <8 x half> %z17, <4 x float> %i83, i32 0, i32 0, i32 0)
  %i85 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z18, <8 x half> %z19, <4 x float> %i84, i32 0, i32 0, i32 0)
  %i86 = extractelement <4 x float> %i85, i64 2
  %i87 = extractelement <4 x float> %i85, i64 3
  %i88 = insertelement <4 x float> zeroinitializer, float %i18, i64 0
  %i89 = insertelement <4 x float> %i88, float %i19, i64 1
  %i90 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z20, <8 x half> %z21, <4 x float> %i89, i32 0, i32 0, i32 0)
  %i91 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z22, <8 x half> %z23, <4 x float> %i90, i32 0, i32 0, i32 0)
  %i92 = extractelement <4 x float> %i91, i64 0
  %i93 = extractelement <4 x float> %i91, i64 1
  %i94 = shufflevector <8 x half> zeroinitializer, <8 x half> %i44, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 8, i32 9>
  %i95 = insertelement <4 x float> zeroinitializer, float %i20, i64 0
  %i96 = insertelement <4 x float> %i95, float %i21, i64 1
  %i97 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %i94, <8 x half> %z24, <4 x float> %i96, i32 0, i32 0, i32 0)
  %i98 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z25, <8 x half> %z26, <4 x float> %i97, i32 0, i32 0, i32 0)
  %i99 = extractelement <4 x float> %i98, i64 0
  %i100 = extractelement <4 x float> %i98, i64 1
  %i101 = insertelement <4 x float> poison, float %i22, i64 0
  %i102 = insertelement <4 x float> %i101, float %i23, i64 0
  %i103 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z27, <8 x half> %z28, <4 x float> %i102, i32 0, i32 0, i32 0)
  %i104 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z29, <8 x half> %z30, <4 x float> %i103, i32 0, i32 0, i32 0)
  %i105 = extractelement <4 x float> %i104, i64 0
  %i106 = insertelement <4 x float> zeroinitializer, float %i24, i64 0
  %i107 = insertelement <4 x float> %i106, float %i25, i64 1
  %i108 = insertelement <4 x float> %i107, float %i26, i64 2
  %i109 = insertelement <4 x float> %i108, float %i27, i64 3
  %i110 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %i47, <8 x half> %z31, <4 x float> %i109, i32 0, i32 0, i32 0)
  %i111 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z32, <8 x half> %z33, <4 x float> %i110, i32 0, i32 0, i32 0)
  %i112 = extractelement <4 x float> %i111, i64 0
  %i113 = extractelement <4 x float> %i111, i64 1
  %i114 = extractelement <4 x float> %i111, i64 2
  %i115 = extractelement <4 x float> %i111, i64 3
  %i116 = insertelement <4 x float> zeroinitializer, float %i28, i64 0
  %i117 = insertelement <4 x float> %i116, float %i29, i64 1
  %i118 = insertelement <4 x float> %i117, float %i30, i64 2
  %i119 = insertelement <4 x float> %i118, float %i31, i64 3
  %i120 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z34, <8 x half> %z35, <4 x float> %i119, i32 0, i32 0, i32 0)
  %i121 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z36, <8 x half> %z37, <4 x float> %i120, i32 0, i32 0, i32 0)
  %i122 = extractelement <4 x float> %i121, i64 0
  %i123 = extractelement <4 x float> %i121, i64 1
  %i124 = extractelement <4 x float> %i121, i64 2
  %i125 = extractelement <4 x float> %i121, i64 3
  %i126 = insertelement <4 x float> zeroinitializer, float %i32, i64 0
  %i127 = insertelement <4 x float> %i126, float %i33, i64 1
  %i128 = insertelement <4 x float> %i127, float %i34, i64 2
  %i129 = insertelement <4 x float> %i128, float %i35, i64 3
  %i130 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z38, <8 x half> %z39, <4 x float> %i129, i32 0, i32 0, i32 0)
  %i131 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z40, <8 x half> %z41, <4 x float> %i130, i32 0, i32 0, i32 0)
  %i132 = extractelement <4 x float> %i131, i64 0
  %i133 = extractelement <4 x float> %i131, i64 1
  %i134 = extractelement <4 x float> %i131, i64 2
  %i135 = extractelement <4 x float> %i131, i64 3
  %i136 = insertelement <4 x float> zeroinitializer, float %i36, i64 0
  %i137 = insertelement <4 x float> %i136, float %i37, i64 1
  %i138 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z42, <8 x half> %z43, <4 x float> %i137, i32 0, i32 0, i32 0)
  %i139 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z44, <8 x half> %z45, <4 x float> %i138, i32 0, i32 0, i32 0)
  %i140 = extractelement <4 x float> %i139, i64 0
  %i141 = extractelement <4 x float> %i139, i64 1
  %i142 = insertelement <4 x float> zeroinitializer, float %i38, i64 0
  %i143 = insertelement <4 x float> %i142, float %i39, i64 1
  %i144 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z46, <8 x half> %z47, <4 x float> %i143, i32 0, i32 0, i32 0)
  %i145 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z48, <8 x half> %z49, <4 x float> %i144, i32 0, i32 0, i32 0)
  %i146 = extractelement <4 x float> %i145, i64 0
  %i147 = extractelement <4 x float> %i145, i64 1
  %i148 = insertelement <4 x float> <float 0.000000e+00, float 1.000000e+00, float 0.000000e+00, float 0.000000e+00>, float %i40, i64 2
  %i149 = insertelement <4 x float> %i148, float %i41, i64 3
  %i150 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z50, <8 x half> %z51, <4 x float> %i149, i32 0, i32 0, i32 0)
  %i151 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z52, <8 x half> %z53, <4 x float> %i150, i32 0, i32 0, i32 0)
  %i152 = extractelement <4 x float> %i151, i64 0
  %x0 = insertelement <4 x float> zeroinitializer, float %p0, i64 0
  %x1 = insertelement <4 x float> %x0, float %p1, i64 1
  %x2 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z54, <8 x half> %z55, <4 x float> %x1, i32 0, i32 0, i32 0)
  %x3 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z56, <8 x half> %z57, <4 x float> %x2, i32 0, i32 0, i32 0)
  %e0 = extractelement <4 x float> %x3, i64 0
  %e1 = extractelement <4 x float> %x3, i64 1
  br label %loop
}

declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half>, <8 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg)

attributes #0 = { "amdgpu-flat-work-group-size"="1,256" }
