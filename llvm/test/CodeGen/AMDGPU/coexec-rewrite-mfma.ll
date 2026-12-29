; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-sched-strategy=coexec --enable-post-misched=0 %s -o - 2>&1 | FileCheck %s

; The coexec scheduler strategy pushes RewriteMFMAForm into its pipeline so MFMA
; chains can be rewritten to the AGPR form when ArchVGPR pressure is excessive.
;
; This IR is reduced from a Triton-generated GEMM kernel with multiple (30 to be
; exact) MFMAs in a phi-carried loop with high VGPR pressure. The MFMAs form 15
; accumulator chains. Converting 14 of them already brings both regions under
; the ArchVGPR limit; the last one shares a register with a DS_READ address, so
; it would need a 192-bit bridge copy at loop frequency to buy no further spill
; relief. It is left in VGPR form.
;
; The MFMA inputs that were zero in the reduced kernel are distinct loads from
; constant memory, so that they stay separate values live across the loop.

; CHECK-LABEL: v5_local_prefetch:
; CHECK-COUNT-28: v_mfma_f32_16x16x32_f16 a
; CHECK-COUNT-2: v_mfma_f32_16x16x32_f16 v
; CHECK-NOT: v_mfma_f32_16x16x32_f16

@lds = internal addrspace(3) global <8 x half> poison, align 16

define amdgpu_kernel void @v5_local_prefetch(ptr addrspace(4) %inputs) #0 {
.lr.ph:
  %0 = load <8 x half>, ptr addrspace(3) @lds, align 16
  %1 = shufflevector <8 x half> %0, <8 x half> zeroinitializer, <2 x i32> <i32 0, i32 1>
  %2 = shufflevector <8 x half> %0, <8 x half> zeroinitializer, <2 x i32> <i32 2, i32 3>
  br label %3

3:                                                ; preds = %3, %.lr.ph
  %4 = phi float [ 0.000000e+00, %.lr.ph ], [ %53, %3 ]
  %5 = phi float [ 0.000000e+00, %.lr.ph ], [ %54, %3 ]
  %6 = phi float [ 0.000000e+00, %.lr.ph ], [ %61, %3 ]
  %7 = phi float [ 0.000000e+00, %.lr.ph ], [ %62, %3 ]
  %8 = phi float [ 0.000000e+00, %.lr.ph ], [ %63, %3 ]
  %9 = phi float [ 0.000000e+00, %.lr.ph ], [ %64, %3 ]
  %10 = phi float [ 0.000000e+00, %.lr.ph ], [ %71, %3 ]
  %11 = phi float [ 0.000000e+00, %.lr.ph ], [ %72, %3 ]
  %12 = phi float [ 0.000000e+00, %.lr.ph ], [ %73, %3 ]
  %13 = phi float [ 0.000000e+00, %.lr.ph ], [ %74, %3 ]
  %14 = phi float [ 0.000000e+00, %.lr.ph ], [ %80, %3 ]
  %15 = phi float [ 0.000000e+00, %.lr.ph ], [ %81, %3 ]
  %16 = phi float [ 0.000000e+00, %.lr.ph ], [ %82, %3 ]
  %17 = phi float [ 0.000000e+00, %.lr.ph ], [ %87, %3 ]
  %18 = phi float [ 0.000000e+00, %.lr.ph ], [ %88, %3 ]
  %19 = phi float [ 0.000000e+00, %.lr.ph ], [ %93, %3 ]
  %20 = phi float [ 0.000000e+00, %.lr.ph ], [ %94, %3 ]
  %21 = phi float [ 0.000000e+00, %.lr.ph ], [ %100, %3 ]
  %22 = phi float [ 0.000000e+00, %.lr.ph ], [ %101, %3 ]
  %23 = phi float [ 0.000000e+00, %.lr.ph ], [ %24, %3 ]
  %24 = phi float [ 0.000000e+00, %.lr.ph ], [ %106, %3 ]
  %25 = phi float [ 0.000000e+00, %.lr.ph ], [ %113, %3 ]
  %26 = phi float [ 0.000000e+00, %.lr.ph ], [ %114, %3 ]
  %27 = phi float [ 0.000000e+00, %.lr.ph ], [ %115, %3 ]
  %28 = phi float [ 0.000000e+00, %.lr.ph ], [ %116, %3 ]
  %29 = phi float [ 0.000000e+00, %.lr.ph ], [ %123, %3 ]
  %30 = phi float [ 0.000000e+00, %.lr.ph ], [ %124, %3 ]
  %31 = phi float [ 0.000000e+00, %.lr.ph ], [ %125, %3 ]
  %32 = phi float [ 0.000000e+00, %.lr.ph ], [ %126, %3 ]
  %33 = phi float [ 0.000000e+00, %.lr.ph ], [ %133, %3 ]
  %34 = phi float [ 0.000000e+00, %.lr.ph ], [ %134, %3 ]
  %35 = phi float [ 0.000000e+00, %.lr.ph ], [ %135, %3 ]
  %36 = phi float [ 0.000000e+00, %.lr.ph ], [ %136, %3 ]
  %37 = phi float [ 0.000000e+00, %.lr.ph ], [ %141, %3 ]
  %38 = phi float [ 0.000000e+00, %.lr.ph ], [ %142, %3 ]
  %39 = phi float [ 0.000000e+00, %.lr.ph ], [ %147, %3 ]
  %40 = phi float [ 0.000000e+00, %.lr.ph ], [ %148, %3 ]
  %41 = phi float [ 0.000000e+00, %.lr.ph ], [ %153, %3 ]
  %42 = phi float [ 0.000000e+00, %.lr.ph ], [ %41, %3 ]
  %p0 = phi float [ 0.000000e+00, %.lr.ph ], [ %e0, %3 ]
  %p1 = phi float [ 0.000000e+00, %.lr.ph ], [ %e1, %3 ]
  %43 = phi <2 x half> [ %1, %.lr.ph ], [ zeroinitializer, %3 ]
  %44 = phi <2 x half> [ %2, %.lr.ph ], [ zeroinitializer, %3 ]
  %45 = phi <8 x half> [ zeroinitializer, %.lr.ph ], [ <half 0.000000e+00, half 0.000000e+00, half poison, half poison, half poison, half poison, half poison, half poison>, %3 ]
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
  %46 = shufflevector <2 x half> %43, <2 x half> %44, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %47 = shufflevector <8 x half> %46, <8 x half> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 poison, i32 poison>
  %48 = shufflevector <8 x half> %46, <8 x half> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 8, i32 9>
  %49 = insertelement <4 x float> zeroinitializer, float %4, i64 2
  %50 = insertelement <4 x float> %49, float %5, i64 3
  %51 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %47, <8 x half> %z1, <4 x float> %50, i32 0, i32 0, i32 0)
  %52 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z2, <8 x half> %z3, <4 x float> %51, i32 0, i32 0, i32 0)
  %53 = extractelement <4 x float> %52, i64 2
  %54 = extractelement <4 x float> %52, i64 3
  %55 = insertelement <4 x float> zeroinitializer, float %6, i64 0
  %56 = insertelement <4 x float> %55, float %7, i64 1
  %57 = insertelement <4 x float> %56, float %8, i64 2
  %58 = insertelement <4 x float> %57, float %9, i64 3
  %59 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z4, <8 x half> %z5, <4 x float> %58, i32 0, i32 0, i32 0)
  %60 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z6, <8 x half> %z7, <4 x float> %59, i32 0, i32 0, i32 0)
  %61 = extractelement <4 x float> %60, i64 0
  %62 = extractelement <4 x float> %60, i64 1
  %63 = extractelement <4 x float> %60, i64 2
  %64 = extractelement <4 x float> %60, i64 3
  %65 = insertelement <4 x float> zeroinitializer, float %10, i64 0
  %66 = insertelement <4 x float> %65, float %11, i64 1
  %67 = insertelement <4 x float> %66, float %12, i64 2
  %68 = insertelement <4 x float> %67, float %13, i64 3
  %69 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z8, <8 x half> %z9, <4 x float> %68, i32 0, i32 0, i32 0)
  %70 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z10, <8 x half> %z11, <4 x float> %69, i32 0, i32 0, i32 0)
  %71 = extractelement <4 x float> %70, i64 0
  %72 = extractelement <4 x float> %70, i64 1
  %73 = extractelement <4 x float> %70, i64 2
  %74 = extractelement <4 x float> %70, i64 3
  %75 = insertelement <4 x float> zeroinitializer, float %14, i64 0
  %76 = insertelement <4 x float> %75, float %15, i64 1
  %77 = insertelement <4 x float> %76, float %16, i64 2
  %78 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z12, <8 x half> %z13, <4 x float> %77, i32 0, i32 0, i32 0)
  %79 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z14, <8 x half> %z15, <4 x float> %78, i32 0, i32 0, i32 0)
  %80 = extractelement <4 x float> %79, i64 0
  %81 = extractelement <4 x float> %79, i64 1
  %82 = extractelement <4 x float> %79, i64 2
  %83 = insertelement <4 x float> zeroinitializer, float %17, i64 2
  %84 = insertelement <4 x float> %83, float %18, i64 3
  %85 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z16, <8 x half> %z17, <4 x float> %84, i32 0, i32 0, i32 0)
  %86 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z18, <8 x half> %z19, <4 x float> %85, i32 0, i32 0, i32 0)
  %87 = extractelement <4 x float> %86, i64 2
  %88 = extractelement <4 x float> %86, i64 3
  %89 = insertelement <4 x float> zeroinitializer, float %19, i64 0
  %90 = insertelement <4 x float> %89, float %20, i64 1
  %91 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z20, <8 x half> %z21, <4 x float> %90, i32 0, i32 0, i32 0)
  %92 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z22, <8 x half> %z23, <4 x float> %91, i32 0, i32 0, i32 0)
  %93 = extractelement <4 x float> %92, i64 0
  %94 = extractelement <4 x float> %92, i64 1
  %95 = shufflevector <8 x half> zeroinitializer, <8 x half> %45, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 8, i32 9>
  %96 = insertelement <4 x float> zeroinitializer, float %21, i64 0
  %97 = insertelement <4 x float> %96, float %22, i64 1
  %98 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %95, <8 x half> %z24, <4 x float> %97, i32 0, i32 0, i32 0)
  %99 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z25, <8 x half> %z26, <4 x float> %98, i32 0, i32 0, i32 0)
  %100 = extractelement <4 x float> %99, i64 0
  %101 = extractelement <4 x float> %99, i64 1
  %102 = insertelement <4 x float> poison, float %23, i64 0
  %103 = insertelement <4 x float> %102, float %24, i64 0
  %104 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z27, <8 x half> %z28, <4 x float> %103, i32 0, i32 0, i32 0)
  %105 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z29, <8 x half> %z30, <4 x float> %104, i32 0, i32 0, i32 0)
  %106 = extractelement <4 x float> %105, i64 0
  %107 = insertelement <4 x float> zeroinitializer, float %25, i64 0
  %108 = insertelement <4 x float> %107, float %26, i64 1
  %109 = insertelement <4 x float> %108, float %27, i64 2
  %110 = insertelement <4 x float> %109, float %28, i64 3
  %111 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %48, <8 x half> %z31, <4 x float> %110, i32 0, i32 0, i32 0)
  %112 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z32, <8 x half> %z33, <4 x float> %111, i32 0, i32 0, i32 0)
  %113 = extractelement <4 x float> %112, i64 0
  %114 = extractelement <4 x float> %112, i64 1
  %115 = extractelement <4 x float> %112, i64 2
  %116 = extractelement <4 x float> %112, i64 3
  %117 = insertelement <4 x float> zeroinitializer, float %29, i64 0
  %118 = insertelement <4 x float> %117, float %30, i64 1
  %119 = insertelement <4 x float> %118, float %31, i64 2
  %120 = insertelement <4 x float> %119, float %32, i64 3
  %121 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z34, <8 x half> %z35, <4 x float> %120, i32 0, i32 0, i32 0)
  %122 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z36, <8 x half> %z37, <4 x float> %121, i32 0, i32 0, i32 0)
  %123 = extractelement <4 x float> %122, i64 0
  %124 = extractelement <4 x float> %122, i64 1
  %125 = extractelement <4 x float> %122, i64 2
  %126 = extractelement <4 x float> %122, i64 3
  %127 = insertelement <4 x float> zeroinitializer, float %33, i64 0
  %128 = insertelement <4 x float> %127, float %34, i64 1
  %129 = insertelement <4 x float> %128, float %35, i64 2
  %130 = insertelement <4 x float> %129, float %36, i64 3
  %131 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z38, <8 x half> %z39, <4 x float> %130, i32 0, i32 0, i32 0)
  %132 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z40, <8 x half> %z41, <4 x float> %131, i32 0, i32 0, i32 0)
  %133 = extractelement <4 x float> %132, i64 0
  %134 = extractelement <4 x float> %132, i64 1
  %135 = extractelement <4 x float> %132, i64 2
  %136 = extractelement <4 x float> %132, i64 3
  %137 = insertelement <4 x float> zeroinitializer, float %37, i64 0
  %138 = insertelement <4 x float> %137, float %38, i64 1
  %139 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z42, <8 x half> %z43, <4 x float> %138, i32 0, i32 0, i32 0)
  %140 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z44, <8 x half> %z45, <4 x float> %139, i32 0, i32 0, i32 0)
  %141 = extractelement <4 x float> %140, i64 0
  %142 = extractelement <4 x float> %140, i64 1
  %143 = insertelement <4 x float> zeroinitializer, float %39, i64 0
  %144 = insertelement <4 x float> %143, float %40, i64 1
  %145 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z46, <8 x half> %z47, <4 x float> %144, i32 0, i32 0, i32 0)
  %146 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z48, <8 x half> %z49, <4 x float> %145, i32 0, i32 0, i32 0)
  %147 = extractelement <4 x float> %146, i64 0
  %148 = extractelement <4 x float> %146, i64 1
  %149 = insertelement <4 x float> <float 0.000000e+00, float 1.000000e+00, float 0.000000e+00, float 0.000000e+00>, float %41, i64 2
  %150 = insertelement <4 x float> %149, float %42, i64 3
  %151 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z50, <8 x half> %z51, <4 x float> %150, i32 0, i32 0, i32 0)
  %152 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z52, <8 x half> %z53, <4 x float> %151, i32 0, i32 0, i32 0)
  %153 = extractelement <4 x float> %152, i64 0
  %x0 = insertelement <4 x float> zeroinitializer, float %p0, i64 0
  %x1 = insertelement <4 x float> %x0, float %p1, i64 1
  %x2 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z54, <8 x half> %z55, <4 x float> %x1, i32 0, i32 0, i32 0)
  %x3 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half> %z56, <8 x half> %z57, <4 x float> %x2, i32 0, i32 0, i32 0)
  %e0 = extractelement <4 x float> %x3, i64 0
  %e1 = extractelement <4 x float> %x3, i64 1
  br label %3
}

declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half>, <8 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg)

attributes #0 = { "amdgpu-flat-work-group-size"="1,256" }
