; RUN: llc -mtriple=amdgpu12.01-unknown-amdpal < %s | FileCheck %s

; The spiller assigns a stack slot to an SGPR tuple before it knows whether
; spill code is needed. Here rematerialization leaves only dead bundled defs,
; so no spill is inserted, but the slot used to stay and give the shader a
; scratch frame it never accesses. Stack slot coloring now removes it.

; CHECK-LABEL: _amdgpu_ps_main:
; CHECK-NOT: scratch_
; CHECK: ; ScratchSize: 0
; CHECK: ; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0

; ModuleID = '<bc file>'
target triple = "amdgpu12.01-unknown-amdpal"

define amdgpu_ps float @_amdgpu_ps_main(i32 inreg %globalTable, float %FragCoordX, i32 %0, i1 %1, i1 %2) #0 {
  %4 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 752, i32 0)
  %5 = call i32 @llvm.amdgcn.s.buffer.load.i32(<4 x i32> zeroinitializer, i32 968, i32 0)
  %6 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 720, i32 0)
  %7 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 704, i32 0)
  %8 = bitcast <4 x i32> %7 to <4 x float>
  %9 = bitcast <4 x i32> %4 to <4 x float>
  %10 = bitcast <4 x i32> %6 to <4 x float>
  %.unpack60282 = extractelement <4 x float> %10, i64 0
  %11 = fmul float %FragCoordX, %.unpack60282
  %12 = fadd float 0.000000e+00, %11
  %13 = call i32 @llvm.amdgcn.s.buffer.load.i32(<4 x i32> zeroinitializer, i32 1160, i32 0)
  %14 = call i32 @llvm.amdgcn.s.buffer.load.i32(<4 x i32> zeroinitializer, i32 0, i32 0)
  %15 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 0, i32 0)
  %16 = bitcast <4 x i32> %15 to <4 x float>
  %17 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 16, i32 0)
  %bc417 = bitcast <4 x i32> %17 to <4 x float>
  %18 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 160, i32 0)
  %bc418 = bitcast <4 x i32> %18 to <4 x float>
  %19 = zext i32 %globalTable to i64
  %20 = inttoptr i64 %19 to ptr addrspace(4)
  %21 = call i32 @llvm.amdgcn.s.buffer.load.i32(<4 x i32> zeroinitializer, i32 2260, i32 0)
  %22 = uitofp i32 %21 to float
  %23 = fadd float %FragCoordX, %22
  %.i03 = fmul float %23, 0.000000e+00
  %24 = call float @llvm.amdgcn.fract.f32(float %.i03)
  %25 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 48, i32 0)
  %bc421 = bitcast <4 x i32> %25 to <4 x float>
  %26 = extractelement <4 x float> %bc421, i64 0
  %27 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 32, i32 0)
  %28 = mul i32 %0, %14
  %29 = call i32 @llvm.amdgcn.s.buffer.load.i32(<4 x i32> zeroinitializer, i32 3828, i32 0)
  %30 = add i32 %28, %29
  %.unpack146314 = extractelement <4 x i32> %17, i64 0
  %.unpack142312 = extractelement <4 x i32> %17, i64 1
  %31 = and i32 %.unpack142312, 1
  %32 = or i32 %.unpack146314, %31
  %33 = extractelement <4 x float> %bc417, i64 0
  %34 = call i32 @llvm.fptosi.sat.i32.f32(float %33)
  %35 = or i32 %32, %34
  %.unpack148155315 = extractelement <4 x float> %16, i64 0
  %36 = fmul float 0.000000e+00, %.unpack148155315
  %37 = call float @llvm.amdgcn.fract.f32(float %36)
  %38 = fmul float %37, 0.000000e+00
  %39 = call i32 @llvm.fptoui.sat.i32.f32(float %38)
  %40 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 176, i32 0)
  %.unpack51277 = extractelement <4 x float> %8, i64 0
  %41 = fadd float %.unpack51277, 0.000000e+00
  %42 = bitcast <4 x i32> %27 to <4 x float>
  %.unpack221227334 = extractelement <4 x float> %42, i64 0
  %43 = fmul float %41, %.unpack221227334
  %44 = fadd float %24, %26
  %45 = call float @llvm.floor.f32(float %44)
  %46 = call i32 @llvm.fptosi.sat.i32.f32(float %45)
  %.unpack215331 = extractelement <4 x i32> %25, i64 0
  %47 = and i32 %.unpack215331, 1
  %48 = load <16 x i32>, ptr addrspace(4) inttoptr (i64 224 to ptr addrspace(4)), align 4
  %49 = shufflevector <16 x i32> %48, <16 x i32> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %50 = call i32 @llvm.amdgcn.image.load.mip.2d.i32.i32.v8i32(i32 0, i32 0, i32 0, i32 0, <8 x i32> %49, i32 0, i32 0)
  %51 = icmp ugt i32 %50, 0
  %52 = select i1 %51, float 0.000000e+00, float 1.000000e+00
  %53 = fsub float %52, 0.000000e+00
  %54 = load <16 x i32>, ptr addrspace(4) inttoptr (i64 160 to ptr addrspace(4)), align 4
  %55 = shufflevector <16 x i32> %54, <16 x i32> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %56 = call <3 x i32> @llvm.amdgcn.image.load.mip.2d.v3i32.i32.v8i32(i32 1, i32 0, i32 0, i32 0, <8 x i32> %55, i32 0, i32 0)
  %.i05 = extractelement <3 x i32> %56, i64 0
  %57 = icmp ugt i32 %.i05, 0
  %58 = extractelement <4 x float> %bc418, i64 0
  %59 = fadd float %58, 0.000000e+00
  %60 = fadd float %59, 0.000000e+00
  %61 = load <16 x i32>, ptr addrspace(4) inttoptr (i64 352 to ptr addrspace(4)), align 4
  %62 = shufflevector <16 x i32> %61, <16 x i32> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %63 = load <16 x i32>, ptr addrspace(4) %20, align 4
  %64 = shufflevector <16 x i32> %63, <16 x i32> zeroinitializer, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %65 = call <2 x float> @llvm.amdgcn.image.sample.lz.2d.v2f32.f32.v8i32.v4i32(i32 1, float 0.000000e+00, float %60, <8 x i32> %62, <4 x i32> %64, i1 false, i32 0, i32 0)
  %.i07 = extractelement <2 x float> %65, i64 0
  %66 = call i32 @llvm.fptoui.sat.i32.f32(float %43)
  %67 = call i32 @llvm.umin.i32(i32 %46, i32 %47)
  %68 = lshr i32 %66, %67
  %69 = shufflevector <16 x i32> %48, <16 x i32> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %70 = call i32 @llvm.amdgcn.image.load.mip.2d.i32.i32.v8i32(i32 1, i32 0, i32 %68, i32 0, <8 x i32> %69, i32 0, i32 0)
  %71 = icmp ugt i32 %70, 0
  %72 = shufflevector <16 x i32> %61, <16 x i32> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %73 = load <4 x i32>, ptr addrspace(4) %20, align 4
  %74 = call float @llvm.amdgcn.image.sample.lz.2d.f32.f32.v8i32.v4i32(i32 1, float 0.000000e+00, float 0.000000e+00, <8 x i32> %72, <4 x i32> %73, i1 false, i32 0, i32 0)
  %.unpack244337 = extractelement <4 x i32> %40, i64 0
  %75 = uitofp i32 %.unpack244337 to float
  %76 = select i1 %71, float %74, float %75
  %77 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 192, i32 0)
  %.unpack339358 = extractelement <4 x i32> %77, i64 0
  %78 = load <16 x i32>, ptr addrspace(4) inttoptr (i64 416 to ptr addrspace(4)), align 4
  %79 = shufflevector <16 x i32> %78, <16 x i32> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %80 = shufflevector <16 x i32> %63, <16 x i32> zeroinitializer, <4 x i32> <i32 8, i32 9, i32 10, i32 11>
  %81 = call <3 x float> @llvm.amdgcn.image.sample.lz.2d.v3f32.f32.v8i32.v4i32(i32 1, float 0.000000e+00, float 0.000000e+00, <8 x i32> %79, <4 x i32> %80, i1 false, i32 0, i32 0)
  %.unpack55279 = extractelement <4 x float> %8, i64 0
  %.unpack76291 = extractelement <4 x float> %9, i64 0
  %82 = fadd float %.unpack55279, %.unpack76291
  %83 = fdiv afn float 0.000000e+00, %82
  %84 = call <2 x i32> @llvm.amdgcn.s.buffer.load.v2i32(<4 x i32> zeroinitializer, i32 1152, i32 0)
  %bc412 = bitcast <2 x i32> %84 to <2 x float>
  %.unpack84295 = extractelement <2 x float> %bc412, i64 0
  %85 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 496, i32 0)
  %86 = bitcast <4 x i32> %85 to <4 x float>
  %87 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 96, i32 0)
  %88 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 208, i32 0)
  %bc434 = bitcast <4 x i32> %88 to <4 x float>
  %89 = extractelement <4 x float> %bc434, i64 0
  %90 = call float @llvm.fabs.f32(float %89)
  %91 = fsub float %83, %.unpack84295
  %.unpack395375 = extractelement <4 x float> %86, i64 0
  %92 = fmul float %91, %.unpack395375
  %93 = bitcast <4 x i32> %87 to <4 x float>
  %.unpack415421382 = extractelement <4 x float> %93, i64 0
  %94 = load <16 x i32>, ptr addrspace(4) null, align 4
  %95 = fcmp ogt float %89, 0.000000e+00
  %96 = select i1 %95, i32 1, i32 0
  %97 = call i32 @llvm.fptoui.sat.i32.f32(float %92)
  %98 = call i32 @llvm.fptoui.sat.i32.f32(float %.unpack415421382)
  %99 = shufflevector <16 x i32> %94, <16 x i32> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %100 = call i32 @llvm.amdgcn.image.load.mip.2d.i32.i32.v8i32(i32 1, i32 %97, i32 %98, i32 0, <8 x i32> %99, i32 0, i32 0)
  %101 = and i32 %96, %100
  %102 = uitofp i32 %101 to float
  %103 = fmul float %89, %102
  %104 = call <2 x i32> @llvm.amdgcn.s.buffer.load.v2i32(<4 x i32> zeroinitializer, i32 960, i32 0)
  %bc = bitcast <2 x i32> %104 to <2 x float>
  %.unpack79293 = extractelement <2 x float> %bc, i64 0
  %105 = fmul float %.unpack79293, %.unpack395375
  %106 = fmul float %105, 0.000000e+00
  %107 = fadd float 0.000000e+00, %106
  %108 = shufflevector <16 x i32> %54, <16 x i32> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %109 = shufflevector <16 x i32> %63, <16 x i32> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %110 = call <4 x float> @llvm.amdgcn.image.sample.b.2d.v4f32.f32.f32.v8i32.v4i32(i32 1, float 0.000000e+00, float 0.000000e+00, float %107, <8 x i32> %108, <4 x i32> %109, i1 false, i32 0, i32 0)
  %111 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 512, i32 0)
  %112 = bitcast <4 x i32> %111 to <4 x float>
  %113 = shufflevector <16 x i32> %78, <16 x i32> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %114 = fmul float 0.000000e+00, %FragCoordX
  %115 = call float @llvm.amdgcn.image.sample.lz.2d.f32.f32.v8i32.v4i32(i32 1, float %103, float %90, <8 x i32> %113, <4 x i32> %73, i1 false, i32 0, i32 0)
  %.i341 = extractelement <4 x float> %110, i64 0
  %116 = fadd float %115, %.i341
  %117 = fmul float %114, %116
  %.unpack503398 = extractelement <4 x float> %112, i64 0
  %118 = fmul float %.unpack503398, %117
  %119 = icmp eq i32 %30, 0
  %120 = or i32 %35, %39
  %121 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 112, i32 0)
  %.unpack411380 = extractelement <4 x i32> %121, i64 0
  %122 = select i1 %119, i32 0, i32 %120
  %123 = select i1 %1, i32 %.unpack411380, i32 %122
  %124 = load <4 x i32>, ptr addrspace(4) null, align 4
  call void @llvm.amdgcn.struct.buffer.store.i32(i32 %123, <4 x i32> %124, i32 0, i32 0, i32 0, i32 0)
  %.unpack81294 = bitcast i32 %5 to float
  %125 = fadd float %12, 0.000000e+00
  %.unpack74290 = extractelement <4 x float> %9, i64 0
  %126 = fadd float %125, %.unpack74290
  %.unpack88297 = bitcast i32 %13 to float
  %127 = fsub float %126, %.unpack88297
  %128 = fadd float %.unpack81294, %127
  %.i031 = extractelement <3 x float> %81, i64 0
  %129 = uitofp i32 %.unpack339358 to float
  %130 = call float @llvm.exp2.f32(float %118)
  %131 = select i1 %2, float %.i031, float %129
  %132 = fsub float %130, %131
  %133 = fadd float %128, %132
  call void @llvm.amdgcn.exp.f32(i32 0, i32 0, float %133, float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, i1 false, i1 false)
  %134 = call <4 x i32> @llvm.amdgcn.s.buffer.load.v4i32(<4 x i32> zeroinitializer, i32 2160, i32 0)
  %135 = bitcast <4 x i32> %134 to <4 x float>
  %136 = select i1 %57, float %.i07, float 0.000000e+00
  %137 = fadd float 0.000000e+00, %76
  %.unpack91298 = extractelement <4 x float> %135, i64 0
  %138 = fmul float %136, %137
  %139 = fadd float %.unpack91298, %138
  ret float %139

}

attributes #0 = { denormal_fpenv(float: preservesign) }
attributes #1 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nofree nosync nounwind willreturn memory(read) }
attributes #3 = { nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
attributes #4 = { nocallback nofree nosync nounwind willreturn memory(read) }
attributes #5 = { nocallback nofree nosync nounwind willreturn memory(none) }
attributes #6 = { nocallback nofree nosync nounwind willreturn memory(write) }
