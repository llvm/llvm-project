; RUN: split-file %s %t
; RUN: not --crash llc -O0 -mtriple=spirv64v1.3-unknown-unknown %t/read.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: not --crash llc -O0 -mtriple=spirv64v1.3-unknown-unknown %t/write.ll -o /dev/null 2>&1 | FileCheck %s

; SignExtend and ZeroExtend Image Operands require SPIR-V 1.4.

; CHECK: LLVM ERROR: Adding SPIR-V requirements this target can't satisfy.

;--- read.ll
define spir_kernel void @read() {
  %r = call spir_func <4 x i32> @_Z17__spirv_ImageReadIDv4_i14ocl_image2d_roDv2_iET_T0_T1_i(target("spirv.Image", void, 1, 0, 0, 0, 0, 0, 0) poison, <2 x i32> zeroinitializer, i32 4096)
  ret void
}

declare spir_func <4 x i32> @_Z17__spirv_ImageReadIDv4_i14ocl_image2d_roDv2_iET_T0_T1_i(target("spirv.Image", void, 1, 0, 0, 0, 0, 0, 0), <2 x i32>, i32)

;--- write.ll
define spir_kernel void @write() {
  call spir_func void @_Z18__spirv_ImageWriteI14ocl_image2d_woDv2_iDv4_jEvT_T0_T1_i(target("spirv.Image", void, 1, 0, 0, 0, 0, 0, 1) poison, <2 x i32> zeroinitializer, <4 x i32> zeroinitializer, i32 8192)
  ret void
}

declare spir_func void @_Z18__spirv_ImageWriteI14ocl_image2d_woDv2_iDv4_jEvT_T0_T1_i(target("spirv.Image", void, 1, 0, 0, 0, 0, 0, 1), <2 x i32>, <4 x i32>, i32)
