; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -global-isel -verify-machineinstrs %s -o - | FileCheck %s --check-prefixes=CHECK,DOUBLE
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s --check-prefix=DOUBLE

; CDNA4 requires 19 states for a VALU overwrite of a wide DGEMM result.
; CHECK: v_mfma_f64_16x16x4_f64
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(DST)
; CHECK-NEXT: s_nop 7
; CHECK-NEXT: s_nop 7
; CHECK-NEXT: s_nop 0
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @mfma_write(ptr addrspace(1) %p, i32 %x) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x double>, ptr addrspace(1) %p, i32 %a
  %src = load <4 x double>, ptr addrspace(1) %ip, align 16
  %f = extractelement <4 x double> %src, i32 0
  %b = extractelement <4 x double> %src, i32 1
  %c = call <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64(double %f, double %b, <4 x double> zeroinitializer, i32 0, i32 0, i32 0)
  %v = shufflevector <4 x double> %src, <4 x double> %c, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %bits = bitcast <8 x double> %v to <16 x i32>
  %r = insertelement <16 x i32> %bits, i32 42, i32 %x
  store <16 x i32> %r, ptr addrspace(1) %ip
  ret void
}

; The index is limited to the part of the tuple before the MFMA result.
; CHECK-LABEL: bounded_mfma_write:
; CHECK: v_mfma
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(DST)
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @bounded_mfma_write(ptr addrspace(1) %p, i32 %x) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x double>, ptr addrspace(1) %p, i32 %a
  %src = load <4 x double>, ptr addrspace(1) %ip, align 16
  %f = extractelement <4 x double> %src, i32 0
  %b = extractelement <4 x double> %src, i32 1
  %c = call <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64(double %f, double %b, <4 x double> zeroinitializer, i32 0, i32 0, i32 0)
  %v = shufflevector <4 x double> %src, <4 x double> %c, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %bits = bitcast <8 x double> %v to <16 x i32>
  %index = and i32 %x, 7
  %r = insertelement <16 x i32> %bits, i32 42, i32 %index
  store <16 x i32> %r, ptr addrspace(1) %ip
  ret void
}

; Both halves of the double stay below the first DGEMM result.
; DOUBLE-LABEL: bounded_mfma_read:
; DOUBLE: v_mfma_f64_16x16x4_f64
; DOUBLE: s_set_gpr_idx_on {{.*}}, gpr_idx(SRC0)
; DOUBLE-NEXT: v_mov_b32
; DOUBLE-NEXT: v_mov_b32
; DOUBLE: v_mfma_f64_16x16x4_f64
define amdgpu_kernel void @bounded_mfma_read(ptr addrspace(1) %p, i32 %x) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x double>, ptr addrspace(1) %p, i32 %a
  %src = load <4 x double>, ptr addrspace(1) %ip, align 16
  %f = extractelement <4 x double> %src, i32 0
  %b = extractelement <4 x double> %src, i32 1
  %c = call <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64(double %f, double %b, <4 x double> zeroinitializer, i32 0, i32 0, i32 0)
  %v = shufflevector <4 x double> %src, <4 x double> %c, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %index = and i32 %x, 3
  %r = extractelement <8 x double> %v, i32 %index
  %d = call <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64(double %r, double %b, <4 x double> %c, i32 0, i32 0, i32 0)
  store <4 x double> %d, ptr addrspace(1) %ip
  ret void
}

; A larger mask reaches the result. Keep the full separation.
; DOUBLE-LABEL: overlapping_mfma_read:
; DOUBLE: v_mfma_f64_16x16x4_f64
; DOUBLE: s_set_gpr_idx_on {{.*}}, gpr_idx(SRC0)
; DOUBLE-NEXT: s_nop 7
; DOUBLE-NEXT: s_nop 7
; DOUBLE-NEXT: s_nop 0
; DOUBLE-NEXT: v_mov_b32
define amdgpu_kernel void @overlapping_mfma_read(ptr addrspace(1) %p, i32 %x) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x double>, ptr addrspace(1) %p, i32 %a
  %src = load <4 x double>, ptr addrspace(1) %ip, align 16
  %f = extractelement <4 x double> %src, i32 0
  %b = extractelement <4 x double> %src, i32 1
  %c = call <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64(double %f, double %b, <4 x double> zeroinitializer, i32 0, i32 0, i32 0)
  %v = shufflevector <4 x double> %src, <4 x double> %c, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %index = and i32 %x, 7
  %r = extractelement <8 x double> %v, i32 %index
  %d = call <4 x double> @llvm.amdgcn.mfma.f64.16x16x4f64(double %r, double %b, <4 x double> %c, i32 0, i32 0, i32 0)
  store <4 x double> %d, ptr addrspace(1) %ip
  ret void
}
