; RUN: llc -mtriple=amdgpu9.0a-amd-amdhsa < %s 2>&1 | FileCheck --implicit-check-not=warning %s
;; =================================================================================
;; Callgraph with unknown/indirect calls which agpr demand does not exceed 64
;; =================================================================================

; CHECK-LABEL: direct_leaf_hivgpr:
; CHECK: ; NumVgprs: 64
; CHECK: ; NumAgprs: 0
; CHECK: ; TotalNumVgprs: 64
define void @direct_leaf_hivgpr(ptr addrspace(1) %p) #0 {
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}
attributes #0 = { "amdgpu-agpr-alloc"="0,1032" }

; CHECK-LABEL: k_direct:
; CHECK: .amdhsa_accum_offset 96
; CHECK: ; NumVgprs: 94
; CHECK: ; NumAgprs: 32
; CHECK: ; TotalNumVgprs: 128
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @k_direct(ptr addrspace(1) %p) #1 {
  call void asm sideeffect "; use a31", "~{a31}"()
  call void @direct_leaf_hivgpr(ptr addrspace(1) %p)
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}
attributes #1 = { "amdgpu-agpr-alloc"="32" }

; CHECK-LABEL: k_direct_2:
; CHECK: .amdhsa_accum_offset 128
; CHECK: ; NumVgprs: 126
; CHECK: ; NumAgprs: 0
; CHECK: ; TotalNumVgprs: 126
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @k_direct_2(ptr addrspace(1) %p) #2 {
  call void @direct_leaf_hivgpr(ptr addrspace(1) %p)
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}
attributes #2 = { "amdgpu-agpr-alloc"="0"}

@fptr = addrspace(1) global ptr @direct_leaf_hivgpr

;
; CHECK-LABEL: k_indirect:
; CHECK: .name: k_indirect
; CHECK-NEXT: .private_segment_fixed_size:
; CHECK-NEXT: .sgpr_count:
; CHECK-NEXT: .sgpr_spill_count:
; CHECK-NEXT: .symbol: k_indirect.kd
; CHECK-NEXT: .uses_dynamic_stack:
; CHECK-NEXT: .vgpr_count: 128{{$}}
define amdgpu_kernel void @k_indirect(ptr addrspace(1) %p) {
  %fptr = load ptr, ptr addrspace(1) @fptr
  call void %fptr(ptr addrspace(1) %p)
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}