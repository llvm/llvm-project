; RUN: llc -mtriple=amdgpu9.0a-amd-amdhsa < %s 2>&1 | FileCheck --implicit-check-not=warning %s

; Check that the VGPR + AGPR usage of a kernel's whole call graph fits in the
; kernel's vector register budget. A kernel's resource usage is the maximum over
; every function it can reach, and on gfx90a the AGPRs are allocated after the
; VGPRs:
;
;   TotalNumVgprs = alignTo(max VGPRs in call graph, 4) + max AGPRs in call graph
;
; so every callee must keep its VGPRs below the kernel's accum_offset. The
; callees below have more VGPR pressure than any budget, so they use every VGPR
; they are allowed. Each function carries the "amdgpu-agpr-alloc" that the
; attributor infers for it (see amdgpu-attributor-max-agpr-alloc.ll). A callee
; that only reserved its minimum (0 AGPRs) would take the whole budget for VGPRs
; and push its kernel over budget, which the occupancy target turns into a
; warning.

;; ===========================================================================
;; Scenario 1 (direct): the kernel needs 50 AGPRs, rounded up to 52, so its
;; VGPRs end at 128 - 52 = 76. The VGPR-only leaf must stop there too.
;;   TotalNumVgprs = 76 + 50 = 126 <= 128
;; ===========================================================================

define internal void @direct_leaf_agpr() #0 {
  call void asm sideeffect "; use a49", "~{a49}"()
  ret void
}

define internal void @direct_leaf_hivgpr(ptr addrspace(1) %p) #1 {
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}

; CHECK-LABEL: k_direct:
; CHECK: .amdhsa_accum_offset 76
; CHECK: ; NumVgprs: 76
; CHECK: ; NumAgprs: 50
; CHECK: ; TotalNumVgprs: 126
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @k_direct(ptr addrspace(1) %p) #2 {
  call void @direct_leaf_agpr()
  call void @direct_leaf_hivgpr(ptr addrspace(1) %p)
  ret void
}

;; Scenario 2 (no maximum / sentinel) is not tested here because it requires
;; the sentinel codegen (AGPRAllocAttr) to interpret "0,1024" as half split.

;; ===========================================================================
;; Scenario 3 (no room): the shared callee is reached from a kernel with 16
;; AGPRs and a kernel with none, so it must stay below the lower boundary.
;;   noroom_kernel_agpr16 : TotalNumVgprs = 112 + 16 = 128 <= 128
;;   noroom_kernel_noagpr : TotalNumVgprs = 112           <= 128
;; ===========================================================================

define internal void @noroom_shared(ptr addrspace(1) %p) #5 {
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}

; CHECK-LABEL: noroom_kernel_agpr16:
; CHECK: .amdhsa_accum_offset 112
; CHECK: ; NumVgprs: 112
; CHECK: ; NumAgprs: 16
; CHECK: ; TotalNumVgprs: 128
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @noroom_kernel_agpr16(ptr addrspace(1) %p) #6 {
  call void asm sideeffect "; use a15", "~{a15}"()
  call void @noroom_shared(ptr addrspace(1) %p)
  ret void
}

; CHECK-LABEL: noroom_kernel_noagpr:
; CHECK: ; NumVgprs: 112
; CHECK: ; NumAgprs: 0
; CHECK: ; TotalNumVgprs: 112
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @noroom_kernel_noagpr(ptr addrspace(1) %p) #7 {
  call void @noroom_shared(ptr addrspace(1) %p)
  ret void
}

;; ===========================================================================
;; Scenario 4 (room): both kernels reserve AGPRs; the shared callee takes the
;; larger reservation.
;;   room_kernel_agpr16 : TotalNumVgprs = 112 + 16 = 128 <= 128
;;   room_kernel_agpr12 : TotalNumVgprs = 112 + 12 = 124 <= 128
;; ===========================================================================

define internal void @room_shared(ptr addrspace(1) %p) #5 {
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}

; CHECK-LABEL: room_kernel_agpr16:
; CHECK: .amdhsa_accum_offset 112
; CHECK: ; NumVgprs: 112
; CHECK: ; NumAgprs: 16
; CHECK: ; TotalNumVgprs: 128
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @room_kernel_agpr16(ptr addrspace(1) %p) #6 {
  call void asm sideeffect "; use a15", "~{a15}"()
  call void @room_shared(ptr addrspace(1) %p)
  ret void
}

; CHECK-LABEL: room_kernel_agpr12:
; CHECK: .amdhsa_accum_offset 112
; CHECK: ; NumVgprs: 112
; CHECK: ; NumAgprs: 12
; CHECK: ; TotalNumVgprs: 124
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @room_kernel_agpr12(ptr addrspace(1) %p) #8 {
  call void asm sideeffect "; use a11", "~{a11}"()
  call void @room_shared(ptr addrspace(1) %p)
  ret void
}


attributes #0 = { "amdgpu-agpr-alloc"="50" }
attributes #1 = { "amdgpu-agpr-alloc"="0,50" }
attributes #2 = { "amdgpu-agpr-alloc"="50" "amdgpu-waves-per-eu"="4,4" }
attributes #5 = { "amdgpu-agpr-alloc"="0,16" }
attributes #6 = { "amdgpu-agpr-alloc"="16" "amdgpu-waves-per-eu"="4,4" }
attributes #7 = { "amdgpu-agpr-alloc"="0" "amdgpu-waves-per-eu"="4,4" }
attributes #8 = { "amdgpu-agpr-alloc"="12" "amdgpu-waves-per-eu"="4,4" }
