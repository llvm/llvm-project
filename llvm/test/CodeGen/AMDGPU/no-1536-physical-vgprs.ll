; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1201 < %s | FileCheck --check-prefixes=GCN,GFX12-W32-1536 %s
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=-1536-physical-vgprs < %s | FileCheck --check-prefixes=GCN,GFX12-W32-1024 %s
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize64 < %s | FileCheck --check-prefixes=GCN,GFX12-W64-768 %s
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize64,-1536-physical-vgprs < %s | FileCheck --check-prefixes=GCN,GFX12-W64-512 %s

declare void @ext_func()

; GCN-LABEL: {{^}}used_64_vgprs:
; GFX12-W32-1536: ; Occupancy: 16{{$}}
; GFX12-W32-1024: ; Occupancy: 16{{$}}
; GFX12-W64-768:  ; Occupancy: 10{{$}}
; GFX12-W64-512:  ; Occupancy: 8{{$}}
define amdgpu_kernel void @used_64_vgprs() #0 {
  call void asm sideeffect "", "~{v63}" ()
  ret void
}

; GCN-LABEL: {{^}}used_72_vgprs:
; GFX12-W32-1536: ; Occupancy: 16{{$}}
; GFX12-W32-1024: ; Occupancy: 12{{$}}
; GFX12-W64-768:  ; Occupancy: 10{{$}}
; GFX12-W64-512:  ; Occupancy: 7{{$}}
define amdgpu_kernel void @used_72_vgprs() #0 {
  call void asm sideeffect "", "~{v71}" ()
  ret void
}

; GCN-LABEL: {{^}}used_96_vgprs:
; GFX12-W32-1536: ; Occupancy: 16{{$}}
; GFX12-W32-1024: ; Occupancy: 10{{$}}
; GFX12-W64-768:  ; Occupancy: 8{{$}}
; GFX12-W64-512:  ; Occupancy: 5{{$}}
define amdgpu_kernel void @used_96_vgprs() #0 {
  call void asm sideeffect "", "~{v95}" ()
  ret void
}

; GCN-LABEL: {{^}}used_128_vgprs:
; GFX12-W32-1536: ; Occupancy: 10{{$}}
; GFX12-W32-1024: ; Occupancy: 8{{$}}
; GFX12-W64-768:  ; Occupancy: 5{{$}}
; GFX12-W64-512:  ; Occupancy: 4{{$}}
define amdgpu_kernel void @used_128_vgprs() #0 {
  call void asm sideeffect "", "~{v127}" ()
  ret void
}

; GCN-LABEL: {{^}}limited_occupancy_3:
; GFX12-W32-1536: ; Occupancy: 5{{$}}
; GFX12-W32-1024: ; Occupancy: 4{{$}}
; GFX12-W64-768:  ; Occupancy: 3{{$}}
; GFX12-W64-512:  ; Occupancy: 3{{$}}
define amdgpu_kernel void @limited_occupancy_3() #1 {
  ret void
}

; GCN-LABEL: {{^}}external_call:
; GFX12-W32-1536: ; Occupancy: occupancy(16, 24, 1536,
; GFX12-W32-1024: ; Occupancy: occupancy(16, 16, 1024,
; GFX12-W64-768:  ; Occupancy: occupancy(16, 12, 768,
; GFX12-W64-512:  ; Occupancy: occupancy(16, 8, 512,
define amdgpu_kernel void @external_call() #0 {
  call void @ext_func()
  ret void
}

attributes #0 = { "amdgpu-flat-work-group-size"="1,32" }
attributes #1 = { "amdgpu-waves-per-eu"="2,3" "amdgpu-flat-work-group-size"="1,64" }
