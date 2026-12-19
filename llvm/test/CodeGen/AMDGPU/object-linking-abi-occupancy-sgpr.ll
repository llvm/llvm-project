; RUN: split-file %s %t
; RUN: llc -mtriple=amdgpu9.00-amd-amdhsa -amdgpu-enable-object-linking < %t/within.ll | FileCheck %s --check-prefix=WITHIN
; RUN: not llc -mtriple=amdgpu9.00-amd-amdhsa -amdgpu-enable-object-linking -filetype=null < %t/over.ll 2>&1 | FileCheck %s --check-prefix=OVER
; RUN: not llc -mtriple=amdgpu9.00-amd-amdhsa -amdgpu-enable-object-linking -filetype=null < %t/explicit.ll 2>&1 | FileCheck %s --check-prefix=EXPLICIT

; Check the resource counts and diagnostics. Instruction checks do not
; include the object-linking records.
;
; Ten waves leave 64 SGPRs per wave after the trap reservation. Without
; flat scratch initialization, VCC and XNACK reserve four SGPRs. The last
; numbered register available to this kernel is s59.
; WITHIN: NumSGPRsForWavesPerEU: 64
; WITHIN: Occupancy: 10
; WITHIN: .amdgpu_info within
; WITHIN: .amdgpu_num_sgpr 60
; WITHIN: .amdgpu_occupancy 10
; OVER: error: {{.*}}SGPRs under object-linking ABI (61) exceeds limit (60) in function 'over'

; An estimate of the maximum preloaded SGPR count would incorrectly
; increase the requested limit of 16. The allocator leaves 12 available.
; EXPLICIT: error: {{.*}}SGPRs under object-linking ABI (13) exceeds limit (12) in function 'explicit'

;--- within.ll
define amdgpu_kernel void @within() "amdgpu-no-flat-scratch-init" {
  call void asm sideeffect "; use $0", "{s59}"(i32 0)
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", i32 10}

;--- over.ll
define amdgpu_kernel void @over() "amdgpu-no-flat-scratch-init" {
  call void asm sideeffect "; use $0", "{s60}"(i32 0)
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdgpu_abi_waves_per_eu", i32 10}

;--- explicit.ll
define amdgpu_kernel void @explicit() "amdgpu-no-flat-scratch-init" "amdgpu-num-sgpr"="16" {
  call void asm sideeffect "; use $0", "{s12}"(i32 0)
  ret void
}
