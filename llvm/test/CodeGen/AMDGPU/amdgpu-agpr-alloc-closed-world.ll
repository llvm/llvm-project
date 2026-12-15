; RUN: llc -mtriple=amdgpu9.0a-amd-amdhsa < %s 2>&1 | FileCheck --implicit-check-not=warning %s

; The IR below is the output of the AMDGPU attributor in a closed world
; (-passes='amdgpu-attributor<closed-world>') on a kernel that calls an unknown
; function pointer. Only the attributes relevant to AGPR allocation are kept.
;
; In a closed world, the attributor knows every function whose address is
; taken, so it can resolve the indirect call to @leaf_agpr16 and @leaf_hivgpr
; and turn it into direct calls. The kernel therefore takes the largest minimum
; of its callees, "16", and its AGPRs start at 128 - 16 = 112.
;
; The callees' addresses escape into @table, so the attributor cannot find all
; of their callers and gives them only a minimum. @leaf_hivgpr gets "0", which
; reserves no AGPRs, so it may use all 128 VGPRs, past the kernel's
; accum_offset. It should have been given "0,16".

@table = addrspace(1) global [2 x ptr] [ptr @leaf_agpr16, ptr @leaf_hivgpr]

define internal void @leaf_agpr16(ptr addrspace(1) %p) #0 {
  call void asm sideeffect "; use a15", "~{a15}"()
  ret void
}

attributes #0 = { "amdgpu-agpr-alloc"="16" }

define internal void @leaf_hivgpr(ptr addrspace(1) %p) #1 {
  %v = load volatile <128 x i32>, ptr addrspace(1) %p
  store volatile <128 x i32> %v, ptr addrspace(1) %p
  ret void
}

attributes #1 = { "amdgpu-agpr-alloc"="0" }

; CHECK-LABEL: k_indirect:
; CHECK: .amdhsa_accum_offset 112
; CHECK: ; NumVgprs: 112
; CHECK: ; NumAgprs: 16
; CHECK: ; TotalNumVgprs: 128
; CHECK: ; Occupancy: 4
define amdgpu_kernel void @k_indirect(ptr %fp, ptr addrspace(1) %p) #2 {
  %is.agpr16 = icmp eq ptr %fp, @leaf_agpr16
  br i1 %is.agpr16, label %call.agpr16, label %call.hivgpr

attributes #2 = { "amdgpu-agpr-alloc"="16" "amdgpu-waves-per-eu"="4,4" }

call.agpr16:
  call void @leaf_agpr16(ptr addrspace(1) %p)
  br label %exit

call.hivgpr:
  call void @leaf_hivgpr(ptr addrspace(1) %p)
  br label %exit

exit:
  ret void
}



