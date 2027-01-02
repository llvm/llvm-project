; AMDGPU atomic metadata is preserved as AuxData InstructionMetadata records.
; AMD triples enable all extensions by default; only disabling them is tested.

; AMD triples preserve it without -spirv-preserve-auxdata. The old UserSemantic
; decoration encoding is no longer emitted.
; RUN: llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   | FileCheck %s --implicit-check-not=UserSemantic
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - \
; RUN:   -filetype=obj | spirv-val %}

; Records forward-reference their target, which requires
; SPV_KHR_relaxed_extended_instruction; without it they are dropped.
; RUN: llc -O0 -mtriple=spirv64-amd-amdhsa \
; RUN:   --spirv-ext=-SPV_KHR_relaxed_extended_instruction %s -o - \
; RUN:   | FileCheck %s --check-prefix=NORELAXED
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa \
; RUN:   --spirv-ext=-SPV_KHR_relaxed_extended_instruction %s -o - \
; RUN:   -filetype=obj | spirv-val %}

; NORELAXED-NOT: SPV_KHR_relaxed_extended_instruction
; NORELAXED-NOT: amdgpu.no.fine.grained.memory
; NORELAXED-NOT: amdgpu.no.remote.memory
; NORELAXED-NOT: atomic.ignore.denormal.mode
; NORELAXED-NOT: noalias.addrspace
; NORELAXED-NOT: OpExtInstWithForwardRefsKHR

; CHECK-DAG: OpExtension "SPV_KHR_relaxed_extended_instruction"
; CHECK-DAG: %[[#auxset:]] = OpExtInstImport "NonSemantic.AuxData"
; CHECK-DAG: %[[#md_nfg:]] = OpString "amdgpu.no.fine.grained.memory"
; CHECK-DAG: %[[#md_nrm:]] = OpString "amdgpu.no.remote.memory"
; CHECK-DAG: %[[#md_idn:]] = OpString "atomic.ignore.denormal.mode"
; CHECK-DAG: %[[#md_nas:]] = OpString "noalias.addrspace"
; CHECK-DAG: %[[#void:]] = OpTypeVoid
; CHECK-DAG: %[[#i32:]] = OpTypeInt 32 0

; CHECK-DAG: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#add_res:]] %[[#md_nfg]]
; CHECK-DAG: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#add_res]] %[[#md_nrm]]

; CHECK-DAG: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#fadd_res:]] %[[#md_nfg]]
; CHECK-DAG: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#fadd_res]] %[[#md_nrm]]
; CHECK-DAG: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#fadd_res]] %[[#md_idn]]

; CHECK-DAG: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#xchg_res:]] %[[#md_nfg]]

; CHECK: %[[#as0:]] = OpConstant %[[#i32]] 0
; CHECK-NEXT: %[[#as1:]] = OpConstant %[[#i32]] 1
; CHECK-NEXT: %[[#as5:]] = OpConstant %[[#i32]] 5
; CHECK-NEXT: %[[#as7:]] = OpConstant %[[#i32]] 7
; CHECK-NEXT: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#flat_add_res:]] %[[#md_nas]] %[[#as0]] %[[#as1]] %[[#as5]] %[[#as7]]{{$}}
; CHECK-NEXT: %[[#]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#auxset]] {{.+}} %[[#flat_cas_res:]] %[[#md_nas]] %[[#as0]] %[[#as1]]{{$}}

; CHECK-DAG: %[[#add_res]] = OpAtomicIAdd
; CHECK-DAG: %[[#fadd_res]] = OpAtomicFAddEXT
; CHECK-DAG: %[[#xchg_res]] = OpAtomicExchange
; CHECK-DAG: %[[#flat_add_res]] = OpAtomicIAdd
; CHECK-DAG: %[[#flat_cas_res]] = OpAtomicCompareExchange

define amdgpu_kernel void @test_iadd(ptr addrspace(1) %ptr) {
  %val = atomicrmw add ptr addrspace(1) %ptr, i32 1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !0, !amdgpu.no.remote.memory !0
  ret void
}

define amdgpu_kernel void @test_fadd(ptr addrspace(1) %ptr) {
  %val = atomicrmw fadd ptr addrspace(1) %ptr, float 1.0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !0, !amdgpu.no.remote.memory !0, !atomic.ignore.denormal.mode !0
  ret void
}

define amdgpu_kernel void @test_xchg(ptr addrspace(1) %ptr) {
  %val = atomicrmw xchg ptr addrspace(1) %ptr, i32 1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !0
  ret void
}

define spir_func i64 @test_flat_iadd(ptr addrspace(4) %ptr) {
  %val = atomicrmw add ptr addrspace(4) %ptr, i64 3 syncscope("device") monotonic, !noalias.addrspace !2
  ret i64 %val
}

define spir_func i1 @test_flat_cmpxchg(ptr addrspace(4) %ptr, i64 %cmp, i64 %new) {
  %pair = cmpxchg ptr addrspace(4) %ptr, i64 %cmp, i64 %new syncscope("device") monotonic monotonic, !noalias.addrspace !1
  %val = extractvalue { i64, i1 } %pair, 1
  ret i1 %val
}

!0 = !{}
!1 = !{i32 0, i32 1}
!2 = !{i32 0, i32 1, i32 5, i32 7}
