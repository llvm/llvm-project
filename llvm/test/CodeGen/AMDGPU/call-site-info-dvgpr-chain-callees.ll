; RUN: llc -mtriple=amdgpu12.00-amd-amdpal -global-isel=0 -stop-after=finalize-isel < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.00-amd-amdpal -global-isel=1 -stop-after=finalize-isel < %s | FileCheck %s

; A chain call in dynamic VGPR mode jumps to its callee, or to its fallback
; callee if the VGPRs cannot be allocated. Its call site info has both callees
; if both are known.

define amdgpu_cs_chain void @callee(<3 x i32> inreg %sgprs, <3 x i32> %vgprs) #0 {
  ret void
}

define amdgpu_cs_chain void @fallback(<3 x i32> inreg %sgprs, <3 x i32> %vgprs) #0 {
  ret void
}

; CHECK-LABEL: name: known_callees
; CHECK: callSites:
; CHECK-NEXT: - { bb: '%bb.{{[0-9]+}}', offset: {{[0-9]+}}, fwdArgRegs: [], callees:
; CHECK-NEXT: [ '@callee', '@fallback' ] }
define amdgpu_cs_chain void @known_callees(<3 x i32> inreg %sgprs) #0 {
  call void(ptr, i32, <3 x i32>, <3 x i32>, i32, ...) @llvm.amdgcn.cs.chain.v3i32(ptr inreg @callee, i32 inreg 0, <3 x i32> inreg %sgprs, <3 x i32> zeroinitializer, i32 1, i32 0, i32 -1, ptr @fallback)
  unreachable
}

; CHECK-LABEL: name: same_callee
; CHECK: callSites:
; CHECK-NEXT: - { bb: '%bb.{{[0-9]+}}', offset: {{[0-9]+}}, fwdArgRegs: [], callees:
; CHECK-NEXT: [ '@callee' ] }
define amdgpu_cs_chain void @same_callee(<3 x i32> inreg %sgprs) #0 {
  call void(ptr, i32, <3 x i32>, <3 x i32>, i32, ...) @llvm.amdgcn.cs.chain.v3i32(ptr inreg @callee, i32 inreg 0, <3 x i32> inreg %sgprs, <3 x i32> zeroinitializer, i32 1, i32 0, i32 -1, ptr @callee)
  unreachable
}

; CHECK-LABEL: name: unknown_callee
; CHECK: callSites: []
define amdgpu_cs_chain void @unknown_callee(ptr inreg %fptr, <3 x i32> inreg %sgprs) #0 {
  call void(ptr, i32, <3 x i32>, <3 x i32>, i32, ...) @llvm.amdgcn.cs.chain.v3i32(ptr inreg %fptr, i32 inreg 0, <3 x i32> inreg %sgprs, <3 x i32> zeroinitializer, i32 1, i32 0, i32 -1, ptr @fallback)
  unreachable
}

; CHECK-LABEL: name: unknown_fallback
; CHECK: callSites: []
define amdgpu_cs_chain void @unknown_fallback(ptr inreg %fptr, <3 x i32> inreg %sgprs) #0 {
  call void(ptr, i32, <3 x i32>, <3 x i32>, i32, ...) @llvm.amdgcn.cs.chain.v3i32(ptr inreg @callee, i32 inreg 0, <3 x i32> inreg %sgprs, <3 x i32> zeroinitializer, i32 1, i32 0, i32 -1, ptr inreg %fptr)
  unreachable
}

attributes #0 = { "amdgpu-dynamic-vgpr-block-size"="16" }
