; RUN: llc -mtriple=amdgpu9.00--amdpal -global-isel=0 -stop-after=finalize-isel < %s | FileCheck --check-prefixes=CHECK,SDAG %s
; RUN: llc -mtriple=amdgpu9.00--amdpal -global-isel=1 -stop-after=finalize-isel < %s | FileCheck --check-prefixes=CHECK,GISEL %s
; RUN: llc -mtriple=amdgpu9.00--amdpal -global-isel=0 -emit-call-site-info -stop-after=finalize-isel < %s | FileCheck --check-prefixes=EMIT %s
; RUN: llc -mtriple=amdgpu9.00--amdpal -global-isel=1 -emit-call-site-info -stop-after=finalize-isel < %s | FileCheck --check-prefixes=EMIT %s

; The call site info of an indirect call keeps the functions in its !callees
; metadata. GlobalISel does not tail call an indirect call, so @tail_call is a
; normal call there. With -emit-call-site-info, every call has call site info,
; including a tail call, and it survives the SI_CALL_ISEL custom inserter.

define void @callee_a() {
  ret void
}

define void @callee_b() {
  ret void
}

define amdgpu_gfx void @gfx_callee() {
  ret void
}

; CHECK-LABEL: name: call{{$}}
; CHECK: callSites:
; CHECK-NEXT: - { bb: '%bb.{{[0-9]+}}', offset: {{[0-9]+}}, fwdArgRegs: [], callees:
; CHECK-NEXT: [ '@callee_a', '@callee_b' ] }
; CHECK: SI_CALL
; EMIT-LABEL: name: call{{$}}
; EMIT: callSites:
; EMIT-NEXT: - { bb: '%bb.{{[0-9]+}}', offset: {{[0-9]+}}, fwdArgRegs: [], callees:
; EMIT-NEXT: [ '@callee_a', '@callee_b' ] }
define void @call(ptr %fp) {
  call void %fp(), !callees !0
  ret void
}

; CHECK-LABEL: name: tail_call
; CHECK: callSites:
; CHECK-NEXT: - { bb: '%bb.{{[0-9]+}}', offset: {{[0-9]+}}, fwdArgRegs: [], callees:
; CHECK-NEXT: [ '@gfx_callee' ] }
; SDAG: SI_TCRETURN_GFX
; GISEL: SI_CALL
define amdgpu_gfx void @tail_call(ptr inreg %fp) {
  tail call amdgpu_gfx void %fp(), !callees !1
  ret void
}

; CHECK-LABEL: name: direct_tail_call
; CHECK: callSites: []
; EMIT-LABEL: name: direct_tail_call
; EMIT: callSites:
; EMIT-NEXT: - { bb: '%bb.{{[0-9]+}}', offset: {{[0-9]+}}, fwdArgRegs: [] }
; EMIT: SI_TCRETURN_GFX
define amdgpu_gfx void @direct_tail_call() {
  tail call amdgpu_gfx void @gfx_callee()
  ret void
}

; CHECK-LABEL: name: unknown_callees
; CHECK: callSites: []
define void @unknown_callees(ptr %fp) {
  call void %fp()
  ret void
}

!0 = !{ptr @callee_a, ptr @callee_b}
!1 = !{ptr @gfx_callee}
