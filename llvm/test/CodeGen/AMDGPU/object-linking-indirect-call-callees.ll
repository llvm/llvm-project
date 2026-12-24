; RUN: llc -mtriple=amdgpu9.00-amd-amdhsa -amdgpu-enable-object-linking -filetype=asm < %s | FileCheck %s

; An indirect call with !callees can only call the listed functions, so the
; caller gets a call edge to each of them instead of the type-ID of the call.
; Kernels cannot be called and get no edge. Without valid !callees, the call
; still gets its type-ID.

@fptrs = addrspace(1) global [2 x ptr] [ptr @callee_a, ptr @callee_b]

define void @callee_a() {
  ret void
}

define void @callee_b() {
  ret void
}

define amdgpu_kernel void @kernel() {
  ret void
}

define void @known_callees(ptr %fp) {
  call void %fp(), !callees !0
  ret void
}

define void @unknown_callees(ptr %fp) {
  call void %fp()
  ret void
}

; A non-function operand makes the whole !callees attachment unusable.
define void @invalid_callees(ptr %fp) {
  call void %fp(), !callees !1
  ret void
}

!0 = !{ptr @callee_a, ptr @callee_b, ptr @kernel}
!1 = !{ptr @callee_a, ptr null}

; The address-taken callees keep their type-IDs for other indirect calls.
; CHECK-LABEL: .amdgpu_info callee_a
; CHECK:         .amdgpu_typeid "v"
; CHECK-LABEL: .amdgpu_info callee_b
; CHECK:         .amdgpu_typeid "v"

; CHECK-LABEL: .amdgpu_info known_callees
; CHECK-NOT:     .amdgpu_indirect_call
; CHECK:         .amdgpu_call callee_a
; CHECK-NEXT:    .amdgpu_call callee_b
; CHECK-NEXT:  .end_amdgpu_info

; CHECK-LABEL: .amdgpu_info unknown_callees
; CHECK-NOT:     .amdgpu_call
; CHECK:         .amdgpu_indirect_call "v"
; CHECK-NEXT:  .end_amdgpu_info

; CHECK-LABEL: .amdgpu_info invalid_callees
; CHECK-NOT:     .amdgpu_call
; CHECK:         .amdgpu_indirect_call "v"
; CHECK-NEXT:  .end_amdgpu_info
