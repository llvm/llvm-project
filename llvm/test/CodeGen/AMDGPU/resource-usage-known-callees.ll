; RUN: llc -mtriple=amdgpu9.00--amdpal -global-isel=0 < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.00--amdpal -global-isel=1 < %s | FileCheck %s

; An indirect call with !callees metadata can only call the listed functions.
; Its resource usage is the maximum over them, as for direct calls, instead of
; the module maximum, an assumed stack size, and a dynamic stack.

define void @callee_a() norecurse {
  call void asm sideeffect "", "~{v10}"()
  ret void
}

define void @callee_b() norecurse {
  call void asm sideeffect "", "~{v20}"()
  ret void
}

; Not a possible callee of @known_callees, but it raises the module maximum.
define void @not_a_callee() norecurse {
  call void asm sideeffect "", "~{v100}"()
  ret void
}

; CHECK-LABEL: {{^}}known_callees:
; CHECK: .set .Lknown_callees.num_vgpr, max(32, .Lcallee_a.num_vgpr, .Lcallee_b.num_vgpr){{$}}
; CHECK: .set .Lknown_callees.private_seg_size, 0+max(.Lcallee_a.private_seg_size, .Lcallee_b.private_seg_size){{$}}
; CHECK: .set .Lknown_callees.has_dyn_sized_stack, or(0, .Lcallee_a.has_dyn_sized_stack, .Lcallee_b.has_dyn_sized_stack){{$}}
; CHECK: .set .Lknown_callees.has_recursion, or(0, .Lcallee_a.has_recursion, .Lcallee_b.has_recursion){{$}}
; CHECK: .set .Lknown_callees.has_indirect_call, or(0, .Lcallee_a.has_indirect_call, .Lcallee_b.has_indirect_call){{$}}
define amdgpu_kernel void @known_callees(ptr %fptr) {
  call void %fptr(), !callees !0
  ret void
}

; Without !callees, the call can call any function.
; CHECK-LABEL: {{^}}unknown_callee:
; CHECK: .set .Lunknown_callee.num_vgpr, max(32, amdgpu.max_num_vgpr){{$}}
; CHECK: .set .Lunknown_callee.private_seg_size, 0{{$}}
; CHECK: .set .Lunknown_callee.has_dyn_sized_stack, 1{{$}}
; CHECK: .set .Lunknown_callee.has_recursion, 1{{$}}
; CHECK: .set .Lunknown_callee.has_indirect_call, 1{{$}}
define amdgpu_kernel void @unknown_callee(ptr %fptr) {
  call void %fptr()
  ret void
}

; One indirect call without !callees makes all of them unknown.
; CHECK-LABEL: {{^}}partly_known_callees:
; CHECK: .set .Lpartly_known_callees.num_vgpr, max(41, amdgpu.max_num_vgpr){{$}}
; CHECK: .set .Lpartly_known_callees.private_seg_size, 0+max(.Lcallee_a.private_seg_size, .Lcallee_b.private_seg_size){{$}}
; CHECK: .set .Lpartly_known_callees.has_dyn_sized_stack, 1{{$}}
; CHECK: .set .Lpartly_known_callees.has_recursion, 1{{$}}
; CHECK: .set .Lpartly_known_callees.has_indirect_call, 1{{$}}
define amdgpu_kernel void @partly_known_callees(ptr %fptr0, ptr %fptr1) {
  call void %fptr0(), !callees !0
  call void %fptr1()
  ret void
}

; A possible callee that is only declared is unknown.
declare void @declared()

; CHECK-LABEL: {{^}}declared_callee:
; CHECK: .set .Ldeclared_callee.num_vgpr, max(32, amdgpu.max_num_vgpr){{$}}
; CHECK: .set .Ldeclared_callee.private_seg_size, 0+max(.Lcallee_a.private_seg_size){{$}}
; CHECK: .set .Ldeclared_callee.has_dyn_sized_stack, 1{{$}}
; CHECK: .set .Ldeclared_callee.has_recursion, 1{{$}}
; CHECK: .set .Ldeclared_callee.has_indirect_call, 1{{$}}
define amdgpu_kernel void @declared_callee(ptr %fptr) {
  call void %fptr(), !callees !1
  ret void
}

; A possible callee without norecurse may recurse.
define void @may_recurse() {
  call void asm sideeffect "", "~{v30}"()
  ret void
}

; CHECK-LABEL: {{^}}recursive_callee:
; CHECK: .set .Lrecursive_callee.num_vgpr, max(32, .Lcallee_a.num_vgpr, .Lmay_recurse.num_vgpr){{$}}
; CHECK: .set .Lrecursive_callee.private_seg_size, 0+max(.Lcallee_a.private_seg_size, .Lmay_recurse.private_seg_size){{$}}
; CHECK: .set .Lrecursive_callee.has_dyn_sized_stack, or(0, .Lcallee_a.has_dyn_sized_stack, .Lmay_recurse.has_dyn_sized_stack){{$}}
; CHECK: .set .Lrecursive_callee.has_recursion, or(1, .Lcallee_a.has_recursion, .Lmay_recurse.has_recursion){{$}}
; CHECK: .set .Lrecursive_callee.has_indirect_call, or(0, .Lcallee_a.has_indirect_call, .Lmay_recurse.has_indirect_call){{$}}
define amdgpu_kernel void @recursive_callee(ptr %fptr) {
  call void %fptr(), !callees !2
  ret void
}

; A chain call to a function pointer without !callees is unknown.
define amdgpu_cs_chain void @chain_callee(<3 x i32> inreg %sgpr, { i32, ptr addrspace(5), i32, i32 } %vgpr) {
  ret void
}

; CHECK-LABEL: {{^}}indirect_chain_call:
; CHECK: .set .Lindirect_chain_call.num_vgpr, max(44, amdgpu.max_num_vgpr){{$}}
; CHECK: .set .Lindirect_chain_call.private_seg_size, 0+max(.Lgfx_callee.private_seg_size){{$}}
; CHECK: .set .Lindirect_chain_call.has_dyn_sized_stack, 1{{$}}
; CHECK: .set .Lindirect_chain_call.has_recursion, 1{{$}}
; CHECK: .set .Lindirect_chain_call.has_indirect_call, 1{{$}}
define amdgpu_cs void @indirect_chain_call(ptr inreg %fptr, ptr inreg %chain, <3 x i32> inreg %sgpr, { i32, ptr addrspace(5), i32, i32 } %vgpr) {
  call amdgpu_gfx void %fptr(), !callees !3
  call void (ptr, i64, <3 x i32>, { i32, ptr addrspace(5), i32, i32 }, i32, ...) @llvm.amdgcn.cs.chain(ptr %chain, i64 -1, <3 x i32> inreg %sgpr, { i32, ptr addrspace(5), i32, i32 } %vgpr, i32 0)
  unreachable
}

define amdgpu_gfx void @gfx_callee() norecurse {
  call void asm sideeffect "", "~{v12}"()
  ret void
}

!0 = !{ptr @callee_a, ptr @callee_b}
!1 = !{ptr @callee_a, ptr @declared}
!2 = !{ptr @callee_a, ptr @may_recurse}
!3 = !{ptr @gfx_callee}
