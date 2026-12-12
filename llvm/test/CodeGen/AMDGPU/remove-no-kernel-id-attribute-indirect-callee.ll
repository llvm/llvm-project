; RUN: opt -S -mtriple=amdgpu-- -passes=amdgpu-attributor,amdgpu-lower-module-lds < %s --amdgpu-lower-module-lds-strategy=table | FileCheck %s

; A kernel with an indirect call forces "amdgpu-no-lds-kernel-id" off every
; potential indirect call target. The functions those targets call in turn are
; equally reachable from the kernel, so they must lose the attribute too.

@function.lds = addrspace(3) global i16 poison

; CHECK: define internal void @lds_use() #[[ATTR0:[0-9]+]]
define internal void @lds_use() {
  %ld = load i16, ptr addrspace(3) @function.lds
  store i16 %ld, ptr addrspace(3) @function.lds
  ret void
}

; Only reachable through @indirect_target, so it is only visited if the
; worklist walk continues past the indirect call targets.
; CHECK: define internal void @callee_of_indirect_target() #[[ATTR1:[0-9]+]]
define internal void @callee_of_indirect_target() {
  ret void
}

; CHECK: define internal void @transitive_callee_of_indirect_target() #[[ATTR1]]
define internal void @transitive_callee_of_indirect_target() {
  call void @callee_of_indirect_target()
  ret void
}

; CHECK: define internal void @indirect_target() #[[ATTR1]]
define internal void @indirect_target() {
  store volatile ptr @indirect_target, ptr addrspace(1) null
  call void @transitive_callee_of_indirect_target()
  ret void
}

; %fptr unknown callee iterates all address-taken function
define amdgpu_kernel void @k() {
  call void @lds_use()
  %fptr = load volatile ptr, ptr addrspace(1) null
  call void %fptr()
  ret void
}

; No function above may keep the attribute. This covers the attribute groups
; at the end of the module, which is where the attribute would reappear.
; CHECK-NOT: amdgpu-no-lds-kernel-id

!llvm.module.flags = !{!1}
!1 = !{i32 1, !"amdhsa_code_object_version", i32 400}
