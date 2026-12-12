; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -mattr=+wavefrontsize64 -verify-machineinstrs %s -o - | FileCheck %s

; The caller's store and a possible store in the external callee each
; need a source wait before changing EXEC.
; CHECK-LABEL: test:
; CHECK: global_store_dword
; CHECK: s_waitcnt_depctr depctr_vm_vsrc(0)
; CHECK-NEXT: s_and_saveexec_b
; CHECK: s_swappc_b64
; CHECK: s_waitcnt_depctr depctr_vm_vsrc(0)
; CHECK-NEXT: s_or_b{{32|64}} exec
; CHECK: global_store_dword

define amdgpu_kernel void @test(ptr addrspace(1) %q, ptr addrspace(1) %r, ptr addrspace(1) %p) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %pp = getelementptr i32, ptr addrspace(1) %p, i32 %t
  %qq = getelementptr i32, ptr addrspace(1) %q, i32 %t
  %rr = getelementptr i32, ptr addrspace(1) %r, i32 %t
  %c = icmp ult i32 %t, 8
  %x = zext i1 %c to i32
  store i32 %x, ptr addrspace(1) %pp
  br i1 %c, label %yes, label %end
yes:
  call void @write_out(ptr addrspace(1) %qq, i32 %t)
  br label %end
end:
  store i32 %x, ptr addrspace(1) %rr
  ret void
}
declare hidden void @write_out(ptr addrspace(1), i32)
declare i32 @llvm.amdgcn.workitem.id.x()
