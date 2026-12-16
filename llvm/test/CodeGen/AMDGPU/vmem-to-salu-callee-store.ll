; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -mattr=+wavefrontsize64 -verify-machineinstrs %s -o - | FileCheck %s
;
; A VM/EXP/LGKM wait after the call cannot retire the callee's store.
; CHECK-LABEL: test:
; CHECK: s_swappc_b64
; CHECK-NEXT: s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK: s_waitcnt_depctr depctr_vm_vsrc(0)
; CHECK-NEXT: s_or_b

define amdgpu_kernel void @test(ptr addrspace(1) %q, ptr addrspace(1) %r) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %qq = getelementptr i32, ptr addrspace(1) %q, i32 %t
  %rr = getelementptr i32, ptr addrspace(1) %r, i32 %t
  %c = icmp ult i32 %t, 8
  %x = zext i1 %c to i32
  br i1 %c, label %yes, label %end
yes:
  call void @write_out(ptr addrspace(1) %qq, i32 %t)
  call void @llvm.amdgcn.s.waitcnt(i32 0)
  br label %end
end:
  store i32 %x, ptr addrspace(1) %rr
  ret void
}
define hidden void @write_out(ptr addrspace(1) %q, i32 %t) noinline {
  store i32 %t, ptr addrspace(1) %q
  ret void
}
declare i32 @llvm.amdgcn.workitem.id.x()
declare void @llvm.amdgcn.s.waitcnt(i32 immarg)
