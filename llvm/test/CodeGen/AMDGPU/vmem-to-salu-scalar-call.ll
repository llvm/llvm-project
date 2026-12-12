; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -mattr=+wavefrontsize64 -verify-machineinstrs %s -o - | FileCheck %s
;
; Both calls use the same scalar pair for different addresses. The first
; store can still be reading that pair when the caller installs the second.
; CHECK-LABEL: write_out:
; CHECK: global_store_byte {{.*}}, s{{\[}}[[LO:[0-9]+]]:
; CHECK: s_setpc_b64
; CHECK-LABEL: test:
; CHECK: s_waitcnt_vscnt
; CHECK-NOT: s_waitcnt_depctr
; CHECK: s_and_saveexec_b
; CHECK: s_swappc_b64
; CHECK-NEXT: s_waitcnt_depctr depctr_vm_vsrc(0)
; CHECK-NEXT: s_mov_b32 s[[LO]],
; CHECK: s_swappc_b64

define amdgpu_kernel void @test(ptr addrspace(1) %q, ptr addrspace(1) %p) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %off = zext i32 %t to i64
  %pp = getelementptr i8, ptr addrspace(1) %q, i64 %off
  %c = icmp ult i32 %t, 8
  %xd = zext i1 %c to i8
  store volatile i8 %xd, ptr addrspace(1) %pp
  br i1 %c, label %yes, label %end
yes:
  call void @write_out(ptr addrspace(1) inreg %q, i32 %t)
  call void @write_out(ptr addrspace(1) inreg %p, i32 %t)
  br label %end
end:
  ret void
}

define hidden void @write_out(ptr addrspace(1) inreg %q, i32 %t) noinline "amdgpu-no-dispatch-id" "amdgpu-no-implicitarg-ptr" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" {
  %index = zext i32 %t to i64
  %ptr = getelementptr i8, ptr addrspace(1) %q, i64 %index
  %byte = trunc i32 %t to i8
  store i8 %byte, ptr addrspace(1) %ptr
  ret void
}
declare i32 @llvm.amdgcn.workitem.id.x()

; The scalar loads after an external call form a hard clause.
; CHECK-LABEL: clause:
; CHECK:      s_swappc_b64
; CHECK-NEXT: s_waitcnt_depctr depctr_vm_vsrc(0)
; CHECK-NEXT: s_clause 0x1
; CHECK-NEXT: s_load_dwordx2
; CHECK-NEXT: s_load_dword{{ }}
define amdgpu_kernel void @clause(ptr addrspace(1) %q, ptr addrspace(4) %loc) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  call void @external_store(ptr addrspace(1) inreg %q, i32 %t)
  %next = getelementptr i8, ptr addrspace(4) %loc, i64 64
  %p = load ptr addrspace(1), ptr addrspace(4) %loc
  %v = load i32, ptr addrspace(4) %next
  call void @consume(ptr addrspace(1) inreg %p, i32 inreg %v, i32 %t)
  ret void
}
declare hidden void @external_store(ptr addrspace(1) inreg, i32)
declare hidden void @consume(ptr addrspace(1) inreg, i32 inreg, i32)
