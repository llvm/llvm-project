; RUN: llc -mtriple=amdgpu9.42 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42 -global-isel -verify-machineinstrs %s -o - | FileCheck %s

; Only lane 63 writes the byte at offset 252. Its read must follow the copy.
; CHECK-LABEL: narrow:
; CHECK: global_load_lds_ubyte
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_u8
@A = internal addrspace(3) global [64 x i32] poison, align 16
@B = internal addrspace(3) global [64 x i32] poison, align 16
define amdgpu_kernel void @narrow(ptr addrspace(1) %src, ptr addrspace(1) %out) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %bp = getelementptr i32, ptr addrspace(3) @B, i32 %id
  store i32 %id, ptr addrspace(3) %bp
  %cond = icmp eq i32 %id, 63
  br i1 %cond, label %work, label %exit
work:
  %next = getelementptr i32, ptr addrspace(1) %src, i32 1
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %next, ptr addrspace(3) @A, i32 1, i32 0, i32 0)
  %p = getelementptr i32, ptr addrspace(3) @A, i32 63
  %v = load i8, ptr addrspace(3) %p
  %dest = getelementptr i8, ptr addrspace(1) %out, i32 %id
  store i8 %v, ptr addrspace(1) %dest
  br label %exit
exit:
  ret void
}

; The active lane fits in the allocation even when a whole wave does not.
; CHECK-LABEL: small:
; CHECK: global_load_lds_dword
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_u8
@small_a = internal addrspace(3) global [16 x i32] poison, align 16
@small_b = internal addrspace(3) global [16 x i32] poison, align 16
define amdgpu_kernel void @small(ptr addrspace(1) %src, ptr addrspace(1) %out) #1 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %bp = getelementptr i32, ptr addrspace(3) @small_b, i32 %id
  store i32 %id, ptr addrspace(3) %bp
  %cond = icmp eq i32 %id, 15
  br i1 %cond, label %work, label %exit
work:
  %next = getelementptr i32, ptr addrspace(1) %src, i32 1
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %next, ptr addrspace(3) @small_a, i32 4, i32 0, i32 0)
  %p = getelementptr i32, ptr addrspace(3) @small_a, i32 15
  %v = load i8, ptr addrspace(3) %p
  %dest = getelementptr i8, ptr addrspace(1) %out, i32 %id
  store i8 %v, ptr addrspace(1) %dest
  br label %exit
exit:
  ret void
}

; CHECK-LABEL: negative:
; CHECK: global_load_lds_ubyte {{.*}}offset:-4
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_u8
define amdgpu_kernel void @negative(ptr addrspace(1) %src, ptr addrspace(1) %out) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %bp = getelementptr i32, ptr addrspace(3) @B, i32 %id
  %cond = icmp eq i32 %id, 63
  br i1 %cond, label %work, label %exit
work:
  %next = getelementptr i32, ptr addrspace(1) %src, i32 1
  %plus = getelementptr i32, ptr addrspace(3) @A, i32 1
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %next, ptr addrspace(3) %plus, i32 1, i32 -4, i32 0)
  store i32 %id, ptr addrspace(3) %bp
  %p = getelementptr i32, ptr addrspace(3) @A, i32 63
  %v = load i8, ptr addrspace(3) %p
  %dest = getelementptr i8, ptr addrspace(1) %out, i32 %id
  store i8 %v, ptr addrspace(1) %dest
  br label %exit
exit:
  ret void
}
attributes #0 = { "amdgpu-flat-work-group-size"="64,64" }
attributes #1 = { "amdgpu-flat-work-group-size"="16,16" }
