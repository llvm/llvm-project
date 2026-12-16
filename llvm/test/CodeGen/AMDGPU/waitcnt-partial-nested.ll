; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s

; The second visit to the outer loop still needs the generated wait.
; Reconsider it when the inner backedge introduces an earlier drain.
; CHECK-LABEL: loops:
; CHECK: ds_bpermute_b32
; CHECK: s_waitcnt lgkmcnt(1)
; CHECK-NEXT: ds_bpermute_b32
; CHECK-NOT: s_waitcnt
; CHECK: v_add_u32
; CHECK-NOT: v_xad_u32
; CHECK: s_waitcnt lgkmcnt(0)
; CHECK: v_xad_u32

declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)

define amdgpu_kernel void @loops(ptr addrspace(1) %out, i32 %n, i32 %m) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  %x = xor i32 %tid, %n
  %y = shl i32 %x, 2
  %a0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %y, i32 %tid)
  br label %outer
outer:
  %a = phi i32 [%a0, %entry], [%a1, %inner]
  %b = phi i32 [%tid, %entry], [%bn, %inner]
  %c = phi i32 [%x, %entry], [%ci, %inner]
  %i = phi i32 [%n, %entry], [%ni, %inner]
  %bn = call i32 @llvm.amdgcn.ds.bpermute(i32 %y, i32 %b)
  %cn = call i32 @llvm.amdgcn.ds.bpermute(i32 %y, i32 %c)
  %a1 = add i32 %a, %i
  %d = xor i32 %bn, %cn
  %res = add i32 %d, %a1
  %blk = mul i32 %i, 1024
  %p1 = getelementptr i32, ptr addrspace(1) %p, i32 %blk
  store i32 %res, ptr addrspace(1) %p1
  %ni = sub i32 %i, 1
  %done = icmp eq i32 %ni, 0
  br i1 %done, label %end, label %inner
inner:
  %j = phi i32 [%m, %outer], [%j1, %latch]
  %ci = phi i32 [%cn, %outer], [%c1, %latch]
  %donej = icmp eq i32 %j, 0
  br i1 %donej, label %outer, label %latch
latch:
  %c1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %y, i32 %ci)
  %j1 = sub i32 %j, 1
  br label %inner
end:
  ret void
}
