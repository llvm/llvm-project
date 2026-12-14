; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -O3 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -O3 -verify-machineinstrs %s -o - | FileCheck --check-prefix=GFX942 %s

; The loop exits with EXEC zero. A reload inserted in the fence block
; needs the participating lanes enabled, even though the fence itself
; does not use EXEC.
; CHECK-LABEL: restore_before_reload:
; CHECK: scratch_store_b32
; CHECK: s_and_not1_b32 exec_lo, exec_lo, [[EXITED:s[0-9]+]]
; CHECK: s_cbranch_execnz
; CHECK-NOT: scratch_load
; CHECK: s_or_b32 exec_lo, exec_lo, [[EXITED]]
; CHECK: scratch_load_b32
; CHECK: s_or_b32 exec_lo, exec_lo,
; CHECK: v_cmp_eq_u32
;
; GFX942-LABEL: restore_before_reload:
; GFX942: v_accvgpr_write_b32
; GFX942: s_andn2_b64 exec, exec, [[EXITED:s\[[0-9]+:[0-9]+\]]]
; GFX942: s_cbranch_execnz
; GFX942-NOT: v_accvgpr_read_b32
; GFX942: s_or_b64 exec, exec, [[EXITED]]
; GFX942: v_accvgpr_read_b32
; GFX942: s_or_b64 exec, exec,

declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)

define amdgpu_kernel void @restore_before_reload(ptr addrspace(1) %data, i32 %limit) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %cell = getelementptr i32, ptr addrspace(1) %data, i32 %tid
  %original = load i32, ptr addrspace(1) %cell
  %participating = icmp ult i32 %tid, %limit
  br i1 %participating, label %loop, label %end

loop:
  %i = phi i32 [%tid, %entry], [%j, %loop]
  %j = add i32 %i, 1
  store volatile i32 %j, ptr addrspace(1) %cell
  %more = icmp ult i32 %j, %limit
  br i1 %more, label %loop, label %fence

fence:
  fence seq_cst
  br label %end

end:
  %ok = icmp eq i32 %original, -1
  %result = zext i1 %ok to i32
  %lane = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %dst = getelementptr i32, ptr addrspace(1) %data, i32 %lane
  store i32 %result, ptr addrspace(1) %dst
  ret void
}

attributes #0 = { "amdgpu-flat-work-group-size"="1,32" "amdgpu-num-vgpr"="3" }
