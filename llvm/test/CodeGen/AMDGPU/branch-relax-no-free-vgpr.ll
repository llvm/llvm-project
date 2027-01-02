; RUN: not llc -mtriple=amdgpu9.0a-amd-amdhsa -filetype=null %s 2>&1 | FileCheck %s

; The branch to %far is out of range and every SGPR pair and VGPR is live, so
; there is nothing to compute the target address in. .space makes the block
; really long. The attributes limit the registers to keep the test short.

; CHECK: error: {{.*}}in function long_branch_no_free_vgpr {{.*}}no free SGPR pair or VGPR for a long branch

define amdgpu_kernel void @long_branch_no_free_vgpr(i32 %c) "amdgpu-num-vgpr"="1" "amdgpu-num-sgpr"="14" {
  %v0 = call i32 asm sideeffect "", "={v0}"()
  %s0 = call i32 asm sideeffect "", "={s0}"()
  %s1 = call i32 asm sideeffect "", "={s1}"()
  %s2 = call i32 asm sideeffect "", "={s2}"()
  %s3 = call i32 asm sideeffect "", "={s3}"()
  %s4 = call i32 asm sideeffect "", "={s4}"()
  %s5 = call i32 asm sideeffect "", "={s5}"()
  %s6 = call i32 asm sideeffect "", "={s6}"()
  %vcc = call i64 asm sideeffect "", "={vcc}"()
  %b = icmp eq i32 %c, 0
  br i1 %b, label %far, label %near
near:
  call void asm sideeffect ".space 131072", ""()
  br label %far
far:
  call void asm sideeffect "", "{v0},{s0},{s1},{s2},{s3},{s4},{s5},{s6},{vcc}"(i32 %v0, i32 %s0, i32 %s1, i32 %s2, i32 %s3, i32 %s4, i32 %s5, i32 %s6, i64 %vcc)
  ret void
}
