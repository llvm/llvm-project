; RUN: split-file %s %t
; RUN: llc -mtriple=amdgpu10.30 -verify-machineinstrs %t/tiles.ll -o - | FileCheck %s -check-prefix=TILES
; RUN: llc -mtriple=amdgpu10.30 -global-isel -verify-machineinstrs %t/tiles.ll -o - | FileCheck %s -check-prefix=TILES
; RUN: llc -mtriple=amdgpu9.50 -verify-machineinstrs %t/dx3.ll -o - | FileCheck %s -check-prefix=DX3
; RUN: llc -mtriple=amdgpu9.50 -global-isel -verify-machineinstrs %t/dx3.ll -o - | FileCheck %s -check-prefix=DX3

; TILES-LABEL: two_tiles:
; TILES: buffer_load_ubyte
; TILES: buffer_load_ubyte
; TILES: s_waitcnt vmcnt(1)
; TILES: ds_read_u8
; TILES: s_waitcnt vmcnt(0)
; TILES: ds_read_u8

; A 12-byte source has a 16-byte LDS stride. The last active lane
; fits in 1024 bytes even with an instruction offset of 4.
; DX3-LABEL: dx3:
; DX3: buffer_load_dwordx3
; DX3: s_waitcnt vmcnt(0)
; DX3: ds_read_b32

;--- tiles.ll
@A = internal addrspace(3) global [36 x i32] poison, align 16
@B = internal addrspace(3) global [36 x i32] poison, align 16
define amdgpu_kernel void @two_tiles(<4 x i32> %src, ptr addrspace(1) %out) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %cond = icmp eq i32 %id, 31
  br i1 %cond, label %work, label %exit
work:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %src, ptr addrspace(3) @A, i32 1, i32 0, i32 0, i32 16, i32 0)
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %src, ptr addrspace(3) @B, i32 1, i32 4, i32 0, i32 16, i32 0)
  %p = getelementptr i32, ptr addrspace(3) @A, i32 35
  %a = load i8, ptr addrspace(3) %p
  call void @llvm.amdgcn.wave.barrier()
  %q = getelementptr i32, ptr addrspace(3) @B, i32 35
  %b = load i8, ptr addrspace(3) %q
  %res = add i8 %a, %b
  store i8 %res, ptr addrspace(1) %out
  br label %exit
exit:
  ret void
}
attributes #0 = { "amdgpu-flat-work-group-size"="32,32" }

;--- dx3.ll
@A = internal addrspace(3) global [256 x i32] poison, align 16
define amdgpu_kernel void @dx3(<4 x i32> %src, ptr addrspace(1) %out) #0 {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %base = shl i32 %id, 2
  %i = add i32 %base, 1
  %ap = getelementptr i32, ptr addrspace(3) @A, i32 %i
  %dp = getelementptr i32, ptr addrspace(1) %out, i32 %id
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %src, ptr addrspace(3) @A, i32 12, i32 0, i32 0, i32 4, i32 0), !alias.scope !0
  %va = load i32, ptr addrspace(3) %ap, !alias.scope !0
  store i32 %va, ptr addrspace(1) %dp
  ret void
}
attributes #0 = { "amdgpu-flat-work-group-size"="64,64" }
!0 = !{!1}
!1 = distinct !{!1, !2}
!2 = distinct !{!2}
