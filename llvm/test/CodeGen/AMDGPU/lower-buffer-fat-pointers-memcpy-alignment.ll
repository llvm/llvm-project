; RUN: opt -S -mattr=+unaligned-access-mode -passes=amdgpu-lower-buffer-fat-pointers < %s | FileCheck %s --check-prefix=UNALIGNED
; RUN: opt -S -mattr=-unaligned-access-mode -passes=amdgpu-lower-buffer-fat-pointers < %s | FileCheck %s --check-prefix=ALIGNED

target triple = "amdgpu9.00--"

define void @copy(ptr addrspace(7) %dst, ptr addrspace(7) %src) {
; UNALIGNED-LABEL: define void @copy(
; UNALIGNED-COUNT-2: call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32
; UNALIGNED: call i16 @llvm.amdgcn.raw.ptr.buffer.load.i16
; UNALIGNED: ret void
;
; ALIGNED-LABEL: define void @copy(
; ALIGNED: [[INDEX:%.*]] = phi i32
; ALIGNED-COUNT-16: call i8 @llvm.amdgcn.raw.ptr.buffer.load.i8
; ALIGNED: add i32 [[INDEX]], 16
; ALIGNED: br i1
; ALIGNED-COUNT-2: call i8 @llvm.amdgcn.raw.ptr.buffer.load.i8
; ALIGNED: ret void
  call void @llvm.memcpy.p7.p7.i32(ptr addrspace(7) align 1 %dst, ptr addrspace(7) align 1 %src, i32 34, i1 false)
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 7, !"amdgpu.buffer.oob.mode", i32 1}
