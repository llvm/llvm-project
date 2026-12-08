; RUN: llc -mtriple=amdgpu9.00 -global-isel=0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.00 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu10.30 -global-isel=0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu10.30 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu11.00 -global-isel=0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu11.00 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.00 -global-isel=0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.00 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s

; SMEM loads drop the low bits of the SOFFSET register and of the immediate
; offset below the access granularity instead of adding the exact byte sum.
; A dword-aligned address must therefore not be split into SBASE + SOFFSET +
; imm where an offset part may be unaligned.

; Address base + zext(idx + 2) + 2 is dword-aligned for a dword-aligned base and idx, but
; neither the SGPR part (idx + 2) nor the immediate (2) is. Selecting
; "s_load_dword sX, s[base], s(idx+2) offset:0x2" loads the dword below the
; addressed one.
; CHECK-LABEL: unaligned_soffset_and_imm:
; CHECK: s_add{{.*}}
; CHECK: s_load_{{dword|b32}} s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], 0x0{{$}}
; CHECK: global_store_{{dword|b32}}
define amdgpu_kernel void @unaligned_soffset_and_imm(ptr addrspace(1) %data, i32 %idx, ptr addrspace(1) %out) {
  %off = add i32 %idx, 2
  %off.ext = zext i32 %off to i64
  %p0 = getelementptr inbounds i8, ptr addrspace(1) %data, i64 %off.ext
  %p = getelementptr inbounds i8, ptr addrspace(1) %p0, i64 2
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; SGPR offset of unknown alignment, no immediate.
; CHECK-LABEL: unknown_soffset:
; CHECK: s_add{{.*}}
; CHECK: s_load_{{dword|b32}} s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], 0x0{{$}}
; CHECK: global_store_{{dword|b32}}
define amdgpu_kernel void @unknown_soffset(ptr addrspace(1) %data, i32 %idx, ptr addrspace(1) %out) {
  %off.ext = zext i32 %idx to i64
  %p = getelementptr inbounds i8, ptr addrspace(1) %data, i64 %off.ext
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; Unaligned immediate offset only (the base must then be unaligned too).
; CHECK-LABEL: unaligned_imm:
; CHECK: s_add{{.*}}
; CHECK: s_load_{{dword|b32}} s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], 0x0{{$}}
; CHECK: global_store_{{dword|b32}}
define amdgpu_kernel void @unaligned_imm(ptr addrspace(1) %data, ptr addrspace(1) %out) {
  %p = getelementptr inbounds i8, ptr addrspace(1) %data, i64 2
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; Known-aligned SGPR offset and aligned immediate: still folded.
; CHECK-LABEL: aligned_soffset_and_imm:
; CHECK: s_load_{{dword|b32}} s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], s{{[0-9]+}} offset:0x8{{$}}
; CHECK: global_store_{{dword|b32}}
define amdgpu_kernel void @aligned_soffset_and_imm(ptr addrspace(1) %data, i32 %idx, ptr addrspace(1) %out) {
  %off = shl i32 %idx, 2
  %off.ext = zext i32 %off to i64
  %p0 = getelementptr inbounds i8, ptr addrspace(1) %data, i64 %off.ext
  %p = getelementptr inbounds i8, ptr addrspace(1) %p0, i64 8
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; Aligned immediate only: still folded.
; CHECK-LABEL: aligned_imm:
; CHECK: s_wait{{.*}}
; CHECK: s_load_{{dword|b32}} s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], 0x8{{$}}
; CHECK: global_store_{{dword|b32}}
define amdgpu_kernel void @aligned_imm(ptr addrspace(1) %data, ptr addrspace(1) %out) {
  %p = getelementptr inbounds i8, ptr addrspace(1) %data, i64 8
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; Buffer loads combine the offsets before truncation, so the non-buffer
; alignment restriction must not prevent folding this immediate.
; CHECK-LABEL: buffer_offset:
; CHECK: s_buffer_load_{{dword|b32}} s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], s{{[0-9]+}} offset:0x2
define amdgpu_ps i32 @buffer_offset(<4 x i32> inreg %desc, ptr addrspace(6) inreg %p) {
  %gep = getelementptr inbounds i8, ptr addrspace(6) %p, i32 2
  %offset = ptrtoint ptr addrspace(6) %gep to i32
  %value = call i32 @llvm.amdgcn.s.buffer.load.i32(<4 x i32> %desc, i32 %offset, i32 0)
  ret i32 %value
}

declare i32 @llvm.amdgcn.s.buffer.load.i32(<4 x i32>, i32, i32)
