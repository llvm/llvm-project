; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1010 < %s | FileCheck %s --check-prefix=GFX1010
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx900 -mattr=-unaligned-access-mode < %s | FileCheck %s --check-prefix=GFX900

; Ensure TargetLowering::findOptimalMemOpLowering validates both DstAS and
; SrcAS at the actual overlapping offset alignment. On gfx1010 in default WGP
; mode (FeatureLDSMisalignedBug), global (AS 1) allows unaligned 128-bit
; accesses while LDS (AS 3) does not; on gfx900 without unaligned-access-mode,
; neither allows 1-byte aligned wide accesses at offset 15. Without checking
; SrcAS and the shifted offset alignment, findOptimalMemOpLowering chooses an
; overlapping tail op that getMemmoveLoadsAndStores rejects, falling back to
; a memmove libcall.

; GFX1010-LABEL: memmove_p1_p3_sz31_align_16_16:
; GFX1010-NOT: memmove
; GFX1010: ds_read
; GFX1010: global_store
; GFX1010: s_setpc_b64
;
; GFX900-LABEL: memmove_p1_p3_sz31_align_16_16:
; GFX900-NOT: memmove
; GFX900: ds_read
; GFX900: global_store
; GFX900: s_setpc_b64
define void @memmove_p1_p3_sz31_align_16_16(ptr addrspace(1) align 16 %dst, ptr addrspace(3) align 16 readonly %src) {
entry:
  tail call void @llvm.memmove.p1.p3.i64(ptr addrspace(1) noundef nonnull align 16 %dst, ptr addrspace(3) noundef nonnull align 16 %src, i64 31, i1 false)
  ret void
}

declare void @llvm.memmove.p1.p3.i64(ptr addrspace(1) nocapture writeonly, ptr addrspace(3) nocapture readonly, i64, i1 immarg)
