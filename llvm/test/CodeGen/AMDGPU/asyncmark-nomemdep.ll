; Check llvm.amdgcn.asyncmark.nomemdep on gfx942: selection with $pasyncmarker
; operands, MIR stage-mask mnemonic round-tripping, wait-count lowering shared
; with llvm.amdgcn.asyncmark, merging of unrelated LDS loads across the mark,
; no speculation by EarlyIfConversion, and no deletion by DCE.
; NOTE: Checks are hand-written because the RUN lines mix MIR, assembly and IR
; output.
; RUN: llc -mtriple=amdgpu9.42 -global-isel=0 -stop-after=finalize-isel < %s | FileCheck %s --check-prefix=MIR
; RUN: llc -mtriple=amdgpu9.42 -global-isel=1 -stop-after=finalize-isel < %s | FileCheck %s --check-prefix=MIR
; RUN: llc -mtriple=amdgpu9.42 -global-isel=0 -stop-after=finalize-isel < %s \
; RUN:   | llc -mtriple=amdgpu9.42 -x mir -run-pass=none -o - | FileCheck %s --check-prefix=MIR
; RUN: llc -mtriple=amdgpu9.42 -global-isel=0 < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=amdgpu9.42 -global-isel=1 < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=amdgpu9.42 -amdgpu-early-ifcvt=1 < %s | FileCheck %s --check-prefix=IFCVT
; RUN: opt -passes=dce -S < %s | FileCheck %s --check-prefix=IR

; IR: call void @llvm.amdgcn.asyncmark.nomemdep(i32 32)

declare void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1), ptr addrspace(3), i32, i32, i32)
declare void @llvm.amdgcn.asyncmark(i32)
declare void @llvm.amdgcn.asyncmark.nomemdep(i32)
declare void @llvm.amdgcn.wait.asyncmark(i16, i32)

; Plain asyncmark has no $pasyncmarker operands; wait_asyncmark has implicit use.
define amdgpu_kernel void @legacy(ptr addrspace(1) %src, ptr addrspace(3) %lds) {
; MIR-LABEL: name: legacy
; MIR: GLOBAL_LOAD_LDS_DWORD_PASYNC_SADDR{{.*}}implicit $pasyncmarker
; MIR: ASYNCMARK .AllStages{{$}}
; MIR: WAIT_ASYNCMARK 0, .AllStages, implicit $pasyncmarker
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 0)
  ret void
}

; Both mark forms append to one sequence per stage.
define amdgpu_kernel void @mixed(ptr addrspace(1) %src0, ptr addrspace(1) %src1, ptr addrspace(3) %lds0, ptr addrspace(3) %lds1) {
; MIR-LABEL: name: mixed
; MIR: GLOBAL_LOAD_LDS_DWORD_PASYNC_SADDR{{.*}}implicit $pasyncmarker
; MIR: ASYNCMARK .AllStages{{$}}
; MIR: GLOBAL_LOAD_LDS_DWORD_PASYNC_SADDR{{.*}}implicit $pasyncmarker
; MIR: ASYNCMARK_NOMEMDEP .BUFFER_GLOBAL_LOAD, implicit-def{{( dead)?}} $pasyncmarker, implicit $pasyncmarker, implicit $asynccnt, implicit $tensorcnt
; MIR: WAIT_ASYNCMARK 1, .BUFFER_GLOBAL_LOAD, implicit $pasyncmarker
; MIR: WAIT_ASYNCMARK 0, .BUFFER_GLOBAL_LOAD, implicit $pasyncmarker
;
; ASM-LABEL: mixed:
; ASM: global_load_lds_dword
; ASM: ; asyncmark(stages=all)
; ASM: global_load_lds_dword
; ASM: ; asyncmark(stages=BUFFER_GLOBAL_LOAD)
; ASM: ; wait_asyncmark(1, stages=BUFFER_GLOBAL_LOAD)
; ASM: s_waitcnt vmcnt(1)
; ASM: ds_read_b32
; ASM: ; wait_asyncmark(0, stages=BUFFER_GLOBAL_LOAD)
; ASM: s_waitcnt vmcnt(0)
; ASM: ds_read_b32
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src0, ptr addrspace(3) %lds0, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src1, ptr addrspace(3) %lds1, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 32)
  call void @llvm.amdgcn.wait.asyncmark(i16 1, i32 32)
  %first = load volatile i32, ptr addrspace(3) %lds0, align 4
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 32)
  %second = load volatile i32, ptr addrspace(3) %lds1, align 4
  ret void
}

; SILoadStoreOptimizer merges the two unrelated LDS loads across the mark.
define amdgpu_kernel void @merge_ds_read_across_mark(ptr addrspace(1) %src, ptr addrspace(3) noalias %lds_dma, ptr addrspace(3) noalias %lds_ro, ptr addrspace(1) %out) {
; ASM-LABEL: merge_ds_read_across_mark:
; ASM: global_load_lds_dword
; ASM: ds_read2_b32
; ASM: ; asyncmark(stages=BUFFER_GLOBAL_LOAD)
; ASM: ; wait_asyncmark(0, stages=BUFFER_GLOBAL_LOAD)
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds_dma, i32 4, i32 0, i32 0)
  %v0 = load i32, ptr addrspace(3) %lds_ro, align 4
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 32)
  %p1 = getelementptr i32, ptr addrspace(3) %lds_ro, i32 1
  %v1 = load i32, ptr addrspace(3) %p1, align 4
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 32)
  %sum = add i32 %v0, %v1
  store i32 %sum, ptr addrspace(1) %out, align 4
  ret void
}

; EarlyIfConversion does not speculate the conditional mark.
define amdgpu_ps i32 @no_speculate_early_ifcvt(ptr addrspace(1) inreg %src, ptr addrspace(3) inreg %lds, i32 inreg %c, i32 inreg %a, i32 inreg %b) {
; IFCVT-LABEL: no_speculate_early_ifcvt:
; IFCVT: global_load_lds_dword
; IFCVT-NOT: ; asyncmark
; IFCVT: s_cbranch_scc
; IFCVT: ; %then
; IFCVT: ; asyncmark(stages=all)
; IFCVT: ; %merge
; IFCVT: global_load_lds_dword
; IFCVT: ; asyncmark(stages=all)
entry:
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 4, i32 0, i32 0)
  %x = mul i32 %a, %b
  %cmp = icmp eq i32 %c, 0
  br i1 %cmp, label %then, label %merge
then:
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 0)
  %xor = xor i32 %a, %b
  br label %merge
merge:
  %res = phi i32 [ %xor, %then ], [ %x, %entry ]
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 1, i32 0)
  ret i32 %res
}
