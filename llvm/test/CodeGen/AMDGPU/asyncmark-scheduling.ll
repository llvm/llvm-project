; RUN: llc -mtriple=amdgpu9.42 -global-isel=0 -stop-after=finalize-isel < %s | FileCheck %s --check-prefix=MIR
; RUN: llc -mtriple=amdgpu9.42 -global-isel=1 -stop-after=finalize-isel < %s | FileCheck %s --check-prefix=MIR
; RUN: llc -mtriple=amdgpu9.42 -global-isel=0 -stop-after=finalize-isel < %s \
; RUN:   | llc -mtriple=amdgpu9.42 -x mir -run-pass=none -o - | FileCheck %s --check-prefix=MIR
; RUN: llc -mtriple=amdgpu9.42 -global-isel=0 < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=amdgpu9.42 -global-isel=1 < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=amdgpu9.42 -amdgpu-early-ifcvt=1 < %s | FileCheck %s --check-prefix=IFCVT
; RUN: opt -passes=dce -S < %s | FileCheck %s --check-prefix=IR

; IR: call void @llvm.amdgcn.asyncmark(i32 32)

declare void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1), ptr addrspace(3), i32, i32, i32)
declare void @llvm.amdgcn.asyncmark(i32)
declare void @llvm.amdgcn.wait.asyncmark(i16, i32)

define amdgpu_kernel void @staged_waits(ptr addrspace(1) %src0, ptr addrspace(1) %src1, ptr addrspace(3) %lds0, ptr addrspace(3) %lds1) {
; MIR-LABEL: name: staged_waits
; MIR: GLOBAL_LOAD_LDS_DWORD_ASYNC_SADDR{{.*}}implicit $asyncmarker
; MIR: ASYNCMARK .AllStages, implicit-def $asyncmarker, implicit $asyncmarker, implicit $asynccnt, implicit $tensorcnt
; MIR: GLOBAL_LOAD_LDS_DWORD_ASYNC_SADDR{{.*}}implicit $asyncmarker
; MIR: ASYNCMARK .BUFFER_GLOBAL_LOAD, implicit-def $asyncmarker, implicit $asyncmarker{{$}}
; MIR: WAIT_ASYNCMARK 1, .BUFFER_GLOBAL_LOAD, implicit $asyncmarker
; MIR: WAIT_ASYNCMARK 0, .BUFFER_GLOBAL_LOAD, implicit $asyncmarker
;
; ASM-LABEL: staged_waits:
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
  call void @llvm.amdgcn.asyncmark(i32 32)
  call void @llvm.amdgcn.wait.asyncmark(i16 1, i32 32)
  %first = load volatile i32, ptr addrspace(3) %lds0, align 4
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 32)
  %second = load volatile i32, ptr addrspace(3) %lds1, align 4
  ret void
}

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
  call void @llvm.amdgcn.asyncmark(i32 0)
  %xor = xor i32 %a, %b
  br label %merge
merge:
  %res = phi i32 [ %xor, %then ], [ %x, %entry ]
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 1, i32 0)
  ret i32 %res
}
