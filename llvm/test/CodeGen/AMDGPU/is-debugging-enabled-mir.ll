; RUN: llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs -stop-after=ir-translator %s -o - | FileCheck %s --check-prefix=EXPANDED --implicit-check-not=G_IS_DEBUGGING_ENABLED
; RUN: llc -mtriple=amdgpu9.00-amd-amdhsa -mcpu=gfx900 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs -stop-after=legalizer %s -o - | FileCheck %s --check-prefix=FALSE --implicit-check-not=G_IS_DEBUGGING_ENABLED --implicit-check-not=amdgcn.s.getreg --implicit-check-not=S_CBRANCH_CDBG
; RUN: llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs -stop-after=legalizer %s -o - | FileCheck %s --check-prefix=EXPANDED-LEGAL --implicit-check-not=G_IS_DEBUGGING_ENABLED --implicit-check-not=S_CBRANCH_CDBG
; RUN: llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -global-isel=0 -verify-machineinstrs -stop-after=finalize-isel %s -o - | FileCheck %s --check-prefix=SELECTED --implicit-check-not=S_GETREG_B32
; RUN: llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs -stop-after=finalize-isel %s -o - | FileCheck %s --check-prefix=SELECTED --implicit-check-not=S_GETREG_B32

declare i1 @llvm.is.debugging.enabled()
declare void @llvm.debugtrap()

define amdgpu_kernel void @two_queries(ptr addrspace(1) %out) {
; EXPANDED-LABEL: name: two_queries
; EXPANDED-COUNT-2: G_INTRINSIC_W_SIDE_EFFECTS intrinsic(@llvm.amdgcn.s.getreg)
; FALSE-LABEL: name: two_queries
; FALSE: {{%[0-9]+}}:_(i32) = G_CONSTANT i32 0
; EXPANDED-LEGAL-LABEL: name: two_queries
; EXPANDED-LEGAL-COUNT-2: G_INTRINSIC_W_SIDE_EFFECTS intrinsic(@llvm.amdgcn.s.getreg)
; SELECTED-LABEL: name: two_queries
; SELECTED-COUNT-2: S_GETREG_B32
  %first = call i1 @llvm.is.debugging.enabled()
  %a = zext i1 %first to i32
  store volatile i32 %a, ptr addrspace(1) %out
  %second = call i1 @llvm.is.debugging.enabled()
  %b = zext i1 %second to i32
  store volatile i32 %b, ptr addrspace(1) %out
  ret void
}

define amdgpu_kernel void @branch_query() {
; EXPANDED-LABEL: name: branch_query
; EXPANDED: [[ZERO:%[0-9]+]]:_(i32) = G_CONSTANT i32 0
; EXPANDED: [[BITS:%[0-9]+]]:_(i32) = G_INTRINSIC_W_SIDE_EFFECTS intrinsic(@llvm.amdgcn.s.getreg), 3330
; EXPANDED: [[COND:%[0-9]+]]:_(i1) = G_ICMP intpred(ne), [[BITS]](i32), [[ZERO]]
; EXPANDED: G_BRCOND [[COND]](i1), %bb.
; FALSE-LABEL: name: branch_query
; FALSE: G_BR %bb.
; EXPANDED-LEGAL-LABEL: name: branch_query
; EXPANDED-LEGAL: [[BITS:%[0-9]+]]:_(i32) = G_INTRINSIC_W_SIDE_EFFECTS intrinsic(@llvm.amdgcn.s.getreg), 3330
; EXPANDED-LEGAL: [[ZERO:%[0-9]+]]:_(i32) = G_CONSTANT i32 0
; EXPANDED-LEGAL: [[COND:%[0-9]+]]:_(i1) = G_ICMP intpred(eq), [[BITS]](i32), [[ZERO]]
; EXPANDED-LEGAL: G_BRCOND [[COND]](i1), %bb.
; SELECTED-LABEL: name: branch_query
; SELECTED: nomerge S_CBRANCH_CDBGSYS_OR_USER %bb.
entry:
  %enabled = call i1 @llvm.is.debugging.enabled()
  br i1 %enabled, label %debug, label %exit

debug:
  call void @llvm.debugtrap()
  br label %exit

exit:
  ret void
}
