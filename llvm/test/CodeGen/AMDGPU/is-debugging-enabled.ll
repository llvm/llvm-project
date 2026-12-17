; RUN: llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; RUN: llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -global-isel < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -mcpu=gfx1200 < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_WAVE_STATE_PRIV, 16, 2)'
; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -mcpu=gfx1200 -global-isel < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_WAVE_STATE_PRIV, 16, 2)'
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -mcpu=gfx1310 < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -mcpu=gfx1310 -global-isel < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -mcpu=gfx1310 -O1 < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -mcpu=gfx1310 -O1 -global-isel < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; At -O0 the DAG combiner never rewrites the inverted condition into a setcc, so
; these runs cover the bare-xor form of the query reaching branch lowering.
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -mcpu=gfx1310 -O0 < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -mcpu=gfx1310 -O0 -global-isel < %s | FileCheck %s --check-prefix=GCN --implicit-check-not=s_cbranch_cdbgsys_or_user --implicit-check-not='hwreg(HW_REG_{{(WAVE_)?}}STATUS, 20, 2)'
; RUN: opt -passes=lower-expect -S %s | llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 | FileCheck %s --check-prefix=EXPECT
; RUN: opt -passes=lower-expect -S %s | llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -global-isel | FileCheck %s --check-prefix=EXPECT
; RUN: opt -passes=lower-expect -S %s | llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -stop-after=finalize-isel | FileCheck %s --check-prefix=MIR
; RUN: opt -passes=lower-expect -S %s | llc -mtriple=amdgpu11.50-amd-amdhsa -mcpu=gfx1150 -global-isel -stop-after=finalize-isel | FileCheck %s --check-prefix=MIR

declare noundef i1 @llvm.is.debugging.enabled()
declare i1 @llvm.expect.i1(i1, i1 immarg)
declare void @llvm.debugtrap()
declare void @llvm.trap()
declare i32 @llvm.amdgcn.ballot.i32(i1)
declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @llvm.amdgcn.workitem.id.x()

define amdgpu_kernel void @direct_true_first(ptr addrspace(1) %out) !dbg !4 {
entry:
  %enabled = call i1 @llvm.is.debugging.enabled(), !dbg !7
  br i1 %enabled, label %debug, label %normal, !dbg !8

debug:
  store volatile i32 1, ptr addrspace(1) %out, !dbg !9
  br label %normal, !dbg !10

normal:
  ret void, !dbg !11
}

; GCN-LABEL: direct_true_first:
; GCN: .loc {{[0-9]+}} 3 3
; GCN-NOT: .loc
; GCN: s_cbranch_cdbgsys_or_user [[TRUE_FIRST_DEBUG:.LBB[0-9_]+]]
; GCN-NOT: s_cbranch_scc
; GCN-NOT: s_cbranch_vcc
; GCN-NOT: s_cmp
; GCN: [[TRUE_FIRST_DEBUG]]:
; GCN: global_store_b32

define amdgpu_kernel void @direct_false_first(ptr addrspace(1) %out) {
entry:
  %enabled = call i1 @llvm.is.debugging.enabled()
  br i1 %enabled, label %debug, label %normal

normal:
  ret void

debug:
  store volatile i32 1, ptr addrspace(1) %out
  br label %normal
}

; GCN-LABEL: direct_false_first:
; GCN: s_cbranch_cdbgsys_or_user [[FALSE_FIRST_DEBUG:.LBB[0-9_]+]]
; GCN-NOT: s_cbranch_scc
; GCN-NOT: s_cbranch_vcc
; GCN-NOT: s_cmp
; GCN: [[FALSE_FIRST_DEBUG]]:
; GCN: global_store_b32

define amdgpu_kernel void @negated_branch() {
entry:
  %enabled = call i1 @llvm.is.debugging.enabled()
  %disabled = xor i1 %enabled, true
  br i1 %disabled, label %normal, label %debug

debug:
  call void @llvm.debugtrap()
  br label %normal

normal:
  ret void
}

; GCN-LABEL: negated_branch:
; GCN: s_cbranch_cdbgsys_or_user [[NEG_DEBUG:.LBB[0-9_]+]]
; GCN-NEXT: s_branch [[NEG_NORMAL:.LBB[0-9_]+]]
; GCN: [[NEG_DEBUG]]:
; GCN-NEXT: s_trap 3
; GCN: [[NEG_NORMAL]]:{{.*}}%normal

define amdgpu_kernel void @chain_ordering(ptr addrspace(1) %out) {
entry:
  store volatile i32 0, ptr addrspace(1) %out
  %enabled = call i1 @llvm.is.debugging.enabled()
  br i1 %enabled, label %debug, label %normal

debug:
  store volatile i32 1, ptr addrspace(1) %out
  br label %normal

normal:
  ret void
}

; GCN-LABEL: chain_ordering:
; GCN: global_store_b32
; GCN: s_cbranch_cdbgsys_or_user [[CHAIN_DEBUG:.LBB[0-9_]+]]
; GCN-NOT: s_cbranch_scc
; GCN-NOT: s_cbranch_vcc
; GCN: [[CHAIN_DEBUG]]:
; GCN: global_store_b32

define amdgpu_kernel void @expected_debug_break() {
entry:
  %raw = call i1 @llvm.is.debugging.enabled()
  %enabled = call i1 @llvm.expect.i1(i1 %raw, i1 false)
  br i1 %enabled, label %debug, label %normal

debug:
  call void @llvm.debugtrap()
  br label %normal

normal:
  ret void
}

; GCN-LABEL: expected_debug_break:
; GCN-NOT: s_cbranch_execz
; GCN: s_cbranch_cdbgsys_or_user [[EXPECTED_DEBUG:.LBB[0-9_]+]]
; GCN-NOT: s_cbranch_scc
; GCN-NOT: s_cbranch_vcc
; GCN-NOT: s_cmp
; GCN: [[EXPECTED_DEBUG]]:
; GCN-NEXT: s_trap 3

; EXPECT-LABEL: expected_debug_break:
; EXPECT-NOT: s_getreg_b32
; EXPECT: s_cbranch_cdbgsys_or_user [[COLD_DEBUG:.LBB[0-9_]+]]
; EXPECT-NOT: s_cbranch
; EXPECT: {{; %bb.1:|\.LBB[0-9_]+:}}{{.*}}%normal
; EXPECT: s_endpgm
; EXPECT: [[COLD_DEBUG]]:
; EXPECT-COUNT-1: s_trap 3

; MIR-LABEL: name: expected_debug_break
; MIR: bb.{{[0-9]+}}.entry:
; MIR: successors: %bb.[[MIR_DEBUG:[0-9]+]](0x00106035), %bb.[[MIR_NORMAL:[0-9]+]](0x7fef9fcb)
; MIR: nomerge S_CBRANCH_CDBGSYS_OR_USER %bb.[[MIR_DEBUG]]
; MIR-NEXT: S_BRANCH %bb.[[MIR_NORMAL]]

define amdgpu_kernel void @arithmetic_between(i32 %x,
                                               ptr addrspace(1) %out) {
entry:
  %enabled = call i1 @llvm.is.debugging.enabled()
  %value = add i32 %x, 1
  br i1 %enabled, label %debug, label %exit

debug:
  store volatile i32 1, ptr addrspace(1) %out
  br label %exit

exit:
  store volatile i32 %value, ptr addrspace(1) %out
  ret void
}

; GCN-LABEL: arithmetic_between:
; GCN: s_cbranch_cdbgsys_or_user

; Divergent values and a convergent ballot do not block fusion.
define amdgpu_kernel void @ballot_between(ptr addrspace(1) %out) {
entry:
  %enabled = call i1 @llvm.is.debugging.enabled()
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %predicate = icmp eq i32 %id, 0
  %value = call i32 @llvm.amdgcn.ballot.i32(i1 %predicate)
  br i1 %enabled, label %debug, label %exit

debug:
  store volatile i32 1, ptr addrspace(1) %out
  br label %exit

exit:
  store volatile i32 %value, ptr addrspace(1) %out
  ret void
}

; GCN-LABEL: ballot_between:
; GCN: s_cbranch_cdbgsys_or_user

define amdgpu_kernel void @uniform_guard_debugtrap(ptr addrspace(1) %out) {
entry:
  %wg = call i32 @llvm.amdgcn.workgroup.id.x()
  %is3 = icmp eq i32 %wg, 3
  br i1 %is3, label %region, label %exit

region:
  %e = call i1 @llvm.is.debugging.enabled()
  br i1 %e, label %dbg, label %after

dbg:
  call void @llvm.debugtrap()
  br label %after

after:
  store volatile i32 7, ptr addrspace(1) %out
  br label %exit

exit:
  ret void
}

; GCN-LABEL: uniform_guard_debugtrap:
; GCN-NOT: execz
; GCN-NOT: v_cmpx
; GCN: s_cbranch_{{scc1|vccnz}} [[UNIFORM_SKIP:.LBB[0-9_]+]]
; GCN: s_cbranch_cdbgsys_or_user [[UNIFORM_DEBUG:.LBB[0-9_]+]]
; GCN: [[UNIFORM_DEBUG]]:
; GCN-NEXT: s_trap 3
; GCN: [[UNIFORM_SKIP]]:

define amdgpu_kernel void @divergent_debug_break() {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %divergent = icmp eq i32 %id, 0
  br i1 %divergent, label %query, label %normal

query:
  %raw = call i1 @llvm.is.debugging.enabled()
  %enabled = call i1 @llvm.expect.i1(i1 %raw, i1 false)
  br i1 %enabled, label %debug, label %normal

debug:
  call void @llvm.debugtrap()
  br label %normal

normal:
  ret void
}

; GCN-LABEL: divergent_debug_break:
; GCN: s_cbranch_execz [[DIVERGENT_NORMAL:.LBB[0-9_]+]]
; GCN: s_cbranch_cdbgsys_or_user [[DIVERGENT_DEBUG:.LBB[0-9_]+]]
; GCN: [[DIVERGENT_DEBUG]]:
; GCN-NEXT: s_trap 3
; GCN: [[DIVERGENT_NORMAL]]:{{.*}}%normal

define amdgpu_kernel void @two_query_sites(ptr addrspace(1) %out) {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %choose.left = icmp eq i32 %id, 0
  br i1 %choose.left, label %left, label %right

left:
  %left.enabled = call i1 @llvm.is.debugging.enabled()
  br i1 %left.enabled, label %left.debug, label %join

left.debug:
  store volatile i32 1, ptr addrspace(1) %out
  br label %join

right:
  %right.enabled = call i1 @llvm.is.debugging.enabled()
  br i1 %right.enabled, label %right.debug, label %join

right.debug:
  store volatile i32 2, ptr addrspace(1) %out
  br label %join

join:
  ret void
}

; GCN-LABEL: two_query_sites:
; GCN-COUNT-2: s_cbranch_cdbgsys_or_user
; GCN: s_endpgm

; Both reads must survive even though they branch to the same block.
define amdgpu_kernel void @consecutive_queries() {
entry:
  %first = call i1 @llvm.is.debugging.enabled()
  br i1 %first, label %debug, label %second_query

second_query:
  %second = call i1 @llvm.is.debugging.enabled()
  br i1 %second, label %debug, label %exit

exit:
  ret void

debug:
  call void @llvm.trap()
  unreachable
}

; GCN-LABEL: consecutive_queries:
; GCN: s_cbranch_cdbgsys_or_user [[HANDLER:.LBB[0-9_]+]]
; GCN: s_cbranch_cdbgsys_or_user [[HANDLER]]
; GCN: [[HANDLER]]:
; GCN-NEXT: s_trap 2

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "llvm", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "is-debugging-enabled.ll", directory: "/")
!2 = !{i32 2, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "direct_true_first", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{}
!7 = !DILocation(line: 2, column: 3, scope: !4)
!8 = !DILocation(line: 3, column: 3, scope: !4)
!9 = !DILocation(line: 4, column: 3, scope: !4)
!10 = !DILocation(line: 5, column: 3, scope: !4)
!11 = !DILocation(line: 6, column: 3, scope: !4)
