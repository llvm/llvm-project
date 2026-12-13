; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -stop-after=finalize-isel -verify-machineinstrs -o - %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel -global-isel-abort=1 -stop-after=instruction-select -verify-machineinstrs -o - %s | FileCheck %s

; CHECK: call void @llvm.amdgcn.load.to.lds.p1({{.*}}!alias.scope [[INHERITED:![0-9]+]], !amdgpu.operand.scopes [[OPS:![0-9]+]]
; CHECK-DAG: [[OPS]] = !{[[INHERITED]], [[GLOBAL:![0-9]+]], [[LDS:![0-9]+]], null, null, null}
; CHECK-DAG: [[GLOBAL]] = !{[[G:![0-9]+]]}
; CHECK-DAG: [[G]] = distinct !{[[G]], {{![0-9]+}}, !"src"}
; CHECK-DAG: [[LDS]] = !{[[L:![0-9]+]]}
; CHECK-DAG: [[L]] = distinct !{[[L]], {{![0-9]+}}, !"dst"}
; CHECK-DAG: [[PARTIAL:![0-9]+]] = !{[[BROAD:![0-9]+]], null, [[DSTONLY:![0-9]+]], null, null, null}
; CHECK-LABEL: name: lds_intrinsic
; CHECK: GLOBAL_LOAD_LDS_DWORD{{.*}} :: (load {{.*}}!alias.scope [[GLOBAL]], addrspace 1), (store {{.*}}!alias.scope [[LDS]], addrspace 3)
define amdgpu_kernel void @lds_intrinsic(ptr addrspace(1) noalias %src, ptr addrspace(3) noalias %dst) {
  call void @llvm.amdgcn.load.to.lds.p1(ptr addrspace(1) %src, ptr addrspace(3) %dst, i32 4, i32 0, i32 0)
  ret void
}

declare void @llvm.amdgcn.load.to.lds.p1(ptr addrspace(1), ptr addrspace(3), i32, i32, i32)

; Only the destination has a single underlying kernel argument. Keep the broad
; scope list on the selected load and refine the store in the same instruction.
; CHECK-LABEL: name: ambiguous_source
; CHECK: GLOBAL_LOAD_LDS_DWORD{{.*}} :: (load {{.*}}!alias.scope [[BROAD]], addrspace 1), (store {{.*}}!alias.scope [[DSTONLY]], addrspace 3)
define amdgpu_kernel void @ambiguous_source(ptr addrspace(1) noalias %a, ptr addrspace(1) noalias %b, ptr addrspace(3) noalias %dst, i32 %flag) {
  %cond = icmp eq i32 %flag, 0
  %src = select i1 %cond, ptr addrspace(1) %a, ptr addrspace(1) %b
  call void @llvm.amdgcn.load.to.lds.p1(ptr addrspace(1) %src, ptr addrspace(3) %dst, i32 4, i32 0, i32 0)
  ret void
}
