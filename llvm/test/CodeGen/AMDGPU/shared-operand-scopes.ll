; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs -stop-after=finalize-isel -o - %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs -global-isel -global-isel-abort=1 -stop-after=instruction-select -o - %s | FileCheck %s

; CHECK: call void @llvm.memcpy.{{.*}}!alias.scope [[AB:![0-9]+]],
; CHECK: call void @llvm.memmove.{{.*}}!alias.scope [[AB]],
; CHECK: call void @llvm.memcpy.{{.*}}!alias.scope [[XAB:![0-9]+]],
; CHECK: define amdgpu_kernel void @disagree
; CHECK: call void @llvm.memcpy.{{.*}}!alias.scope [[CD:![0-9]+]], !amdgpu.operand.scopes [[MAP:![0-9]+]]
; CHECK-DAG: [[AB]] = !{[[A:![0-9]+]], [[B:![0-9]+]]}
; CHECK-DAG: [[XAB]] = !{[[X:![0-9]+]], [[A]], [[B]]}
; CHECK-DAG: [[SA:![0-9]+]] = !{[[A]]}
; CHECK-DAG: [[SB:![0-9]+]] = !{[[B]]}
; CHECK-DAG: [[XA:![0-9]+]] = !{[[X]], [[A]]}
; CHECK-DAG: [[XB:![0-9]+]] = !{[[X]], [[B]]}
; CHECK-DAG: [[MAP]] = !{[[CD]], [[C:![0-9]+]], [[D:![0-9]+]], null, null}
; CHECK-LABEL: name: reverse_and_extra
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[SB]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[SA]],
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[SA]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[SB]],
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[XB]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[XA]],
; CHECK-LABEL: name: disagree
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[C]],
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[CD]],
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[C]],
; CHECK-LABEL: name: untracked
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[C]],
; CHECK: GLOBAL_LOAD_DWORD{{.*}}!alias.scope [[CD]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}!alias.scope [[CD]],

; CHECK-LABEL: name: untracked_load
; CHECK: GLOBAL_LOAD_DWORD{{.*}}(volatile load {{.*}}!alias.scope [[CD]],
; CHECK: GLOBAL_LOAD_DWORD{{.*}}(load {{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}(store {{.*}}!alias.scope [[C]],
; CHECK-LABEL: name: untracked_store
; CHECK: GLOBAL_LOAD_DWORD{{.*}}(load {{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}(store {{.*}}!alias.scope [[C]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}(volatile store {{.*}}!alias.scope [[CD]],
; CHECK-LABEL: name: unknown_address
; CHECK: GLOBAL_LOAD_DWORD{{.*}}(load {{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}(store {{.*}}!alias.scope [[C]],

; CHECK-LABEL: name: foreign_operand_scope
; CHECK: GLOBAL_LOAD_DWORD{{.*}}(load {{.*}}!alias.scope [[D]],
; CHECK: GLOBAL_STORE_DWORD{{.*}}(store {{.*}}!alias.scope [[CD]],

define amdgpu_kernel void @reverse_and_extra(ptr addrspace(1) noalias %a, ptr addrspace(1) noalias %b) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false)
  fence seq_cst
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 4 %b, ptr addrspace(1) align 4 %a, i64 4, i1 false)
  fence seq_cst
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !0
  ret void
}

; Only the second call has a broad destination entry.
define amdgpu_kernel void @disagree(ptr addrspace(1) %a, ptr addrspace(1) %b) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !8
  fence seq_cst
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !9
  fence seq_cst
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !8
  ret void
}

define amdgpu_kernel void @untracked(ptr addrspace(1) %a, ptr addrspace(1) %b) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !8
  fence seq_cst
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5
  ret void
}

define amdgpu_kernel void @untracked_load(ptr addrspace(1) %a, ptr addrspace(1) %b) {
  %val = load volatile i32, ptr addrspace(1) %a, align 4, !alias.scope !5
  fence seq_cst
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !8
  ret void
}

define amdgpu_kernel void @untracked_store(ptr addrspace(1) %a, ptr addrspace(1) %b) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !8
  fence seq_cst
  store volatile i32 1, ptr addrspace(1) %a, align 4, !alias.scope !5
  ret void
}

define amdgpu_kernel void @unknown_address(ptr addrspace(1) %a, ptr addrspace(1) %b) {
  call void asm sideeffect "", "~{memory}"(), !alias.scope !5
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !8
  ret void
}

define amdgpu_kernel void @foreign_operand_scope(ptr addrspace(1) %a, ptr addrspace(1) %b) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %a, ptr addrspace(1) align 4 %b, i64 4, i1 false), !alias.scope !5, !amdgpu.operand.scopes !10
  ret void
}

declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1 immarg)
declare void @llvm.memmove.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1 immarg)

!0 = !{!1}
!1 = distinct !{!1, !2, !"extra"}
!2 = distinct !{!2, i1 true}
!3 = distinct !{!3, !2, !"a"}
!4 = distinct !{!4, !2, !"b"}
!5 = !{!3, !4}
!6 = !{!3}
!7 = !{!4}
!8 = !{!5, !6, !7, null, null}
!9 = !{!5, !5, !7, null, null}
!10 = !{!5, !0, !7, null, null}
