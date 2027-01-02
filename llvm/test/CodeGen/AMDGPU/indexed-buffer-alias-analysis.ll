; RUN: opt -mtriple=amdgpu -passes=aa-eval -aa-pipeline=amdgpu-aa -print-all-alias-modref-info -disable-output < %s 2>&1 | FileCheck %s

; A descriptor lives in global memory, so the pointers may alias global memory
; but not LDS.
; CHECK-LABEL: Function: indexed
; CHECK-DAG: MayAlias: {{.*}}%a, {{.*}}%b
; CHECK-DAG: MayAlias: {{.*}}%a, {{.*}}%global
; CHECK-DAG: MayAlias: {{.*}}%a, {{.*}}%direct
; CHECK-DAG: NoAlias: {{.*}}%a, {{.*}}%lds

define void @indexed(ptr addrspace(18) %a, ptr addrspace(18) %b,
                     ptr addrspace(1) %global, ptr addrspace(8) %direct,
                     ptr addrspace(3) %lds) {
  load i32, ptr addrspace(18) %a
  load i32, ptr addrspace(18) %b
  load i32, ptr addrspace(1) %global
  load i32, ptr addrspace(8) %direct
  load i32, ptr addrspace(3) %lds
  ret void
}
