; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs -stop-after=finalize-isel < %s | FileCheck %s --check-prefix=MIR

; MIR: call void @llvm.memcpy.p1.p1.i64({{.*}}!alias.scope [[INHERITED:![0-9]+]], !amdgpu.operand.scopes [[ENDS:![0-9]+]]
; MIR-DAG: [[ENDS]] = !{[[INHERITED]], [[WRITE:![0-9]+]], [[READ:![0-9]+]], null, null}
; MIR-DAG: [[READ]] = !{[[COMMON:![0-9]+]], [[SRC:![0-9]+]]}
; MIR-DAG: [[WRITE]] = !{[[COMMON]], [[DST:![0-9]+]]}
; MIR-LABEL: name: independent
; MIR: GLOBAL_LOAD_DWORDX4{{.*}}(load {{.*}} from {{[^,]+}}, !alias.scope [[READ]],
; MIR: GLOBAL_STORE_DWORDX4{{.*}}(store {{.*}} into {{[^,]+}}, !alias.scope [[WRITE]],

define amdgpu_kernel void @independent(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: independent:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_store
; CHECK-NOT: s_waitcnt vmcnt(0)
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_store_dwordx4
  %out.next = getelementptr i8, ptr addrspace(1) %out, i64 16
  %in.next = getelementptr i8, ptr addrspace(1) %in, i64 16
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 16 %in, i64 16, i1 false), !alias.scope !10
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out.next, ptr addrspace(1) align 16 %in.next, i64 16, i1 false)
  ret void
}

; The second load overlaps the first store by 12 bytes.
define amdgpu_kernel void @overlap(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %tmp, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: overlap:
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
  %middle = getelementptr i8, ptr addrspace(1) %tmp, i64 4
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %tmp, ptr addrspace(1) align 16 %in, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 4 %middle, i64 16, i1 false)
  ret void
}

; The first memcpy copies in the opposite direction. The two copy sources still
; use %in and both destinations use %out.
define amdgpu_kernel void @ambiguous_roles(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: ambiguous_roles:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_store_dwordx4
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_store_dwordx4
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %in, ptr addrspace(1) align 4 %out, i64 4, i1 true)
  %out.next = getelementptr i8, ptr addrspace(1) %out, i64 16
  %in.next = getelementptr i8, ptr addrspace(1) %in, i64 16
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 16 %in, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out.next, ptr addrspace(1) align 16 %in.next, i64 16, i1 false)
  ret void
}

declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1 immarg)

define amdgpu_kernel void @inline_roles(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: inline_roles:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_store_dwordx4
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_store_dwordx4
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %in, ptr addrspace(1) align 4 %out, i64 4, i1 true)
  %out.next = getelementptr i8, ptr addrspace(1) %out, i64 16
  %in.next = getelementptr i8, ptr addrspace(1) %in, i64 16
  call void @llvm.memcpy.inline.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 16 %in, i64 16, i1 false)
  call void @llvm.memcpy.inline.p1.p1.i64(ptr addrspace(1) align 16 %out.next, ptr addrspace(1) align 16 %in.next, i64 16, i1 false)
  ret void
}

define amdgpu_kernel void @memmove_roles(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: memmove_roles:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_store_dwordx4
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_store_dwordx4
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %in, ptr addrspace(1) align 4 %out, i64 4, i1 true)
  %out.next = getelementptr i8, ptr addrspace(1) %out, i64 16
  %in.next = getelementptr i8, ptr addrspace(1) %in, i64 16
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 16 %in, i64 16, i1 false)
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 16 %out.next, ptr addrspace(1) align 16 %in.next, i64 16, i1 false)
  ret void
}

define amdgpu_kernel void @raw_slots(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: raw_slots:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_load
; CHECK: global_store_dwordx4
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %slots = load <2 x i64>, ptr addrspace(4) %segment, align 16
  %dst.bits = extractelement <2 x i64> %slots, i64 0
  %src.bits = extractelement <2 x i64> %slots, i64 1
  %dst = inttoptr i64 %dst.bits to ptr addrspace(1)
  %src = inttoptr i64 %src.bits to ptr addrspace(1)
  %dst.next = getelementptr i8, ptr addrspace(1) %dst, i64 16
  %src.next = getelementptr i8, ptr addrspace(1) %src, i64 16
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %dst, ptr addrspace(1) align 16 %src, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %dst.next, ptr addrspace(1) align 16 %src.next, i64 16, i1 false)
  ret void
}

; The unknown destination of the first copy may overlap the unknown source
; of the second. Their opposite endpoints have different noalias formals.
define amdgpu_kernel void @mixed_unknown(ptr addrspace(1) noalias %a, ptr addrspace(1) noalias %b, ptr addrspace(1) %table) {
; CHECK-LABEL: mixed_unknown:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
  %slot = getelementptr ptr addrspace(1), ptr addrspace(1) %table, i64 1
  %x = load ptr addrspace(1), ptr addrspace(1) %table
  %y = load ptr addrspace(1), ptr addrspace(1) %slot
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %x, ptr addrspace(1) align 16 %a, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %b, ptr addrspace(1) align 16 %y, i64 16, i1 false)
  ret void
}

; These consecutive memmoves share a formal. The second reads twelve bytes
; written by the first, even though each individual move has disjoint endpoints.
define amdgpu_kernel void @overlap_moves(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %tmp, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: overlap_moves:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
  %middle = getelementptr i8, ptr addrspace(1) %tmp, i64 4
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 16 %tmp, ptr addrspace(1) align 16 %in, i64 16, i1 false)
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 4 %middle, i64 16, i1 false)
  ret void
}

define amdgpu_kernel void @formal_with_raw(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %in) {
; CHECK-LABEL: formal_with_raw:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_store
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_store_dwordx4
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %raw = load volatile ptr addrspace(1), ptr addrspace(4) %segment, align 8
  %out.next = getelementptr i8, ptr addrspace(1) %out, i64 16
  %in.next = getelementptr i8, ptr addrspace(1) %in, i64 16
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 16 %in, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out.next, ptr addrspace(1) align 16 %in.next, i64 16, i1 false)
  ret void
}

define amdgpu_kernel void @formal_with_byref(ptr addrspace(1) noalias %out, ptr addrspace(1) noalias %in, ptr addrspace(4) byref(ptr addrspace(1)) %payload) {
; CHECK-LABEL: formal_with_byref:
; CHECK: global_load_dwordx4
; CHECK-NOT: global_store
; CHECK: global_load_dwordx4
; CHECK: global_store_dwordx4
; CHECK: global_store_dwordx4
  %raw = load volatile ptr addrspace(1), ptr addrspace(4) %payload, align 8
  %out.next = getelementptr i8, ptr addrspace(1) %out, i64 16
  %in.next = getelementptr i8, ptr addrspace(1) %in, i64 16
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out, ptr addrspace(1) align 16 %in, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %out.next, ptr addrspace(1) align 16 %in.next, i64 16, i1 false)
  ret void
}

!10 = !{!11}
!11 = distinct !{!11, !12, !"outer"}
!12 = distinct !{!12}
