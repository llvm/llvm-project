; REQUIRES: asserts
; RUN: llc -mtriple=amdgpu9.50 -debug-only=machine-scheduler -filetype=null < %s 2>&1 | FileCheck %s

define amdgpu_kernel void @test_store_to_lds_dma_sequencing_store_latency(ptr addrspace(8) %rsrc, ptr addrspace(3) %lds) {
; CHECK-LABEL: test_store_to_lds_dma_sequencing_store_latency:%bb.0
; CHECK:       Promoting SU([[S:[0-9]+]]) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU({{[0-9]+}}): DS_WRITE_B32
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; CHECK:       SU([[S]]): BUFFER_LOAD_DWORD_LDS_OFFSET
  store i32 0, ptr addrspace(3) %lds
  call void @llvm.amdgcn.raw.ptr.buffer.load.lds(ptr addrspace(8) %rsrc, ptr addrspace(3) %lds, i32 4, i32 0, i32 0, i32 0, i32 0)
  ret void
}
