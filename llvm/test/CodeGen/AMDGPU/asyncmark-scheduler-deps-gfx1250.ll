; RUN: llc -global-isel=0 -mtriple=amdgpu12.50 -stop-after=machine-scheduler \
; RUN:   -debug-only=machine-scheduler -filetype=null < %s 2>&1 | FileCheck %s
; RUN: llc -global-isel=1 -mtriple=amdgpu12.50 -stop-after=machine-scheduler \
; RUN:   -debug-only=machine-scheduler -filetype=null < %s 2>&1 | FileCheck %s
; RUN: llc -global-isel=0 -mtriple=amdgpu12.50 < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -global-isel=1 -mtriple=amdgpu12.50 < %s | FileCheck %s --check-prefix=ASM
; REQUIRES: asserts

declare void @llvm.amdgcn.ds.atomic.async.barrier.arrive.b64(ptr addrspace(3))
declare void @llvm.amdgcn.global.load.async.to.lds.b32(ptr addrspace(1), ptr addrspace(3), i32, i32)
declare void @llvm.amdgcn.global.store.async.from.lds.b32(ptr addrspace(1), ptr addrspace(3), i32, i32)
declare void @llvm.amdgcn.tensor.store.from.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)
declare void @llvm.amdgcn.asyncmark(i32)
declare void @llvm.amdgcn.wait.asyncmark(i16, i32)

; CHECK-LABEL: cross_counter:%bb.0
; CHECK: SU([[LOAD:[0-9]+]]): GLOBAL_LOAD_ASYNC_TO_LDS_B32
; CHECK-SAME: implicit-def dead $asynccnt, implicit $exec, implicit $asynccnt
; CHECK:   Successors:
; CHECK-NEXT:     SU([[MARK:[0-9]+]]): Data Latency=1 Reg=$asynccnt
; CHECK: SU([[MARK]]): ASYNCMARK
; CHECK-SAME: implicit-def $asyncmarker, implicit $asyncmarker, implicit $asynccnt, implicit $tensorcnt
; CHECK:   Predecessors:
; CHECK-NEXT:     SU([[LOAD]]): Data Latency=1 Reg=$asynccnt
; CHECK-NEXT:   Successors:
; CHECK-NEXT:     SU([[WAIT:[0-9]+]]): Data Latency=1 Reg=$asyncmarker
; CHECK-NEXT:     SU([[TENSOR:[0-9]+]]): Anti Latency=0
; CHECK: SU([[TENSOR]]): TENSOR_STORE_FROM_LDS_d2
; CHECK-SAME: implicit-def{{( dead)?}} $tensorcnt, implicit $exec, implicit $tensorcnt
; CHECK:   Predecessors:
; CHECK-NEXT:     SU([[MARK]]): Anti Latency=0
; CHECK: SU([[WAIT]]): WAIT_ASYNCMARK 0, .AllStages, implicit $asyncmarker
; CHECK:   Predecessors:
; CHECK-NEXT:     SU([[TENSOR]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[MARK]]): Data Latency=1 Reg=$asyncmarker
;
; ASM-LABEL: cross_counter:
; ASM: global_load_async_to_lds_b32
; ASM-NEXT: ; asyncmark(stages=all)
; ASM-NOT: s_wait_asynccnt
; ASM: tensor_store_from_lds
; ASM-NEXT: ; wait_asyncmark(0, stages=all)
; ASM: s_wait_asynccnt 0x0
define amdgpu_ps void @cross_counter(ptr addrspace(1) %src, ptr addrspace(3) %lds, <4 x i32> inreg %d0, <8 x i32> inreg %d1) {
  call void @llvm.amdgcn.global.load.async.to.lds.b32(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> %d0, <8 x i32> %d1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 0)
  ret void
}

; CHECK-LABEL: barrier_arrive_with_asyncmark:%bb.0
; CHECK: SU([[ARRIVE:[0-9]+]]): DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64
; CHECK-SAME: implicit-def dead $asynccnt, implicit $exec, implicit $asynccnt
; CHECK: SU([[MARK1:[0-9]+]]): ASYNCMARK .GLOBAL_LOAD_ASYNC_TO_LDS
; CHECK-SAME: implicit-def $asyncmarker, implicit $asyncmarker, implicit $asynccnt{{$}}
; CHECK:   Predecessors:
; CHECK-NEXT:     SU([[ARRIVE]]): Data Latency=1 Reg=$asynccnt
; CHECK: SU([[STORE:[0-9]+]]): GLOBAL_STORE_ASYNC_FROM_LDS_B32
; CHECK-SAME: implicit-def dead $asynccnt, implicit $exec, implicit $asynccnt
; CHECK:   Predecessors:
; CHECK-NEXT:     SU([[MARK1]]): Anti Latency=0
;
; ASM-LABEL: barrier_arrive_with_asyncmark:
; ASM: ds_atomic_async_barrier_arrive_b64
; ASM: global_load_async_to_lds_b8
; ASM: ; asyncmark(stages=GLOBAL_LOAD_ASYNC_TO_LDS)
; ASM: global_store_async_from_lds_b32
; ASM: ; asyncmark(stages=GLOBAL_STORE_ASYNC_FROM_LDS)
; ASM: ; wait_asyncmark(0, stages=GLOBAL_LOAD_ASYNC_TO_LDS)
; ASM: s_wait_asynccnt 0x0
define amdgpu_ps void @barrier_arrive_with_asyncmark(ptr addrspace(3) %bar, ptr addrspace(1) %dst, ptr addrspace(3) %lds) {
  call void @llvm.amdgcn.ds.atomic.async.barrier.arrive.b64(ptr addrspace(3) %bar)
  call void @llvm.amdgcn.asyncmark(i32 2)
  call void @llvm.amdgcn.global.store.async.from.lds.b32(ptr addrspace(1) %dst, ptr addrspace(3) %lds, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 8)
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 2)
  ret void
}

; CHECK-LABEL: tensor_only_mark:%bb.0
; CHECK: SU([[TENSOR:[0-9]+]]): TENSOR_STORE_FROM_LDS_d2
; CHECK: SU({{[0-9]+}}): ASYNCMARK .TENSOR, implicit-def $asyncmarker, implicit $asyncmarker, implicit $tensorcnt{{$}}
; CHECK:   Predecessors:
; CHECK-NEXT:     SU([[TENSOR]]): Data Latency=1 Reg=$tensorcnt
; CHECK-NEXT:   Successors:
; CHECK-NEXT:     SU([[WAIT:[0-9]+]]): Data Latency=1 Reg=$asyncmarker
; CHECK-NEXT:   Pressure Diff
; CHECK: SU([[WAIT]]): WAIT_ASYNCMARK 0, .TENSOR, implicit $asyncmarker{{$}}
define amdgpu_ps void @tensor_only_mark(ptr addrspace(1) %src, ptr addrspace(3) %lds, <4 x i32> inreg %d0, <8 x i32> inreg %d1) {
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> %d0, <8 x i32> %d1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 1)
  call void @llvm.amdgcn.global.load.async.to.lds.b32(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 0, i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 1)
  ret void
}
