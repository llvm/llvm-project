; Check the machine-scheduler DAG edges that order GFX9 async LDS DMA around
; llvm.amdgcn.asyncmark.nomemdep. The marks emit no code, so the edges cannot
; be observed in the output; asyncmark-nomemdep.ll checks the resulting code.
; RUN: llc -mtriple=amdgcn -mcpu=gfx900 -stop-after=machine-scheduler \
; RUN:   -debug-only=machine-scheduler -o /dev/null < %s 2>&1 | FileCheck %s
; REQUIRES: asserts

declare void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32>, ptr addrspace(3), i32, i32, i32, i32, i32)
declare void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32>, ptr addrspace(3), i32, i32, i32, i32, i32)
declare void @llvm.amdgcn.asyncmark.nomemdep(i32)
declare void @llvm.amdgcn.wait.asyncmark(i16, i32)
declare i32 @llvm.amdgcn.raw.buffer.load.i32(<4 x i32>, i32, i32, i32)
declare void @llvm.amdgcn.raw.buffer.store.i32(i32, <4 x i32>, i32, i32, i32)

; The mark depends only on $pasyncmarker: an anti dependence from the async load
; before it and a data dependence to the async load after it.
; CHECK-LABEL: {{^}}async_load_with_asyncmark:%bb.0
; CHECK:      SU([[LOAD0:[0-9]+]]): BUFFER_LOAD_DWORD_LDS_OFFSET_PASYNC
; CHECK:      SU([[MARK:[0-9]+]]): ASYNCMARK_NOMEMDEP
; CHECK:        Predecessors:
; CHECK-NEXT:     SU([[LOAD0]]): Anti Latency=0
; CHECK-NEXT:   Successors:
; CHECK-NEXT:     SU([[LOAD1:[0-9]+]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:   Pressure Diff
; CHECK:      SU([[LOAD1]]): BUFFER_LOAD_DWORD_LDS_OFFSET_PASYNC
define amdgpu_ps void @async_load_with_asyncmark(<4 x i32> inreg %rsrc, ptr addrspace(3) inreg %lds) {
  call void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32> %rsrc, ptr addrspace(3) %lds, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 0)
  call void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32> %rsrc, ptr addrspace(3) %lds, i32 4, i32 0, i32 0, i32 0, i32 0)
  ret void
}

; Non-async LDS DMA is not ordered against the mark at all.
; CHECK-LABEL: {{^}}nonasync_load_with_asyncmark:%bb.0
; CHECK:      SU({{[0-9]+}}): ASYNCMARK_NOMEMDEP
; CHECK-NEXT:   # preds left{{.*}}: 0
; CHECK-NEXT:   # succs left{{.*}}: 0
define amdgpu_ps void @nonasync_load_with_asyncmark(<4 x i32> inreg %rsrc, ptr addrspace(3) inreg %lds0, ptr addrspace(3) inreg %lds1) {
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %lds0, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 0)
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %lds1, i32 4, i32 0, i32 0, i32 0, i32 0)
  ret void
}

; Each mark and the wait are ordered after every earlier async load and mark
; through $pasyncmarker. The marks have no memory (Barrier) edges; the wait,
; which is still a memory barrier, does.
; CHECK-LABEL: {{^}}two_batches:%bb.0
; CHECK:      SU([[L0:[0-9]+]]): BUFFER_LOAD_DWORD_LDS_OFFSET_PASYNC
; CHECK:      SU([[L1:[0-9]+]]): BUFFER_LOAD_DWORD_LDS_OFFSET_PASYNC
; CHECK:      SU([[M0:[0-9]+]]): ASYNCMARK_NOMEMDEP
; CHECK:        Predecessors:
; CHECK-NEXT:     SU([[L1]]): Anti Latency=0
; CHECK-NEXT:     SU([[L0]]): Anti Latency=0
; CHECK-NEXT:   Successors:
; CHECK-NEXT:     SU([[M1:[0-9]+]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:     SU([[L2:[0-9]+]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:     SU([[M1]]): Anti Latency=0
; CHECK-NEXT:   Pressure Diff
; CHECK:      SU([[L2]]): BUFFER_LOAD_DWORD_LDS_OFFSET_PASYNC
; CHECK:      SU([[M1]]): ASYNCMARK_NOMEMDEP
; CHECK:        Predecessors:
; CHECK-NEXT:     SU([[L2]]): Anti Latency=0
; CHECK-NEXT:     SU([[M0]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:     SU([[M0]]): Anti Latency=0
; CHECK-NEXT:     SU([[L1]]): Anti Latency=0
; CHECK-NEXT:     SU([[L0]]): Anti Latency=0
; CHECK-NEXT:   Successors:
; CHECK-NEXT:     SU([[W:[0-9]+]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:   Pressure Diff
; CHECK:      SU([[W]]): WAIT_ASYNCMARK
; CHECK:        Predecessors:
; CHECK-NEXT:     SU([[M1]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:     SU([[L2]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[L1]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[L0]]): Ord  Latency=0 Barrier
; CHECK-NEXT:   Pressure Diff
define amdgpu_ps void @two_batches(<4 x i32> inreg %rsrc, ptr addrspace(3) inreg %lds) {
  call void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32> %rsrc, ptr addrspace(3) %lds, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32> %rsrc, ptr addrspace(3) %lds, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 0)
  call void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32> %rsrc, ptr addrspace(3) %lds, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 0)
  ret void
}

; Unrelated loads and stores on either side of the mark have no edges to it,
; but are still ordered against the wait.
; CHECK-LABEL: {{^}}mixed_around_mark:%bb.0
; CHECK:      SU([[GLOAD:[0-9]+]]): {{.*}} = GLOBAL_LOAD_DWORD
; CHECK:      SU([[DSREAD:[0-9]+]]): {{.*}} = DS_READ_B32_gfx9
; CHECK:      SU([[GSTORE:[0-9]+]]): GLOBAL_STORE_DWORD
; CHECK:      SU([[ALOAD0:[0-9]+]]): BUFFER_LOAD_DWORD_LDS_OFFSET_PASYNC
; CHECK:      SU([[MARK:[0-9]+]]): ASYNCMARK_NOMEMDEP
; CHECK:        Predecessors:
; CHECK-NEXT:     SU([[ALOAD0]]): Anti Latency=0
; CHECK-NEXT:   Successors:
; CHECK-NEXT:     SU([[W:[0-9]+]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:     SU([[ALOAD1:[0-9]+]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:   Pressure Diff
; CHECK:      SU([[BLOAD:[0-9]+]]): {{.*}} = BUFFER_LOAD_DWORD_OFFSET
; CHECK:      SU([[DSWRITE:[0-9]+]]): DS_WRITE_B32_gfx9
; CHECK:      SU([[BSTORE:[0-9]+]]): BUFFER_STORE_DWORD_OFFSET_exact
; CHECK:      SU([[ALOAD1]]): BUFFER_LOAD_DWORD_LDS_OFFSET_PASYNC
; CHECK:      SU([[W]]): WAIT_ASYNCMARK
; CHECK:        Predecessors:
; CHECK-NEXT:     SU([[ALOAD1]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[BSTORE]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[DSWRITE]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[BLOAD]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[MARK]]): Data Latency=1 Reg=$pasyncmarker
; CHECK-NEXT:     SU([[ALOAD0]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[GSTORE]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[DSREAD]]): Ord  Latency=0 Barrier
; CHECK-NEXT:     SU([[GLOAD]]): Ord  Latency=0 Barrier
; CHECK-NEXT:   Pressure Diff
define amdgpu_ps float @mixed_around_mark(<4 x i32> inreg %rsrc, ptr addrspace(1) %g, ptr addrspace(3) %l, ptr addrspace(3) %l2, i32 %x) {
  %a = load i32, ptr addrspace(1) %g
  %b = load i32, ptr addrspace(3) %l2
  store i32 %x, ptr addrspace(1) %g
  call void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32> %rsrc, ptr addrspace(3) %l, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark.nomemdep(i32 0)
  %c = call i32 @llvm.amdgcn.raw.buffer.load.i32(<4 x i32> %rsrc, i32 0, i32 0, i32 0)
  store i32 %x, ptr addrspace(3) %l2
  call void @llvm.amdgcn.raw.buffer.store.i32(i32 %x, <4 x i32> %rsrc, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.raw.buffer.load.async.lds(<4 x i32> %rsrc, ptr addrspace(3) %l, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 0)
  %ab = add i32 %a, %b
  %abc = add i32 %ab, %c
  %ret = bitcast i32 %abc to float
  ret float %ret
}
