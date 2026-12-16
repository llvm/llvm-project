; RUN: opt -passes="print<cost-model>" -disable-output -mtriple=amdgpu8.03-unknown-amdhsa < %s 2>&1 | FileCheck %s

; Verify BasicTTIImplBase::getMemIntrinsicInstrCost propagates pointer address
; spaces into getCommonMaskedMemoryOpCost -> getMemoryOpCost. On gfx803,
; private (addrspace(5)) has 4-byte max load/store width (so each i64 costs 2),
; whereas global (addrspace(1)) has 16-byte max width (so each i64 costs 1).

define <4 x i64> @masked_load_global(ptr addrspace(1) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_load_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: %r = call <4 x i64> @llvm.masked.load.v4i64.p1
  %r = call <4 x i64> @llvm.masked.load.v4i64.p1(ptr addrspace(1) align 8 %p, <4 x i1> %m, <4 x i64> poison)
  ret <4 x i64> %r
}

define <4 x i64> @masked_load_private(ptr addrspace(5) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_load_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: %r = call <4 x i64> @llvm.masked.load.v4i64.p5
  %r = call <4 x i64> @llvm.masked.load.v4i64.p5(ptr addrspace(5) align 8 %p, <4 x i1> %m, <4 x i64> poison)
  ret <4 x i64> %r
}

define void @masked_store_global(<4 x i64> %v, ptr addrspace(1) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_store_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: call void @llvm.masked.store.v4i64.p1
  call void @llvm.masked.store.v4i64.p1(<4 x i64> %v, ptr addrspace(1) align 8 %p, <4 x i1> %m)
  ret void
}

define void @masked_store_private(<4 x i64> %v, ptr addrspace(5) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_store_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: call void @llvm.masked.store.v4i64.p5
  call void @llvm.masked.store.v4i64.p5(<4 x i64> %v, ptr addrspace(5) align 8 %p, <4 x i1> %m)
  ret void
}

define <4 x i64> @masked_gather_global(<4 x ptr addrspace(1)> %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_gather_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: %r = call <4 x i64> @llvm.masked.gather.v4i64.v4p1
  %r = call <4 x i64> @llvm.masked.gather.v4i64.v4p1(<4 x ptr addrspace(1)> align 8 %p, <4 x i1> %m, <4 x i64> poison)
  ret <4 x i64> %r
}

define <4 x i64> @masked_gather_private(<4 x ptr addrspace(5)> %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_gather_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: %r = call <4 x i64> @llvm.masked.gather.v4i64.v4p5
  %r = call <4 x i64> @llvm.masked.gather.v4i64.v4p5(<4 x ptr addrspace(5)> align 8 %p, <4 x i1> %m, <4 x i64> poison)
  ret <4 x i64> %r
}

define void @masked_scatter_global(<4 x i64> %v, <4 x ptr addrspace(1)> %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_scatter_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: call void @llvm.masked.scatter.v4i64.v4p1
  call void @llvm.masked.scatter.v4i64.v4p1(<4 x i64> %v, <4 x ptr addrspace(1)> align 8 %p, <4 x i1> %m)
  ret void
}

define void @masked_scatter_private(<4 x i64> %v, <4 x ptr addrspace(5)> %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_scatter_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: call void @llvm.masked.scatter.v4i64.v4p5
  call void @llvm.masked.scatter.v4i64.v4p5(<4 x i64> %v, <4 x ptr addrspace(5)> align 8 %p, <4 x i1> %m)
  ret void
}

define <4 x i64> @masked_expandload_global(ptr addrspace(1) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_expandload_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: %r = call <4 x i64> @llvm.masked.expandload.v4i64.p1
  %r = call <4 x i64> @llvm.masked.expandload.v4i64.p1(ptr addrspace(1) align 8 %p, <4 x i1> %m, <4 x i64> poison)
  ret <4 x i64> %r
}

define <4 x i64> @masked_expandload_private(ptr addrspace(5) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_expandload_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: %r = call <4 x i64> @llvm.masked.expandload.v4i64.p5
  %r = call <4 x i64> @llvm.masked.expandload.v4i64.p5(ptr addrspace(5) align 8 %p, <4 x i1> %m, <4 x i64> poison)
  ret <4 x i64> %r
}

define void @masked_compressstore_global(<4 x i64> %v, ptr addrspace(1) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_compressstore_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: call void @llvm.masked.compressstore.v4i64.p1
  call void @llvm.masked.compressstore.v4i64.p1(<4 x i64> %v, ptr addrspace(1) align 8 %p, <4 x i1> %m)
  ret void
}

define void @masked_compressstore_private(<4 x i64> %v, ptr addrspace(5) %p, <4 x i1> %m) {
; CHECK-LABEL: 'masked_compressstore_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: call void @llvm.masked.compressstore.v4i64.p5
  call void @llvm.masked.compressstore.v4i64.p5(<4 x i64> %v, ptr addrspace(5) align 8 %p, <4 x i1> %m)
  ret void
}

define <4 x i64> @vp_strided_load_global(ptr addrspace(1) %p, i64 %s, <4 x i1> %m, i32 %evl) {
; CHECK-LABEL: 'vp_strided_load_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: %r = call <4 x i64> @llvm.experimental.vp.strided.load.v4i64.p1.i64
  %r = call <4 x i64> @llvm.experimental.vp.strided.load.v4i64.p1.i64(ptr addrspace(1) align 8 %p, i64 %s, <4 x i1> %m, i32 %evl)
  ret <4 x i64> %r
}

define <4 x i64> @vp_strided_load_private(ptr addrspace(5) %p, i64 %s, <4 x i1> %m, i32 %evl) {
; CHECK-LABEL: 'vp_strided_load_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: %r = call <4 x i64> @llvm.experimental.vp.strided.load.v4i64.p5.i64
  %r = call <4 x i64> @llvm.experimental.vp.strided.load.v4i64.p5.i64(ptr addrspace(5) align 8 %p, i64 %s, <4 x i1> %m, i32 %evl)
  ret <4 x i64> %r
}

define void @vp_strided_store_global(<4 x i64> %v, ptr addrspace(1) %p, i64 %s, <4 x i1> %m, i32 %evl) {
; CHECK-LABEL: 'vp_strided_store_global'
; CHECK-NEXT: Cost Model: Found an estimated cost of 40 for instruction: call void @llvm.experimental.vp.strided.store.v4i64.p1.i64
  call void @llvm.experimental.vp.strided.store.v4i64.p1.i64(<4 x i64> %v, ptr addrspace(1) align 8 %p, i64 %s, <4 x i1> %m, i32 %evl)
  ret void
}

define void @vp_strided_store_private(<4 x i64> %v, ptr addrspace(5) %p, i64 %s, <4 x i1> %m, i32 %evl) {
; CHECK-LABEL: 'vp_strided_store_private'
; CHECK-NEXT: Cost Model: Found an estimated cost of 44 for instruction: call void @llvm.experimental.vp.strided.store.v4i64.p5.i64
  call void @llvm.experimental.vp.strided.store.v4i64.p5.i64(<4 x i64> %v, ptr addrspace(5) align 8 %p, i64 %s, <4 x i1> %m, i32 %evl)
  ret void
}

declare <4 x i64> @llvm.masked.load.v4i64.p1(ptr addrspace(1), <4 x i1>, <4 x i64>)
declare <4 x i64> @llvm.masked.load.v4i64.p5(ptr addrspace(5), <4 x i1>, <4 x i64>)
declare void @llvm.masked.store.v4i64.p1(<4 x i64>, ptr addrspace(1), <4 x i1>)
declare void @llvm.masked.store.v4i64.p5(<4 x i64>, ptr addrspace(5), <4 x i1>)
declare <4 x i64> @llvm.masked.gather.v4i64.v4p1(<4 x ptr addrspace(1)>, <4 x i1>, <4 x i64>)
declare <4 x i64> @llvm.masked.gather.v4i64.v4p5(<4 x ptr addrspace(5)>, <4 x i1>, <4 x i64>)
declare void @llvm.masked.scatter.v4i64.v4p1(<4 x i64>, <4 x ptr addrspace(1)>, <4 x i1>)
declare void @llvm.masked.scatter.v4i64.v4p5(<4 x i64>, <4 x ptr addrspace(5)>, <4 x i1>)
declare <4 x i64> @llvm.masked.expandload.v4i64.p1(ptr addrspace(1), <4 x i1>, <4 x i64>)
declare <4 x i64> @llvm.masked.expandload.v4i64.p5(ptr addrspace(5), <4 x i1>, <4 x i64>)
declare void @llvm.masked.compressstore.v4i64.p1(<4 x i64>, ptr addrspace(1), <4 x i1>)
declare void @llvm.masked.compressstore.v4i64.p5(<4 x i64>, ptr addrspace(5), <4 x i1>)
declare <4 x i64> @llvm.experimental.vp.strided.load.v4i64.p1.i64(ptr addrspace(1), i64, <4 x i1>, i32)
declare <4 x i64> @llvm.experimental.vp.strided.load.v4i64.p5.i64(ptr addrspace(5), i64, <4 x i1>, i32)
declare void @llvm.experimental.vp.strided.store.v4i64.p1.i64(<4 x i64>, ptr addrspace(1), i64, <4 x i1>, i32)
declare void @llvm.experimental.vp.strided.store.v4i64.p5.i64(<4 x i64>, ptr addrspace(5), i64, <4 x i1>, i32)
