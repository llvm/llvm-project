; RUN: opt -passes="print<cost-model>" -cost-kind=code-size -disable-output -mtriple=riscv64 -mattr=+v < %s 2>&1 | FileCheck %s --check-prefixes=CHECK,RV64
; RUN: opt -passes="print<cost-model>" -cost-kind=code-size -disable-output -mtriple=riscv32 -mattr=+v < %s 2>&1 | FileCheck %s --check-prefixes=CHECK,RV32
; RUN: opt -passes="print<cost-model>" -cost-kind=code-size -disable-output -mtriple=riscv64 < %s 2>&1 | FileCheck %s --check-prefixes=UNSUPPORTED

define void @masked_load_store(ptr %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> %v2, <vscale x 16 x i1> %m16, <vscale x 16 x i64> %v16, <4 x i1> %mf, <4 x i32> %vf) {
; CHECK-LABEL: 'masked_load_store'
; CHECK-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %ml2 = call <vscale x 2 x i16> @llvm.masked.load.nxv2i16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> poison)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: call void @llvm.masked.store.nxv2i16.p0(<vscale x 2 x i16> %v2, ptr align 2 %p, <vscale x 2 x i1> %m2)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 2 for instruction: %ml16 = call <vscale x 16 x i64> @llvm.masked.load.nxv16i64.p0(ptr align 8 %p, <vscale x 16 x i1> %m16, <vscale x 16 x i64> poison)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 2 for instruction: call void @llvm.masked.store.nxv16i64.p0(<vscale x 16 x i64> %v16, ptr align 8 %p, <vscale x 16 x i1> %m16)
; CHECK-NEXT:  Cost Model: Invalid cost for instruction: %ml_f16 = call <vscale x 2 x half> @llvm.masked.load.nxv2f16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x half> poison)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %mlf = call <4 x i32> @llvm.masked.load.v4i32.p0(ptr align 4 %p, <4 x i1> %mf, <4 x i32> poison)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: call void @llvm.masked.store.v4i32.p0(<4 x i32> %vf, ptr align 4 %p, <4 x i1> %mf)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: ret void
;
; UNSUPPORTED-LABEL: 'masked_load_store'
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %ml2 = call <vscale x 2 x i16> @llvm.masked.load.nxv2i16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> poison)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: call void @llvm.masked.store.nxv2i16.p0(<vscale x 2 x i16> %v2, ptr align 2 %p, <vscale x 2 x i1> %m2)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %ml16 = call <vscale x 16 x i64> @llvm.masked.load.nxv16i64.p0(ptr align 8 %p, <vscale x 16 x i1> %m16, <vscale x 16 x i64> poison)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: call void @llvm.masked.store.nxv16i64.p0(<vscale x 16 x i64> %v16, ptr align 8 %p, <vscale x 16 x i1> %m16)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %ml_f16 = call <vscale x 2 x half> @llvm.masked.load.nxv2f16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x half> poison)
; UNSUPPORTED-NEXT:  Cost Model: Found an estimated cost of 8 for instruction: %mlf = call <4 x i32> @llvm.masked.load.v4i32.p0(ptr align 4 %p, <4 x i1> %mf, <4 x i32> poison)
; UNSUPPORTED-NEXT:  Cost Model: Found an estimated cost of 8 for instruction: call void @llvm.masked.store.v4i32.p0(<4 x i32> %vf, ptr align 4 %p, <4 x i1> %mf)
; UNSUPPORTED-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: ret void
;
  %ml2 = call <vscale x 2 x i16> @llvm.masked.load.nxv2i16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> poison)
  call void @llvm.masked.store.nxv2i16.p0(<vscale x 2 x i16> %v2, ptr align 2 %p, <vscale x 2 x i1> %m2)
  %ml16 = call <vscale x 16 x i64> @llvm.masked.load.nxv16i64.p0(ptr align 8 %p, <vscale x 16 x i1> %m16, <vscale x 16 x i64> poison)
  call void @llvm.masked.store.nxv16i64.p0(<vscale x 16 x i64> %v16, ptr align 8 %p, <vscale x 16 x i1> %m16)
  %ml_f16 = call <vscale x 2 x half> @llvm.masked.load.nxv2f16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x half> poison)
  %mlf = call <4 x i32> @llvm.masked.load.v4i32.p0(ptr align 4 %p, <4 x i1> %mf, <4 x i32> poison)
  call void @llvm.masked.store.v4i32.p0(<4 x i32> %vf, ptr align 4 %p, <4 x i1> %mf)
  ret void
}

define void @gather_scatter(<vscale x 2 x ptr> %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i8> %v2, <vscale x 16 x ptr> %ptrs16, <vscale x 16 x i1> %m16, <vscale x 16 x i8> %v16, i32 %evl) {
; RV64-LABEL: 'gather_scatter'
; RV64-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %mg2 = call <vscale x 2 x i8> @llvm.masked.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i8> poison)
; RV64-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: call void @llvm.masked.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2)
; RV64-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %vg2 = call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
; RV64-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: call void @llvm.vp.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
; RV64-NEXT:  Cost Model: Found an estimated cost of 2 for instruction: %mg16 = call <vscale x 16 x i8> @llvm.masked.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, <vscale x 16 x i8> poison)
; RV64-NEXT:  Cost Model: Found an estimated cost of 2 for instruction: %vg16 = call <vscale x 16 x i8> @llvm.vp.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, i32 %evl)
; RV64-NEXT:  Cost Model: Invalid cost for instruction: %mg_unaligned = call <vscale x 2 x i32> @llvm.masked.gather.nxv2i32.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i32> poison)
; RV64-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: ret void
;
; RV32-LABEL: 'gather_scatter'
; RV32-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %mg2 = call <vscale x 2 x i8> @llvm.masked.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i8> poison)
; RV32-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: call void @llvm.masked.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2)
; RV32-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %vg2 = call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
; RV32-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: call void @llvm.vp.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
; RV32-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %mg16 = call <vscale x 16 x i8> @llvm.masked.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, <vscale x 16 x i8> poison)
; RV32-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: %vg16 = call <vscale x 16 x i8> @llvm.vp.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, i32 %evl)
; RV32-NEXT:  Cost Model: Invalid cost for instruction: %mg_unaligned = call <vscale x 2 x i32> @llvm.masked.gather.nxv2i32.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i32> poison)
; RV32-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: ret void
;
; UNSUPPORTED-LABEL: 'gather_scatter'
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %mg2 = call <vscale x 2 x i8> @llvm.masked.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i8> poison)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: call void @llvm.masked.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %vg2 = call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: call void @llvm.vp.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %mg16 = call <vscale x 16 x i8> @llvm.masked.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, <vscale x 16 x i8> poison)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %vg16 = call <vscale x 16 x i8> @llvm.vp.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, i32 %evl)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %mg_unaligned = call <vscale x 2 x i32> @llvm.masked.gather.nxv2i32.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i32> poison)
; UNSUPPORTED-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: ret void
;
  %mg2 = call <vscale x 2 x i8> @llvm.masked.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i8> poison)
  call void @llvm.masked.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2)
  %vg2 = call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
  call void @llvm.vp.scatter.nxv2i8.nxv2p0(<vscale x 2 x i8> %v2, <vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, i32 %evl)
  %mg16 = call <vscale x 16 x i8> @llvm.masked.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, <vscale x 16 x i8> poison)
  %vg16 = call <vscale x 16 x i8> @llvm.vp.gather.nxv16i8.nxv16p0(<vscale x 16 x ptr> align 1 %ptrs16, <vscale x 16 x i1> %m16, i32 %evl)
  %mg_unaligned = call <vscale x 2 x i32> @llvm.masked.gather.nxv2i32.nxv2p0(<vscale x 2 x ptr> align 1 %ptrs2, <vscale x 2 x i1> %m2, <vscale x 2 x i32> poison)
  ret void
}

define void @expandload_compressstore(ptr %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> %v2, <vscale x 16 x i1> %m16, <vscale x 16 x i64> %v16, <vscale x 64 x i1> %m64) {
; CHECK-LABEL: 'expandload_compressstore'
; CHECK-NEXT:  Cost Model: Found an estimated cost of 6 for instruction: %el2 = call <vscale x 2 x i16> @llvm.masked.expandload.nxv2i16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> poison)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 4 for instruction: call void @llvm.masked.compressstore.nxv2i16.p0(<vscale x 2 x i16> %v2, ptr align 2 %p, <vscale x 2 x i1> %m2)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 12 for instruction: %el16 = call <vscale x 16 x i64> @llvm.masked.expandload.nxv16i64.p0(ptr align 8 %p, <vscale x 16 x i1> %m16, <vscale x 16 x i64> poison)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 8 for instruction: call void @llvm.masked.compressstore.nxv16i64.p0(<vscale x 16 x i64> %v16, ptr align 8 %p, <vscale x 16 x i1> %m16)
; CHECK-NEXT:  Cost Model: Invalid cost for instruction: %el64 = call <vscale x 64 x i8> @llvm.masked.expandload.nxv64i8.p0(ptr align 1 %p, <vscale x 64 x i1> %m64, <vscale x 64 x i8> poison)
; CHECK-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: ret void
;
; UNSUPPORTED-LABEL: 'expandload_compressstore'
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %el2 = call <vscale x 2 x i16> @llvm.masked.expandload.nxv2i16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> poison)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: call void @llvm.masked.compressstore.nxv2i16.p0(<vscale x 2 x i16> %v2, ptr align 2 %p, <vscale x 2 x i1> %m2)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %el16 = call <vscale x 16 x i64> @llvm.masked.expandload.nxv16i64.p0(ptr align 8 %p, <vscale x 16 x i1> %m16, <vscale x 16 x i64> poison)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: call void @llvm.masked.compressstore.nxv16i64.p0(<vscale x 16 x i64> %v16, ptr align 8 %p, <vscale x 16 x i1> %m16)
; UNSUPPORTED-NEXT:  Cost Model: Invalid cost for instruction: %el64 = call <vscale x 64 x i8> @llvm.masked.expandload.nxv64i8.p0(ptr align 1 %p, <vscale x 64 x i1> %m64, <vscale x 64 x i8> poison)
; UNSUPPORTED-NEXT:  Cost Model: Found an estimated cost of 1 for instruction: ret void
;
  %el2 = call <vscale x 2 x i16> @llvm.masked.expandload.nxv2i16.p0(ptr align 2 %p, <vscale x 2 x i1> %m2, <vscale x 2 x i16> poison)
  call void @llvm.masked.compressstore.nxv2i16.p0(<vscale x 2 x i16> %v2, ptr align 2 %p, <vscale x 2 x i1> %m2)
  %el16 = call <vscale x 16 x i64> @llvm.masked.expandload.nxv16i64.p0(ptr align 8 %p, <vscale x 16 x i1> %m16, <vscale x 16 x i64> poison)
  call void @llvm.masked.compressstore.nxv16i64.p0(<vscale x 16 x i64> %v16, ptr align 8 %p, <vscale x 16 x i1> %m16)
  %el64 = call <vscale x 64 x i8> @llvm.masked.expandload.nxv64i8.p0(ptr align 1 %p, <vscale x 64 x i1> %m64, <vscale x 64 x i8> poison)
  ret void
}
