; RUN: opt -mtriple=riscv64 -mattr=+v,-unaligned-vector-mem -passes='print<cost-model>' -disable-output %s 2>&1 | FileCheck %s

define void @vp_memory(ptr %p, <vscale x 2 x i64> %data, <vscale x 2 x i1> %mask, i32 %evl) {
; CHECK-LABEL: 'vp_memory'
; CHECK-NEXT: Cost Model: Found an estimated cost of 2 for instruction: %aligned = call
; CHECK-NEXT: Cost Model: Found an estimated cost of 7 for instruction: %masked = call
; CHECK-NEXT: Cost Model: Found an estimated cost of 5 for instruction: %all_true = call
; CHECK-NEXT: Cost Model: Found an estimated cost of 7 for instruction: call void @llvm.vp.store
; CHECK-NEXT: Cost Model: Found an estimated cost of 4 for instruction: call void @llvm.vp.store
  %aligned = call <vscale x 2 x i64> @llvm.vp.load(ptr align 8 %p, <vscale x 2 x i1> %mask, i32 %evl)
  %masked = call <vscale x 2 x i64> @llvm.vp.load(ptr align 1 %p, <vscale x 2 x i1> %mask, i32 %evl)
  %all_true = call <vscale x 2 x i64> @llvm.vp.load(ptr align 1 %p, <vscale x 2 x i1> splat (i1 true), i32 %evl)
  call void @llvm.vp.store(<vscale x 2 x i64> %data, ptr align 1 %p, <vscale x 2 x i1> %mask, i32 %evl)
  call void @llvm.vp.store(<vscale x 2 x i64> %data, ptr align 1 %p, <vscale x 2 x i1> splat (i1 true), i32 1)
  ret void
}