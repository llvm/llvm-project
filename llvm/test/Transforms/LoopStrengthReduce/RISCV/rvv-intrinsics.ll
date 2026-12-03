; REQUIRES: asserts
; RUN: opt -mtriple=riscv64 -mattr=+v -passes=loop-reduce -debug-only=loop-reduce -disable-output < %s 2>&1 | FileCheck %s

; RVV load/store operands are addresses with their vector access type and
; address space; the scalar induction used by the exit stays a Basic use.

target datalayout = "e-m:e-p:64:64-p1:64:64-i64:64-i128:128-n64-S128"

; CHECK-LABEL: LSR on loop %unit_stride.loop:
; CHECK: LSR is examining the following uses:
; CHECK-NEXT: LSR Use: Kind=Basic,
; CHECK-NEXT: reg(
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%dst,+,8}
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%src,+,8}
define void @unit_stride(ptr %src, ptr %dst) {
entry:
  br label %unit_stride.loop

unit_stride.loop:
  %i = phi i64 [ 0, %entry ], [ %next, %unit_stride.loop ]
  %src.addr = getelementptr i8, ptr %src, i64 %i
  %dst.addr = getelementptr i8, ptr %dst, i64 %i
  %v = call <vscale x 4 x i8> @llvm.riscv.vle.nxv4i8.p0.i64(<vscale x 4 x i8> poison, ptr %src.addr, i64 8)
  call void @llvm.riscv.vse.nxv4i8.p0.i64(<vscale x 4 x i8> %v, ptr %dst.addr, i64 8)
  %next = add nuw nsw i64 %i, 8
  %more = icmp ult i64 %i, 1016
  br i1 %more, label %unit_stride.loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: LSR on loop %masked.loop:
; CHECK: LSR is examining the following uses:
; CHECK-NEXT: LSR Use: Kind=Basic,
; CHECK-NEXT: reg(
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%dst,+,8}
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%src,+,8}
define void @masked(ptr %src, ptr %dst, <vscale x 4 x i1> %mask) {
entry:
  br label %masked.loop

masked.loop:
  %i = phi i64 [ 0, %entry ], [ %next, %masked.loop ]
  %src.addr = getelementptr i8, ptr %src, i64 %i
  %dst.addr = getelementptr i8, ptr %dst, i64 %i
  %v = call <vscale x 4 x i8> @llvm.riscv.vle.mask.nxv4i8.p0.i64(<vscale x 4 x i8> poison, ptr %src.addr, <vscale x 4 x i1> %mask, i64 8, i64 3)
  call void @llvm.riscv.vse.mask.nxv4i8.p0.i64(<vscale x 4 x i8> %v, ptr %dst.addr, <vscale x 4 x i1> %mask, i64 8)
  %next = add nuw nsw i64 %i, 8
  %more = icmp ult i64 %i, 1016
  br i1 %more, label %masked.loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: LSR on loop %strided.loop:
; CHECK: LSR is examining the following uses:
; CHECK-NEXT: LSR Use: Kind=Basic,
; CHECK-NEXT: reg(
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%dst,+,8}
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%src,+,8}
define void @strided(ptr %src, ptr %dst, i64 %stride) {
entry:
  br label %strided.loop

strided.loop:
  %i = phi i64 [ 0, %entry ], [ %next, %strided.loop ]
  %src.addr = getelementptr i8, ptr %src, i64 %i
  %dst.addr = getelementptr i8, ptr %dst, i64 %i
  %v = call <vscale x 4 x i8> @llvm.riscv.vlse.nxv4i8.p0.i64(<vscale x 4 x i8> poison, ptr %src.addr, i64 %stride, i64 8)
  call void @llvm.riscv.vsse.nxv4i8.p0.i64(<vscale x 4 x i8> %v, ptr %dst.addr, i64 %stride, i64 8)
  %next = add nuw nsw i64 %i, 8
  %more = icmp ult i64 %i, 1016
  br i1 %more, label %strided.loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: LSR on loop %indexed.loop:
; CHECK: LSR is examining the following uses:
; CHECK-NEXT: LSR Use: Kind=Basic,
; CHECK-NEXT: reg(
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%dst,+,8}
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(0),
; CHECK-NEXT: reg({%src,+,8}
define void @indexed(ptr %src, ptr %dst, <vscale x 4 x i64> %offsets) {
entry:
  br label %indexed.loop

indexed.loop:
  %i = phi i64 [ 0, %entry ], [ %next, %indexed.loop ]
  %src.addr = getelementptr i8, ptr %src, i64 %i
  %dst.addr = getelementptr i8, ptr %dst, i64 %i
  %v = call <vscale x 4 x i8> @llvm.riscv.vluxei.nxv4i8.nxv4i64.i64(<vscale x 4 x i8> poison, ptr %src.addr, <vscale x 4 x i64> %offsets, i64 8)
  call void @llvm.riscv.vsuxei.nxv4i8.nxv4i64.i64(<vscale x 4 x i8> %v, ptr %dst.addr, <vscale x 4 x i64> %offsets, i64 8)
  %next = add nuw nsw i64 %i, 8
  %more = icmp ult i64 %i, 1016
  br i1 %more, label %indexed.loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: LSR on loop %address_space.loop:
; CHECK: LSR is examining the following uses:
; CHECK-NEXT: LSR Use: Kind=Basic,
; CHECK-NEXT: reg(
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(1),
; CHECK-NEXT: reg({%dst,+,8}
; CHECK-NEXT: LSR Use: Kind=Address of <vscale x 4 x i8> in addrspace(1),
; CHECK-NEXT: reg({%src,+,8}
define void @address_space(ptr addrspace(1) %src, ptr addrspace(1) %dst) {
entry:
  br label %address_space.loop

address_space.loop:
  %i = phi i64 [ 0, %entry ], [ %next, %address_space.loop ]
  %src.addr = getelementptr i8, ptr addrspace(1) %src, i64 %i
  %dst.addr = getelementptr i8, ptr addrspace(1) %dst, i64 %i
  %v = call <vscale x 4 x i8> @llvm.riscv.vle.nxv4i8.p1.i64(<vscale x 4 x i8> poison, ptr addrspace(1) %src.addr, i64 8)
  call void @llvm.riscv.vse.nxv4i8.p1.i64(<vscale x 4 x i8> %v, ptr addrspace(1) %dst.addr, i64 8)
  %next = add nuw nsw i64 %i, 8
  %more = icmp ult i64 %i, 1016
  br i1 %more, label %address_space.loop, label %exit

exit:
  ret void
}
