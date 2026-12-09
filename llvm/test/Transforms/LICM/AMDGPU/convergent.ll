; RUN: opt -passes=licm -mtriple=amdgcn -mcpu=gfx1200 -S %s | FileCheck %s --check-prefixes=CHECK,AMDGPU
; RUN: opt -passes=licm -S %s | FileCheck %s --check-prefixes=CHECK,GENERIC

; CHECK-LABEL: @hoist_wmma(
; AMDGPU:        entry:
; AMDGPU-NEXT:     %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(
; AMDGPU:        loop:
; GENERIC:       loop:
; GENERIC:         %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(
define void @hoist_wmma(<8 x half> %a, <8 x half> %b, <8 x float> %c, ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half> %a, <8 x half> %b, <8 x float> %c)
  %gep = getelementptr <8 x float>, ptr addrspace(1) %out, i32 %i
  store <8 x float> %wmma, ptr addrspace(1) %gep
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; readfirstlane's result depends on which lane is the first active one, so it
; must stay in the loop even on AMDGPU.
; CHECK-LABEL: @no_hoist_readfirstlane(
; CHECK:         loop:
; CHECK:           %rfl = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %x)
define void @no_hoist_readfirstlane(i32 %x, ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %rfl = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %x)
  %gep = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store i32 %rfl, ptr addrspace(1) %gep
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; WMMA whose result is only used after the loop is sunk into the exit block.
; CHECK-LABEL: @sink_wmma(
; AMDGPU:        loop:
; AMDGPU-NOT:      @llvm.amdgcn.wmma
; AMDGPU:        exit:
; AMDGPU-NEXT:     %wmma{{.*}} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(
; GENERIC:       loop:
; GENERIC:         %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(
; GENERIC:       exit:
; GENERIC-NOT:     @llvm.amdgcn.wmma
; GENERIC:         ret void
define void @sink_wmma(<8 x half> %a, <8 x half> %b, <8 x float> %c, ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half> %a, <8 x half> %b, <8 x float> %c)
  %gep = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store volatile i32 %i, ptr addrspace(1) %gep
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  store <8 x float> %wmma, ptr addrspace(1) %out
  ret void
}

; readfirstlane must not be sunk out of the loop even on AMDGPU.
; CHECK-LABEL: @no_sink_readfirstlane(
; CHECK:         loop:
; CHECK:           %rfl = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %x)
; CHECK:         exit:
; CHECK-NOT:       @llvm.amdgcn.readfirstlane
; CHECK:           ret void
define void @no_sink_readfirstlane(i32 %x, ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %rfl = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %x)
  %gep = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store volatile i32 %i, ptr addrspace(1) %gep
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  store i32 %rfl, ptr addrspace(1) %out
  ret void
}

; The loop has two exit blocks and the first exiting branch is divergent, so
; in the last iteration lanes may split between %exit1 and %exit2. Sinking the
; WMMA into %exit1 would execute it with a partial wave, so it must stay in the
; loop.
; CHECK-LABEL: @no_sink_wmma_multiple_exits(
; CHECK:         loop:
; CHECK:           %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(
; CHECK:         exit1:
; CHECK-NOT:       @llvm.amdgcn.wmma
; CHECK:           ret void
define void @no_sink_wmma_multiple_exits(<8 x half> %a, <8 x half> %b, <8 x float> %c, ptr addrspace(1) %out, i32 %n) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  ; Make an operand loop-variant so the call cannot be hoisted instead.
  %fi = sitofp i32 %i to float
  %cv = insertelement <8 x float> %c, float %fi, i32 0
  %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half> %a, <8 x half> %b, <8 x float> %cv)
  %gep = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store volatile i32 %i, ptr addrspace(1) %gep
  %div = icmp eq i32 %tid, %i
  br i1 %div, label %exit1, label %latch

latch:
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit2

exit1:
  store <8 x float> %wmma, ptr addrspace(1) %out
  ret void

exit2:
  ret void
}

; A WMMA tied to the loop's convergence token must not be sunk: the token is
; defined inside the loop and the call's set of participating threads is
; defined relative to the loop iteration.
; CHECK-LABEL: @no_sink_wmma_convergencectrl(
; CHECK:         loop:
; CHECK:           %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16({{.*}}) [ "convergencectrl"(token %loop.tok) ]
; CHECK:         exit:
; CHECK-NOT:       @llvm.amdgcn.wmma
; CHECK:           ret void
define void @no_sink_wmma_convergencectrl(<8 x half> %a, <8 x half> %b, <8 x float> %c, ptr addrspace(1) %out, i32 %n) convergent {
entry:
  %entry.tok = call token @llvm.experimental.convergence.entry()
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %loop.tok = call token @llvm.experimental.convergence.loop() [ "convergencectrl"(token %entry.tok) ]
  %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half> %a, <8 x half> %b, <8 x float> %c) [ "convergencectrl"(token %loop.tok) ]
  %gep = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store volatile i32 %i, ptr addrspace(1) %gep
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  store <8 x float> %wmma, ptr addrspace(1) %out
  ret void
}

; Same for hoisting: a WMMA with a convergence-control bundle stays in the loop.
; CHECK-LABEL: @no_hoist_wmma_convergencectrl(
; CHECK:         loop:
; CHECK:           %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16({{.*}}) [ "convergencectrl"(token %loop.tok) ]
define void @no_hoist_wmma_convergencectrl(<8 x half> %a, <8 x half> %b, <8 x float> %c, ptr addrspace(1) %out, i32 %n) convergent {
entry:
  %entry.tok = call token @llvm.experimental.convergence.entry()
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %loop.tok = call token @llvm.experimental.convergence.loop() [ "convergencectrl"(token %entry.tok) ]
  %wmma = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half> %a, <8 x half> %b, <8 x float> %c) [ "convergencectrl"(token %loop.tok) ]
  %gep = getelementptr <8 x float>, ptr addrspace(1) %out, i32 %i
  store <8 x float> %wmma, ptr addrspace(1) %gep
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half>, <8 x half>, <8 x float>)
declare i32 @llvm.amdgcn.readfirstlane.i32(i32)
declare i32 @llvm.amdgcn.workitem.id.x()
declare token @llvm.experimental.convergence.entry()
declare token @llvm.experimental.convergence.loop()
