; RUN: opt -S -mtriple=amdgpu12.00 -passes='sink<avoid-post-dominators>' < %s | FileCheck %s

; On targets with divergent branches, only divergent values are counted.

; %a and %b are uniform, so keeping them live costs no vector registers.
define amdgpu_kernel void @sink_uniform_operands(i32 %a, i32 %b, i1 %c,
                                                 ptr addrspace(1) %p) {
; CHECK-LABEL: @sink_uniform_operands(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %m = mul i32 %a, %b
;
entry:
  %m = mul i32 %a, %b
  br i1 %c, label %then, label %merge

then:
  store i32 0, ptr addrspace(1) %p
  br label %merge

merge:
  store i32 %m, ptr addrspace(1) %p
  ret void
}

; %a and %b are divergent, and stay in the entry block for their other use.
define amdgpu_kernel void @no_sink_divergent_operands(ptr addrspace(1) %p,
                                                      ptr addrspace(1) %q,
                                                      i1 %c) {
; CHECK-LABEL: @no_sink_divergent_operands(
; CHECK:         %m = mul i32 %a, %b
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    store i32 %m
;
entry:
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %b = call i32 @llvm.amdgcn.workitem.id.y()
  %ab = add i32 %a, %b
  store i32 %ab, ptr addrspace(1) %q
  %m = mul i32 %a, %b
  br i1 %c, label %then, label %merge

then:
  store i32 0, ptr addrspace(1) %p
  br label %merge

merge:
  store i32 %m, ptr addrspace(1) %p
  ret void
}

; %i and %i.next are uniform at their definitions, but the loop has a
; divergent exit, so they are divergent when used after the loop.
define amdgpu_kernel void
@no_sink_temporally_divergent_operands(ptr addrspace(1) %p, i1 %c) {
; CHECK-LABEL: @no_sink_temporally_divergent_operands(
; CHECK:       after:
; CHECK-NEXT:    %m = mul i32 %i.next, %i
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    store i32 %m
;
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %i.next = add i32 %i, 1
  %done = icmp eq i32 %i.next, %tid
  br i1 %done, label %after, label %loop

after:
  %m = mul i32 %i.next, %i
  br i1 %c, label %then, label %merge

then:
  store i32 0, ptr addrspace(1) %p
  br label %merge

merge:
  store i32 %m, ptr addrspace(1) %p
  ret void
}

; An i1 is a lane mask, which takes a whole scalar register. Keeping %b live
; into %merge instead of %cmp does not add to the count (%a is live there
; anyway), so %cmp follows its user.
define amdgpu_kernel void @sink_lane_mask(ptr addrspace(1) %p,
                                          ptr addrspace(1) %q, i1 %c) {
; CHECK-LABEL: @sink_lane_mask(
; CHECK:         br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %cmp = icmp slt i32 %a, %b
; CHECK-NEXT:    %s = select i1 %cmp, i32 %a, i32 2
;
entry:
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %b = call i32 @llvm.amdgcn.workitem.id.y()
  %ab = add i32 %a, %b
  store i32 %ab, ptr addrspace(1) %q
  %cmp = icmp slt i32 %a, %b
  br i1 %c, label %then, label %merge

then:
  store i32 0, ptr addrspace(1) %p
  br label %merge

merge:
  %s = select i1 %cmp, i32 %a, i32 2
  store i32 %s, ptr addrspace(1) %p
  ret void
}

; Sinking %cmp would keep two divergent i64 values live across the diamond to
; free one lane mask.
define amdgpu_kernel void @no_sink_lane_mask_wide_inputs(ptr addrspace(1) %p,
                                                         ptr addrspace(1) %q,
                                                         i1 %c) {
; CHECK-LABEL: @no_sink_lane_mask_wide_inputs(
; CHECK:         %cmp = icmp eq i64 %a, %b
; CHECK-NEXT:    br i1 %c, label %then, label %merge
;
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %g = getelementptr i64, ptr addrspace(1) %q, i32 %tid
  %a = load i64, ptr addrspace(1) %g
  %g2 = getelementptr i64, ptr addrspace(1) %g, i32 1
  %b = load i64, ptr addrspace(1) %g2
  %cmp = icmp eq i64 %a, %b
  br i1 %c, label %then, label %merge

then:
  store i32 0, ptr addrspace(1) %p
  br label %merge

merge:
  %s = select i1 %cmp, i32 1, i32 2
  store i32 %s, ptr addrspace(1) %p
  ret void
}
